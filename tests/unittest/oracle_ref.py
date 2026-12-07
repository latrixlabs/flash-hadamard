"""
Independent CPU float64 reference oracle for flash-hadamard.

Used by the unit and integration tests.
Zero dependency on flash_hadamard._C (only numpy + torch for FP8/BF16 bit conversions).
"""

from __future__ import annotations

import math
import numpy as np
import torch


def next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def round_to(arr: np.ndarray, dtype_name: str) -> np.ndarray:
    """Round float64 array to exact representable values of fp32 / fp16 / bf16 (RNE)."""
    if dtype_name == "fp32":
        return arr.astype(np.float32).astype(np.float64)
    if dtype_name == "fp16":
        return arr.astype(np.float16).astype(np.float64)
    if dtype_name == "bf16":
        t = torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)
        return t.to(torch.float32).numpy().astype(np.float64)
    raise ValueError(f"Unsupported dtype {dtype_name!r}")


def tolerance(expected: np.ndarray, dtype_name: str, extra_rel: float = 0.0) -> float:
    """
    Mathematically grounded tolerance: 4x the dtype's own rounding error on `expected`
    plus a tiny floor (1e-5 for fp32, 1e-3 for fp16/bf16 scaling headroom at large N).
    """
    rounded = round_to(expected, dtype_name)
    round_err = float(np.max(np.abs(rounded - expected))) if expected.size else 0.0
    max_abs = float(np.max(np.abs(expected))) if expected.size else 0.0
    if dtype_name == "fp32":
        base_rel = 2e-5
        floor = 1e-5
    elif dtype_name == "fp16":
        base_rel = 2e-3
        floor = 5e-4
    elif dtype_name == "bf16":
        base_rel = 1.5e-2
        floor = 2e-3
    else:
        raise ValueError(f"Unsupported dtype {dtype_name!r}")
    return max(4.0 * round_err, (base_rel + extra_rel) * max_abs) + floor


def fwht_f64(x: np.ndarray) -> np.ndarray:
    """In-place-equivalent iterative Sylvester FWHT along last axis (power-of-2 width)."""
    out = np.array(x, dtype=np.float64, copy=True)
    n = out.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"FWHT width must be power of 2, got {n}"
    h = 1
    while h < n:
        v = out.reshape(*out.shape[:-1], n // (2 * h), 2, h)
        a = v[..., 0, :].copy()
        b = v[..., 1, :].copy()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        h *= 2
    return out


def hadamard_pow2_ref(x: np.ndarray, scale: float, allow_pad: bool = False) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    dim = x64.shape[-1]
    padded = next_pow2(dim)
    if not allow_pad:
        assert padded == dim
    if padded != dim:
        pad_width = [(0, 0)] * (x64.ndim - 1) + [(0, padded - dim)]
        x64 = np.pad(x64, pad_width, mode="constant")
    y = fwht_f64(x64) * float(scale)
    return y[..., :dim]


def hadamard_kron_ref(
    x: np.ndarray,
    hq: np.ndarray,
    scale: float,
    transpose: bool = False,
    allow_pad: bool = False,
) -> np.ndarray:
    """
    Exact float64 reference for M = (H_q^T if transpose else H_q) ⊗ H_{inner_pow2}.
    Index i = c * inner_pow2 + j: apply H_{inner_pow2} within each chunk c, then H_q across c.
    """
    x64 = np.asarray(x, dtype=np.float64)
    orig_shape = x64.shape
    dim = orig_shape[-1]
    x2d = x64.reshape(-1, dim)
    q = hq.shape[0]
    inner = next_pow2((dim + q - 1) // q)
    padded = q * inner
    if not allow_pad:
        assert padded == dim
    if padded != dim:
        x2d = np.pad(x2d, ((0, 0), (0, padded - dim)), mode="constant")
    y = x2d.reshape(x2d.shape[0], q, inner)
    if inner > 1:
        y = fwht_f64(y)
    m = np.asarray(hq, dtype=np.float64)
    if transpose:
        m = m.T
    y = np.einsum("ab,rbj->raj", m, y, optimize=True)
    y = (y.reshape(x2d.shape[0], padded) * float(scale))[:, :dim]
    return y.reshape(orig_shape)


def block_hadamard_ref(
    x: np.ndarray,
    block_size: int,
    mat: np.ndarray | None,
    scale: float,
    transpose: bool = False,
) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    orig_shape = x64.shape
    dim = orig_shape[-1]
    assert dim % block_size == 0
    y = x64.reshape(-1, block_size)
    if mat is None:
        y = fwht_f64(y) * float(scale)
    else:
        m = np.asarray(mat, dtype=np.float64)
        if transpose:
            m = m.T
        y = (y @ m.T) * float(scale)
    return y.reshape(orig_shape)


# Exact E2M1 FP4 representable positive magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
_E2M1_TABLE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_E2M1_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float64)


def quantize_e2m1_nibble(v: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even quantization into 4-bit E2M1 code (bit3=sign, bits2..0=mag idx)."""
    sign = (v < 0).astype(np.uint8) << 3
    av = np.abs(v)
    idx = np.zeros(av.shape, dtype=np.uint8)
    for k, mid in enumerate(_E2M1_MIDPOINTS):
        # Ties to even: k=0 (0 vs 0.5 -> 0 even), k=1 (0.5 vs 1.0 -> 1.0 even idx=2), etc.
        even_upper = ((k + 1) % 2 == 0)
        if even_upper:
            idx = np.where(av >= mid, k + 1, idx)
        else:
            idx = np.where(av > mid, k + 1, idx)
    return (sign | idx).astype(np.uint8)


def dequantize_e2m1_packed(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 [..., D//2] (low nibble = even idx, high nibble = odd idx) into float64 [..., D]."""
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    lo_val = np.where((lo & 8) != 0, -1.0, 1.0) * _E2M1_TABLE[lo & 7]
    hi_val = np.where((hi & 8) != 0, -1.0, 1.0) * _E2M1_TABLE[hi & 7]
    out = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.float64)
    out[..., 0::2] = lo_val
    out[..., 1::2] = hi_val
    return out


def fused_hadamard_ref(
    x: np.ndarray,
    *,
    gate: np.ndarray | None = None,
    signs: np.ndarray | None = None,
    perm: np.ndarray | None = None,
    scale: float,
    quant_mode: str = "none",
    group_size: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Exact float64 reference for Prologue -> Sylvester Hadamard -> Quantization Epilogue.
    Returns (expected_dequant_or_float_output, expected_scales_or_None).
    """
    v = np.asarray(x, dtype=np.float64)
    if perm is not None:
        v = v[..., np.asarray(perm, dtype=np.int64)]
    if gate is not None:
        g = np.asarray(gate, dtype=np.float64)
        silu_g = g / (1.0 + np.exp(-g))
        v = silu_g * v
    if signs is not None:
        v = v * np.asarray(signs, dtype=np.float64)
    h = fwht_f64(v) * float(scale)

    if quant_mode in ("none", None):
        return h, None

    orig_shape = h.shape
    dim = orig_shape[-1]
    h2d = h.reshape(-1, dim)
    rows = h2d.shape[0]

    if quant_mode == "fp8_e4m3":
        gs = group_size if group_size > 0 else dim
        hg = h2d.reshape(rows, dim // gs, gs)
        amax = np.max(np.abs(hg), axis=-1)
        sc = np.maximum(amax / 448.0, 1e-12).astype(np.float32)
        q_in = np.clip(hg / sc[..., None].astype(np.float64), -448.0, 448.0)
        q_fp8 = torch.from_numpy(q_in.astype(np.float32)).to(torch.float8_e4m3fn)
        deq = q_fp8.to(torch.float32).numpy().astype(np.float64) * sc[..., None].astype(np.float64)
        return deq.reshape(orig_shape), sc.reshape(*orig_shape[:-1], dim // gs)

    if quant_mode == "mxfp4":
        assert group_size == 32 and dim % 32 == 0
        hg = h2d.reshape(rows, dim // 32, 32)
        amax = np.max(np.abs(hg), axis=-1)
        e8m0 = np.zeros_like(amax, dtype=np.uint8)
        sc_f64 = np.ones_like(amax, dtype=np.float64)
        nz = amax > 0
        exp = np.ceil(np.log2(amax[nz] / 6.0)).astype(np.int32)
        exp = np.clip(exp, -126, 127)
        e8m0[nz] = (exp + 127).astype(np.uint8)
        sc_f64[nz] = np.ldexp(1.0, exp)
        sc_f64[~nz] = 1.0
        nibbles = quantize_e2m1_nibble(np.where(nz[..., None], hg / sc_f64[..., None], 0.0))
        packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).astype(np.uint8)
        deq = dequantize_e2m1_packed(packed) * np.where(nz, sc_f64, 0.0)[..., None]
        return deq.reshape(orig_shape), e8m0.reshape(*orig_shape[:-1], dim // 32)

    if quant_mode == "nvfp4":
        assert group_size == 16 and dim % 16 == 0
        hg = h2d.reshape(rows, dim // 16, 16)
        amax = np.max(np.abs(hg), axis=-1)
        raw_sc = np.maximum(amax / 6.0, 1e-6).astype(np.float32)
        sc_fp8 = torch.from_numpy(raw_sc).to(torch.float8_e4m3fn)
        sc_f64 = sc_fp8.to(torch.float32).numpy().astype(np.float64)
        sc_safe = np.maximum(sc_f64, 1e-12)
        nibbles = quantize_e2m1_nibble(hg / sc_safe[..., None])
        packed = (nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)).astype(np.uint8)
        deq = dequantize_e2m1_packed(packed) * sc_f64[..., None]
        return deq.reshape(orig_shape), sc_fp8.reshape(*orig_shape[:-1], dim // 16)

    raise ValueError(f"Unknown quant_mode {quant_mode!r}")
