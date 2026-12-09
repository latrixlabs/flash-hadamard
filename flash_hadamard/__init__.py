"""
flash-hadamard: Hadamard transforms with fused quantization for LLM inference on NVIDIA GPUs.

Public API:
  - hadamard_transform         Full-row Sylvester & Kronecker (H_q ⊗ H_{2^r}) transform
  - block_hadamard_transform   Block-diagonal (k ∈ {8..256}) Sylvester or dense orthogonal/WUSH
  - fused_hadamard_transform   Fused Permute / SwiGLU / Rademacher -> Hadamard -> FP8/MXFP4/NVFP4
  - swiglu_hadamard_transform  Convenience wrapper for QuaRot/SpinQuant/PeRQ R4 FFN down_proj
  - rmsnorm_hadamard_quant     Single-pass Residual+RMSNorm+Block-Hadamard -> FP8/MXFP4/NVFP4
  - rmsnorm_hadamard_fp8       DeepSeek-V3 / DeepGEMM SM90 & SM100 FP8 producer
  - rope_hadamard_transform    RoPE + head-wise Hadamard -> optional FP8/MXFP4/NVFP4
  - moe_swiglu_hadamard_quant  MoE token gather + SwiGLU + Hadamard -> optional FP8/MXFP4/NVFP4
  - list_catalogs, get_hadamard_matrix, is_symmetric, active_backend, compiled_archs
"""

from __future__ import annotations

import math
from typing import Literal

import torch

from .catalog import (
    builtin_catalog_id,
    get_hadamard_matrix,
    is_power_of_two,
    is_symmetric,
    list_catalogs,
    resolve_factor,
)
from ._torch.custom_ops import _eager_extension, load_extension

__version__ = "0.5.1"

QUANT_MODES: dict[str | None, tuple[int, int]] = {
    None: (0, 0),
    "none": (0, 0),
    "fp8_e4m3": (1, 0),
    "mxfp4": (2, 32),
    "nvfp4": (3, 16),
}

SCALE_MODES: dict[str, int] = {
    "fp32_exact": 0,
    "cudnn_ceil": 0,
    "ue8m0_pow2": 1,
    "ocp_mx_v1_1": 1,
    "four_over_six_mae": 2,
    "four_over_six_mse": 3,
}

SCALE_LAYOUTS: dict[str, int] = {
    "row_major": 0,
    "deepgemm_mn_major": 1,
    "deepgemm_ue8m0_packed": 2,
    "blackwell_swizzled_128x4": 3,
}


def active_backend(device: int = -1) -> str:
    """Return the active CUDA SM backend selected for `device` (e.g. 'sm_90a', 'sm_120a', 'sm_100a', 'sm_103a')."""
    return str(_eager_extension().active_arch_name(int(device)))


def compiled_archs() -> list[str]:
    """Return the list of CUDA architectures embedded in the loaded native extension."""
    raw = str(_eager_extension().compiled_archs())
    return [tok for tok in raw.split(";") if tok]


def _default_scale(padded_dim: int, scale: float | None) -> float:
    return (1.0 / math.sqrt(padded_dim)) if scale is None else float(scale)


def hadamard_transform(
    x: torch.Tensor,
    scale: float | None = None,
    *,
    catalog: str | torch.Tensor = "sylvester",
    factor: int | None = None,
    transpose: bool = False,
    in_place: bool = False,
    allow_pad: bool = False,
) -> torch.Tensor:
    """
    Apply a fast Hadamard transform along the last dimension of `x`.

    Arguments:
        x:         CUDA tensor of shape (..., dim), dtype float32 / float16 / bfloat16.
        scale:     Output scalar multiplier. Defaults to 1 / sqrt(padded_dim) (orthonormal).
                   Pass scale=1.0 for unnormalized ±1 transform.
        catalog:   Matrix family: "sylvester", "dao", "quarot", "quip", "compressed_tensors",
                   or a custom 2D square torch.Tensor H_q.
        factor:    Optional explicit outer factor q in H_q ⊗ H_{2^r}.
        transpose: Apply H^T instead of H. Autograd backward automatically flips this flag so
                   non-symmetric matrices (e.g. Dao H20/H28/H40, QuaRot H12/H20/H40..H172,
                   QuIP# H116, compressed_tensors H32.pal) always compute exact gradients.
        in_place:  Transform `x` in place (requires contiguous input and no autograd tracking).
        allow_pad: If False (default), reject dims that don't factor cleanly instead of silently
                   breaking orthogonality via zero-padding & truncation.
    """
    if in_place and x.requires_grad:
        raise RuntimeError(
            "hadamard_transform(..., in_place=True) is not supported when x.requires_grad is True"
        )
    # Preserve dispatcher semantics for tracing, autograd and Tensor subclasses.
    # In particular, do not hide the registered fake, mutation (`Tensor(a!)`),
    # and exact transpose-backward rules from Dynamo. Plain eager inference need
    # not go through a boxed operator.
    use_eager = (
        not torch.compiler.is_compiling()
        and type(x) is torch.Tensor
        and x.is_cuda
        and not x.requires_grad
    )
    if use_eager and isinstance(catalog, str):
        ops = _eager_extension()
        if catalog == "sylvester" and (factor is None or factor == 1):
            return ops.hadamard_pow2(x, scale, in_place, allow_pad)
    elif use_eager and isinstance(catalog, torch.Tensor) and type(catalog) is torch.Tensor and not catalog.requires_grad:
        ops = _eager_extension()
    else:
        use_eager = False
        ops = load_extension()
    dim = x.shape[-1]

    if isinstance(catalog, torch.Tensor):
        if catalog.ndim != 2 or catalog.shape[0] != catalog.shape[1]:
            raise ValueError(f"Custom H_q tensor must be square 2D, got {tuple(catalog.shape)}")
        q = int(catalog.shape[0])
        if factor is not None and factor != q:
            raise ValueError(f"factor={factor} disagrees with custom H_q shape {tuple(catalog.shape)}")
        hq_f32 = catalog.to(device=x.device, dtype=torch.float32).contiguous()
        hq_native = catalog.to(device=x.device, dtype=x.dtype).contiguous()
        inner = 1 << max(0, ((dim + q - 1) // q - 1).bit_length())
        padded = q * inner
        if not allow_pad and padded != dim:
            raise ValueError(f"dim={dim} is not {q} * 2^r (pass allow_pad=True to zero-pad)")
        sc = _default_scale(padded, scale)
        if not use_eager and in_place:
            ops.hadamard_kron_(x, hq_f32, hq_native, 0, sc, transpose, allow_pad)
            return x
        return ops.hadamard_kron(x, hq_f32, hq_native, 0, sc, transpose, in_place, allow_pad)

    q, inner = resolve_factor(dim, catalog, factor=factor, allow_pad=allow_pad)
    padded = q * inner
    sc = _default_scale(padded, scale)

    if q == 1:
        if not use_eager and in_place:
            ops.hadamard_pow2_(x, sc, allow_pad)
            return x
        return ops.hadamard_pow2(x, sc, in_place, allow_pad)

    hq_f32 = get_hadamard_matrix(catalog, q, device=x.device, dtype=torch.float32)
    hq_native = get_hadamard_matrix(catalog, q, device=x.device, dtype=x.dtype)
    bid = builtin_catalog_id(catalog, q)
    if not use_eager and in_place:
        ops.hadamard_kron_(x, hq_f32, hq_native, bid, sc, transpose, allow_pad)
        return x
    return ops.hadamard_kron(x, hq_f32, hq_native, bid, sc, transpose, in_place, allow_pad)


def block_hadamard_transform(
    x: torch.Tensor,
    block_size: int,
    scale: float | None = None,
    *,
    matrix: str | torch.Tensor = "sylvester",
    transpose: bool = False,
    in_place: bool = False,
) -> torch.Tensor:
    """
    Apply a block-diagonal transform of size `block_size` along the last dimension of `x`.

    Ideal for microscaling quantization (MXFP4 G=32, NVFP4 G=16, MR-GPTQ/QuTLASS, WUSH,
    FlashAttention-3 head-dim rotation, and KV-cache quantization).
    """
    if in_place and x.requires_grad:
        raise RuntimeError(
            "block_hadamard_transform(..., in_place=True) is not supported when x.requires_grad is True"
        )
    use_eager = (
        not torch.compiler.is_compiling()
        and type(x) is torch.Tensor
        and x.is_cuda
        and not x.requires_grad
        and (not isinstance(matrix, torch.Tensor) or (type(matrix) is torch.Tensor and not matrix.requires_grad))
    )
    ops = _eager_extension() if use_eager else load_extension()
    sc = _default_scale(block_size, scale)

    if isinstance(matrix, torch.Tensor):
        if matrix.shape != (block_size, block_size):
            raise ValueError(
                f"Custom block matrix must have shape ({block_size}, {block_size}), got {tuple(matrix.shape)}"
            )
        mat_f32 = matrix.to(device=x.device, dtype=torch.float32).contiguous()
        mat_native = matrix.to(device=x.device, dtype=x.dtype).contiguous()
        if not use_eager and in_place:
            ops.block_hadamard_(x, block_size, mat_f32, mat_native, sc, transpose)
            return x
        return ops.block_hadamard(x, block_size, mat_f32, mat_native, sc, transpose, in_place)

    if matrix == "sylvester":
        if not is_power_of_two(block_size):
            raise ValueError(f"Sylvester block_size must be a power of 2, got {block_size}")
        if not use_eager and in_place:
            ops.block_hadamard_(x, block_size, None, None, sc, transpose)
            return x
        return ops.block_hadamard(x, block_size, None, None, sc, transpose, in_place)

    mat_f32 = get_hadamard_matrix(matrix, block_size, device=x.device, dtype=torch.float32)
    mat_native = get_hadamard_matrix(matrix, block_size, device=x.device, dtype=x.dtype)
    if not use_eager and in_place:
        ops.block_hadamard_(x, block_size, mat_f32, mat_native, sc, transpose)
        return x
    return ops.block_hadamard(x, block_size, mat_f32, mat_native, sc, transpose, in_place)


def fused_hadamard_transform(
    x: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
    scale: float | None = None,
    quant: Literal["none", "fp8_e4m3", "mxfp4", "nvfp4"] | None = None,
    group_size: int | None = None,
    scale_mode: Literal[
        "fp32_exact",
        "cudnn_ceil",
        "ue8m0_pow2",
        "ocp_mx_v1_1",
        "four_over_six_mae",
        "four_over_six_mse",
    ] = "fp32_exact",
    scale_layout: Literal["row_major", "blackwell_swizzled_128x4"] = "row_major",
    global_scale: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Fused Prologue -> Sylvester Power-of-2 Hadamard -> Optional Quantization Epilogue.

    Returns:
      - out tensor if quant is None/"none"
      - (quantized_out, scales) tuple if quant is "fp8_e4m3", "mxfp4", or "nvfp4"
    """
    if (
        not torch.compiler.is_compiling()
        and type(x) is torch.Tensor
        and x.is_cuda
        and not x.requires_grad
        and (gate is None or (type(gate) is torch.Tensor and not gate.requires_grad))
    ):
        ops = _eager_extension()
    else:
        ops = load_extension()
    q_key = quant.lower() if isinstance(quant, str) else None
    if q_key not in QUANT_MODES:
        raise ValueError(f"Unknown quant mode {quant!r}; expected None, 'fp8_e4m3', 'mxfp4', 'nvfp4'")
    qmode_int, default_gs = QUANT_MODES[q_key]
    gs = default_gs if group_size is None else int(group_size)
    if q_key == "fp8_e4m3" and gs == 0:
        gs = int(x.shape[-1])
    sm = SCALE_MODES.get(scale_mode)
    if sm is None:
        sm = SCALE_MODES.get(scale_mode.lower())
        if sm is None:
            raise ValueError(f"Unsupported scale_mode={scale_mode!r}")
    sl = SCALE_LAYOUTS.get(scale_layout)
    if sl is None:
        sl = SCALE_LAYOUTS.get(scale_layout.lower())
        if sl is None:
            raise ValueError(f"Unsupported scale_layout={scale_layout!r}")
    sc = _default_scale(int(x.shape[-1]), scale)
    out, scales = ops.fused_hadamard(x, gate, signs, perm, sc, qmode_int, gs, sm, sl, float(global_scale))
    if qmode_int == 0:
        return out
    return out, scales


def swiglu_hadamard_transform(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    signs: torch.Tensor | None = None,
    scale: float | None = None,
    quant: Literal["none", "fp8_e4m3", "mxfp4", "nvfp4"] | None = None,
    group_size: int | None = None,
    scale_mode: Literal[
        "fp32_exact",
        "cudnn_ceil",
        "ue8m0_pow2",
        "ocp_mx_v1_1",
        "four_over_six_mae",
        "four_over_six_mse",
    ] = "fp32_exact",
    scale_layout: Literal["row_major", "blackwell_swizzled_128x4"] = "row_major",
    global_scale: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU (silu(gate) * up) -> Sylvester Hadamard -> optional quantization."""
    return fused_hadamard_transform(
        up,
        gate=gate,
        signs=signs,
        scale=scale,
        quant=quant,
        group_size=group_size,
        scale_mode=scale_mode,
        scale_layout=scale_layout,
        global_scale=global_scale,
    )


# Cache only the callable from the loaded extension, never tensors or call
# results. The registered op remains the entry for Dynamo and subclasses.
_rms_eager_call = None


def _load_rms_eager():
    global _rms_eager_call
    _rms_eager_call = _eager_extension()._rms_quant
    return _rms_eager_call


def rmsnorm_hadamard_quant(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 128,
    quant: Literal["fp8_e4m3", "mxfp4", "nvfp4"] = "fp8_e4m3",
    group_size: int | None = None,
    scale_mode: Literal[
        "fp32_exact",
        "cudnn_ceil",
        "ue8m0_pow2",
        "ocp_mx_v1_1",
        "four_over_six_mae",
        "four_over_six_mse",
    ] = "fp32_exact",
    scale_layout: Literal[
        "row_major", "deepgemm_mn_major", "deepgemm_ue8m0_packed", "blackwell_swizzled_128x4"
    ] = "row_major",
    eps: float = 1e-6,
    global_scale: float = 1.0,
    residual_in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    DeepSeek-V3 / DeepGEMM / vLLM-compatible fused producer:
        Residual-Add (unrotated) -> Optional RMSNorm -> Optional Rademacher
        -> Optional Block Sylvester Hadamard (H16/32/64/128)
        -> Grouped FP8 E4M3FN / MXFP4 (cuDNN or OCP MX v1.1) / NVFP4 (global scale & Four Over Six).

    Returns:
      - (q_out, scales) when residual is None
      - (q_out, scales, residual_out) when residual is provided (residual_out is unrotated x + residual)
    """
    fmt = QUANT_MODES.get(quant)
    if fmt is None:
        fmt = QUANT_MODES.get(quant.lower())
    if fmt is None or not fmt[0]:
        raise ValueError(f"Unsupported quant={quant!r}; expected 'fp8_e4m3', 'mxfp4', or 'nvfp4'")
    qmode_int, default_gs = fmt
    gs = (default_gs or 128) if group_size is None else group_size
    sm = SCALE_MODES.get(scale_mode)
    if sm is None:
        sm = SCALE_MODES.get(scale_mode.lower())
        if sm is None:
            raise ValueError(f"Unsupported scale_mode={scale_mode!r}")
    sl = SCALE_LAYOUTS.get(scale_layout)
    if sl is None:
        sl = SCALE_LAYOUTS.get(scale_layout.lower())
        if sl is None:
            raise ValueError(f"Unsupported scale_layout={scale_layout!r}")

    if residual_in_place and residual is not None and residual.requires_grad:
        raise RuntimeError(
            "rmsnorm_hadamard_quant(..., residual_in_place=True) is not supported when residual.requires_grad is True"
        )
    if not torch.compiler.is_compiling():
        # The native entry checks the *exact* tensor types, device and grad
        # flags. Defer subclasses and training to the registered operator.
        result = (_rms_eager_call or _load_rms_eager())(
            x, residual, norm_weight, signs, hadamard_block_size, qmode_int, gs,
            sm, sl, eps, global_scale, residual_in_place,
        )
        if result is not NotImplemented:
            return result
    ops = load_extension()

    if residual is not None and residual_in_place:
        q_out, scales = ops.rmsnorm_hadamard_quant_residual_(
            x,
            residual,
            norm_weight,
            signs,
            int(hadamard_block_size),
            qmode_int,
            int(gs),
            sm,
            sl,
            float(eps),
            float(global_scale),
        )
        return q_out, scales, residual

    q_out, scales, res_out = ops.rmsnorm_hadamard_quant(
        x,
        residual,
        norm_weight,
        signs,
        int(hadamard_block_size),
        qmode_int,
        int(gs),
        sm,
        sl,
        float(eps),
        float(global_scale),
        False,
    )
    if residual is not None:
        return q_out, scales, res_out
    return q_out, scales


def rmsnorm_hadamard_fp8(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 128,
    group_size: int = 128,
    scale_mode: Literal["fp32_exact", "ue8m0_pow2"] = "fp32_exact",
    scale_layout: Literal[
        "row_major", "deepgemm_mn_major", "deepgemm_ue8m0_packed", "blackwell_swizzled_128x4"
    ] = "deepgemm_mn_major",
    eps: float = 1e-6,
    residual_in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepGEMM-compatible Residual + RMSNorm -> Optional H128 -> 1x128 FP8 E4M3FN producer."""
    if not torch.compiler.is_compiling():
        sm, sl = SCALE_MODES.get(scale_mode), SCALE_LAYOUTS.get(scale_layout)
        if sm is not None and sl is not None:
            result = (_rms_eager_call or _load_rms_eager())(
                x, residual, norm_weight, signs, hadamard_block_size, 1,
                128 if group_size is None else group_size, sm, sl, eps, 1.0, residual_in_place,
            )
            if result is not NotImplemented:
                return result
    return rmsnorm_hadamard_quant(
        x,
        residual=residual,
        norm_weight=norm_weight,
        signs=signs,
        hadamard_block_size=hadamard_block_size,
        quant="fp8_e4m3",
        group_size=group_size,
        scale_mode=scale_mode,
        scale_layout=scale_layout,
        eps=eps,
        residual_in_place=residual_in_place,
    )


def rope_hadamard_transform(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    scale: float | None = None,
    interleaved: bool = False,
    inverse_rope: bool = False,
    quant: Literal["fp8_e4m3", "mxfp4", "nvfp4"] | None = None,
    group_size: int | None = None,
    scale_mode: Literal[
        "fp32_exact", "cudnn_ceil", "ue8m0_pow2", "ocp_mx_v1_1", "four_over_six_mae", "four_over_six_mse"
    ] = "fp32_exact",
    scale_layout: Literal["row_major", "blackwell_swizzled_128x4"] = "row_major",
    global_scale: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Single-pass RoPE (NeoX split-half or Interleaved) + Block-Hadamard
    (head_dim in {64, 128, 256}) -> Optional FP8 / MXFP4 / NVFP4 for Attention Q/K & KV-cache.

      - Forward  (inverse_rope=False): y = scale * H_D @ (RoPE(cos, +sin) @ x)
      - Adjoint  (inverse_rope=True):  y = RoPE(cos, -sin) @ (scale * H_D @ x)

    Because H_D^2 = D * I, `inverse_rope=True` is always the exact transpose/adjoint for any
    `scale`, and is the exact inverse whenever `scale_fwd * scale_inv == 1 / head_dim` (which
    holds automatically for the default orthonormal `scale=None` = `1 / sqrt(head_dim)`).

    Accepts `cos`/`sin` of shape `[..., head_dim // 2]` (or HuggingFace doubled `[..., head_dim]`,
    automatically sliced to the first half). Supports exact autograd and `torch.compile(fullgraph=True)`.
    """
    head_dim = x.shape[-1]
    half_dim = head_dim // 2
    if cos.shape[-1] == head_dim:
        cos = cos[..., :half_dim].contiguous()
    if sin.shape[-1] == head_dim:
        sin = sin[..., :half_dim].contiguous()
    sc = _default_scale(head_dim, scale)

    fmt = QUANT_MODES.get(quant)
    if fmt is None and isinstance(quant, str):
        fmt = QUANT_MODES.get(quant.lower())
    if fmt is None:
        raise ValueError(f"Unsupported quant={quant!r}; expected None, 'fp8_e4m3', 'mxfp4', or 'nvfp4'")
    qmode_int, default_gs = fmt
    gs = (default_gs if default_gs else (head_dim if qmode_int == 1 else 0)) if group_size is None else int(group_size)
    sm = SCALE_MODES.get(scale_mode)
    if sm is None:
        sm = SCALE_MODES.get(scale_mode.lower())
        if sm is None:
            raise ValueError(f"Unsupported scale_mode={scale_mode!r}")
    sl = SCALE_LAYOUTS.get(scale_layout)
    if sl is None:
        sl = SCALE_LAYOUTS.get(scale_layout.lower())
        if sl is None:
            raise ValueError(f"Unsupported scale_layout={scale_layout!r}")

    if not torch.compiler.is_compiling() and not (x.requires_grad or cos.requires_grad or sin.requires_grad):
        out, scales = _eager_extension().rope_hadamard(
            x, cos, sin, sc, qmode_int, gs, sm, sl, float(global_scale), bool(interleaved), bool(inverse_rope)
        )
    else:
        ops = load_extension()
        out, scales = ops.rope_hadamard(
            x, cos, sin, sc, qmode_int, gs, sm, sl, float(global_scale), bool(interleaved), bool(inverse_rope)
        )
    if qmode_int == 0:
        return out
    return out, scales


def moe_swiglu_hadamard_quant(
    gate: torch.Tensor,
    up: torch.Tensor | None = None,
    *,
    token_indices: torch.Tensor | None = None,
    router_weights: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 128,
    scale: float | None = None,
    quant: Literal["fp8_e4m3", "mxfp4", "nvfp4"] | None = "fp8_e4m3",
    group_size: int | None = None,
    scale_mode: Literal[
        "fp32_exact", "cudnn_ceil", "ue8m0_pow2", "ocp_mx_v1_1", "four_over_six_mae", "four_over_six_mse"
    ] = "fp32_exact",
    scale_layout: Literal[
        "row_major", "deepgemm_mn_major", "deepgemm_ue8m0_packed", "blackwell_swizzled_128x4"
    ] = "row_major",
    global_scale: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Single-pass MoE token-grouped
        Gather(token_indices) -> Optional SwiGLU(gate, up) -> Optional Router Weight
        -> Optional Rademacher Signs -> Sylvester Hadamard (Block H_{16..256} or Full-Row H_dim)
        -> Optional FP8 / MXFP4 / NVFP4 across ROW_MAJOR, DEEPGEMM_MN_MAJOR,
           DEEPGEMM_UE8M0_PACKED, and BLACKWELL_SWIZZLED_128x4.
    """
    dim = gate.shape[-1]
    eff_block = int(hadamard_block_size)
    sc = _default_scale(eff_block if eff_block > 0 else dim, scale)

    idx_i32 = None
    if token_indices is not None:
        idx_i32 = token_indices if token_indices.dtype == torch.int32 else token_indices.to(torch.int32)
    rw_f32 = None
    if router_weights is not None:
        rw_f32 = router_weights if router_weights.dtype == torch.float32 else router_weights.float()

    fmt = QUANT_MODES.get(quant)
    if fmt is None and isinstance(quant, str):
        fmt = QUANT_MODES.get(quant.lower())
    if fmt is None:
        raise ValueError(f"Unsupported quant={quant!r}; expected None, 'fp8_e4m3', 'mxfp4', or 'nvfp4'")
    qmode_int, default_gs = fmt
    if group_size is None:
        gs = default_gs if default_gs else (eff_block if (qmode_int == 1 and eff_block > 0) else (dim if qmode_int == 1 else 0))
    else:
        gs = int(group_size)

    sm = SCALE_MODES.get(scale_mode)
    if sm is None:
        sm = SCALE_MODES.get(scale_mode.lower())
        if sm is None:
            raise ValueError(f"Unsupported scale_mode={scale_mode!r}")
    sl = SCALE_LAYOUTS.get(scale_layout)
    if sl is None:
        sl = SCALE_LAYOUTS.get(scale_layout.lower())
        if sl is None:
            raise ValueError(f"Unsupported scale_layout={scale_layout!r}")

    if not torch.compiler.is_compiling() and not gate.requires_grad and (up is None or not up.requires_grad):
        out, scales = _eager_extension().moe_fused_hadamard(
            gate, up, idx_i32, rw_f32, signs, eff_block, sc, qmode_int, gs, sm, sl, float(global_scale)
        )
    else:
        ops = load_extension()
        out, scales = ops.moe_fused_hadamard(
            gate, up, idx_i32, rw_f32, signs, eff_block, sc, qmode_int, gs, sm, sl, float(global_scale)
        )
    if qmode_int == 0:
        return out
    return out, scales


# Eagerly register torch.ops.flash_hadamard.*, fake kernels, and autograd rules
# when the compiled CUDA extension is available so cold `torch.compile(fullgraph=True)`
# calls never trace `importlib.import_module` inside Dynamo.
try:
    load_extension()
except (ImportError, OSError):
    pass


__all__ = [
    "__version__",
    "hadamard_transform",
    "block_hadamard_transform",
    "fused_hadamard_transform",
    "swiglu_hadamard_transform",
    "rmsnorm_hadamard_quant",
    "rmsnorm_hadamard_fp8",
    "rope_hadamard_transform",
    "moe_swiglu_hadamard_quant",
    "list_catalogs",
    "get_hadamard_matrix",
    "is_symmetric",
    "load_extension",
    "active_backend",
    "compiled_archs",
]
