"""Regression tests for SGLang/vLLM adapters, in-place op schemas, HadamardRotation,
empty-tensor quantized returns, and RoPE scale/inverse contracts."""

from __future__ import annotations

import math
import warnings

import pytest
import torch

import flash_hadamard as fh
from flash_hadamard.integrations import (
    RotatedDeepSeekBlock,
    deepgemm_fp8_linear,
    quantize_weight_fp8_block128,
    sglang_per_token_group_quant_fp8,
    vllm_fused_add_rms_norm_fp8,
)
from flash_hadamard.integrations.scaled_mm import _dequant_e2m1_packed, _unswizzle_128x4
from flash_hadamard.quantization import HadamardRotation


# ---------------------------------------------------------------------------
# 1. SGLang & vLLM drop-in adapters: signature & unrotated safe defaults
# ---------------------------------------------------------------------------


def test_sglang_adapter_positional_signature_and_unrotated_default():
    """sglang_per_token_group_quant_fp8(x, 128) must match SGLang's API and not silently rotate."""
    x = torch.ones(4, 256, device="cuda", dtype=torch.bfloat16)

    # Positional group_size matching SGLang's sglang_per_token_group_quant_fp8(x, 128)
    q, s = sglang_per_token_group_quant_fp8(x, 128)
    assert q.shape == (4, 256) and q.dtype == torch.float8_e4m3fn
    assert s.shape == (4, 2) and s.dtype == torch.float32 and s.is_contiguous()
    deq = q.float() * s.repeat_interleave(128, dim=-1)
    assert torch.allclose(deq, torch.ones_like(deq), atol=1e-2, rtol=1e-2)

    # Positional SGLang flags: column_major_scales + scale_tma_aligned + scale_ue8m0
    q_cm, s_cm = sglang_per_token_group_quant_fp8(x, 128, 1e-10, True, True, False)
    assert q_cm.shape == (4, 256)
    assert s_cm.shape == (4, 2) and s_cm.stride(0) == 1 and s_cm.dtype == torch.float32

    q_ue, s_ue = sglang_per_token_group_quant_fp8(x, 128, 1e-10, True, True, True)
    assert q_ue.shape == (4, 256)
    assert s_ue.dtype == torch.int32 and s_ue.stride(0) == 1

    # Opting into Hadamard rotation explicitly produces [sqrt(128), 0, ..., 0] per block
    q_rot, s_rot = sglang_per_token_group_quant_fp8(x, 128, hadamard_block_size=128)
    deq_rot = q_rot.float() * s_rot.repeat_interleave(128, dim=-1)
    assert abs(deq_rot[0, 0].item() - math.sqrt(128)) < 0.5
    assert deq_rot[0, 1:128].abs().max().item() < 1e-3


def test_vllm_fused_add_rms_norm_fp8_unrotated_default():
    """vllm_fused_add_rms_norm_fp8 defaults to hadamard_block_size=0 (unrotated)."""
    x = torch.ones(4, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(256, device="cuda", dtype=torch.bfloat16)
    q, s = vllm_fused_add_rms_norm_fp8(x, None, w)
    deq = q.float() * s.repeat_interleave(128, dim=-1)
    assert torch.allclose(deq, torch.ones_like(deq), atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 2. Mutating in_place / residual_in_place schemas under torch.compile & opcheck
# ---------------------------------------------------------------------------


def test_inplace_custom_ops_compile_no_warning_and_exact():
    """Mutating ops must declare Tensor(a!) so torch.compile preserves side effects without warnings."""
    torch.manual_seed(11)
    x0 = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)

    @torch.compile(fullgraph=True)
    def fn_pow2(x):
        y = x.clone()
        fh.hadamard_transform(y, in_place=True)
        return 2.0 * y

    @torch.compile(fullgraph=True)
    def fn_kron(x):
        y = x.clone()
        fh.hadamard_transform(y, catalog="dao", factor=20, in_place=True)
        return 2.0 * y

    @torch.compile(fullgraph=True)
    def fn_block(x):
        y = x.clone()
        fh.block_hadamard_transform(y, 32, in_place=True)
        return 2.0 * y

    @torch.compile(fullgraph=True)
    def fn_rms_res(x, r, w):
        rc = r.clone()
        q, s, _ = fh.rmsnorm_hadamard_quant(
            x, residual=rc, norm_weight=w, hadamard_block_size=128, quant="fp8_e4m3", residual_in_place=True
        )
        return q, s, rc

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_p2 = fn_pow2(x0)
        x_k0 = torch.randn(8, 320, device="cuda", dtype=torch.bfloat16)
        out_kr = fn_kron(x_k0)
        out_bl = fn_block(x0)
        r0 = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
        w0 = torch.ones(128, device="cuda", dtype=torch.bfloat16)
        q_c, s_c, r_c = fn_rms_res(x0, r0, w0)

    alias_warnings = [w for w in caught if "must not also be an input" in str(w.message) or "may not alias" in str(w.message)]
    assert not alias_warnings, f"Unexpected PyTorch aliasing warnings: {[str(w.message) for w in alias_warnings]}"

    assert torch.allclose(out_p2, 2.0 * fh.hadamard_transform(x0), atol=1e-2, rtol=1e-2)
    assert torch.allclose(out_kr, 2.0 * fh.hadamard_transform(x_k0, catalog="dao", factor=20), atol=1e-2, rtol=1e-2)
    assert torch.allclose(out_bl, 2.0 * fh.block_hadamard_transform(x0, 32), atol=1e-2, rtol=1e-2)
    q_e, s_e, r_e = fh.rmsnorm_hadamard_quant(
        x0, residual=r0, norm_weight=w0, hadamard_block_size=128, quant="fp8_e4m3", residual_in_place=False
    )
    assert torch.equal(q_c.view(torch.uint8), q_e.view(torch.uint8))
    assert torch.allclose(s_c, s_e)
    assert torch.equal(r_c, r_e)

    # Functional ops must reject direct in_place=True calls on torch.ops
    ops = fh.load_extension()
    with pytest.raises(RuntimeError, match="hadamard_pow2_"):
        ops.hadamard_pow2(x0.clone(), 1.0 / math.sqrt(128), True, False)
    with pytest.raises(RuntimeError, match="rmsnorm_hadamard_quant_residual_"):
        ops.rmsnorm_hadamard_quant(x0, r0.clone(), w0, None, 128, 1, 128, 0, 0, 1e-6, 1.0, True)


def test_torch_library_opcheck_mutating_ops():
    """PyTorch opcheck validates schema/fake/functionalization contracts for all mutating ops."""
    ops = fh.load_extension()
    x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    torch.library.opcheck(ops.hadamard_pow2_, (x.clone(), 1.0 / math.sqrt(128), False))

    xk = torch.randn(4, 320, device="cuda", dtype=torch.bfloat16)
    hq_f32 = fh.get_hadamard_matrix("dao", 20, device="cuda", dtype=torch.float32)
    hq_bf = fh.get_hadamard_matrix("dao", 20, device="cuda", dtype=torch.bfloat16)
    torch.library.opcheck(ops.hadamard_kron_, (xk.clone(), hq_f32, hq_bf, 0, 1.0 / math.sqrt(320), False, False))

    torch.library.opcheck(ops.block_hadamard_, (x.clone(), 32, None, None, 1.0 / math.sqrt(32), False))

    r = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    torch.library.opcheck(
        ops.rmsnorm_hadamard_quant_residual_,
        (x, r.clone(), w, None, 128, 1, 128, 0, 0, 1e-6, 1.0),
    )


# ---------------------------------------------------------------------------
# 3. HadamardRotation(100, rademacher=True, allow_pad=True) & autograd backward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim,allow_pad", [(100, True), (128, False), (128, True)])
def test_hadamard_rotation_rademacher_allow_pad_and_autograd(dim: int, allow_pad: bool):
    """HadamardRotation with rademacher=True works for padded dims and supports exact autograd."""
    torch.manual_seed(23)
    mod = HadamardRotation(dim, rademacher=True, allow_pad=allow_pad, seed=7).cuda()
    x = torch.randn(6, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    y = mod(x)
    assert y.shape == (6, dim)

    # Compare against explicit signs * x -> hadamard_transform reference
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = fh.hadamard_transform(x_ref * mod.signs.float(), allow_pad=allow_pad)
    assert torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)

    grad_out = torch.randn_like(y)
    y.backward(grad_out)
    y_ref.backward(grad_out)
    assert x.grad is not None
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


def test_fused_hadamard_swiglu_and_perm_autograd():
    """fused_hadamard_transform(quant=None) computes exact gradients for x and gate with signs & perm."""
    torch.manual_seed(31)
    x = torch.randn(4, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    gate = torch.randn(4, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    signs = (torch.randint(0, 2, (64,), device="cuda", dtype=torch.int8) * 2 - 1)
    perm = torch.randperm(64, device="cuda", dtype=torch.int32)

    y = fh.fused_hadamard_transform(x, gate=gate, signs=signs, perm=perm, quant=None)

    x_ref = x.detach().clone().requires_grad_(True)
    g_ref = gate.detach().clone().requires_grad_(True)
    u_ref = x_ref.index_select(-1, perm.long()) * torch.nn.functional.silu(g_ref) * signs.float()
    y_ref = fh.hadamard_transform(u_ref)
    assert torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)

    dy = torch.randn_like(y)
    y.backward(dy)
    y_ref.backward(dy)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gate.grad, g_ref.grad, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Empty batch [0, 128] quantized outputs match fake-tensor metadata exactly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "quant,layout,scale_mode,exp_q_shape,exp_q_dtype,exp_s_shape,exp_s_dtype",
    [
        ("mxfp4", "row_major", "ocp_mx_v1_1", (0, 64), torch.uint8, (0, 4), torch.uint8),
        ("mxfp4", "blackwell_swizzled_128x4", "ocp_mx_v1_1", (0, 64), torch.uint8, (0, 4), torch.uint8),
        ("nvfp4", "row_major", "fp32_exact", (0, 64), torch.uint8, (0, 8), torch.float8_e4m3fn),
        ("nvfp4", "blackwell_swizzled_128x4", "four_over_six_mse", (0, 64), torch.uint8, (0, 8), torch.float8_e4m3fn),
        ("fp8_e4m3", "row_major", "fp32_exact", (0, 128), torch.float8_e4m3fn, (0, 1), torch.float32),
        ("fp8_e4m3", "blackwell_swizzled_128x4", "ue8m0_pow2", (0, 128), torch.float8_e4m3fn, (0, 4), torch.uint8),
    ],
)
def test_empty_batch_quantized_shapes_and_dtypes(
    quant, layout, scale_mode, exp_q_shape, exp_q_dtype, exp_s_shape, exp_s_dtype
):
    """Empty [0, 128] inputs must emit exact quantized shapes/dtypes (eager and torch.compile)."""
    x = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    gs = 128 if quant == "fp8_e4m3" else None

    q, s = fh.fused_hadamard_transform(x, quant=quant, group_size=gs, scale_mode=scale_mode, scale_layout=layout)
    assert tuple(q.shape) == exp_q_shape and q.dtype == exp_q_dtype
    assert tuple(s.shape) == exp_s_shape and s.dtype == exp_s_dtype

    # Also verify under torch.compile (confirms FakeTensor and C++ agree)
    compiled = torch.compile(fullgraph=True)(
        lambda t: fh.fused_hadamard_transform(t, quant=quant, group_size=gs, scale_mode=scale_mode, scale_layout=layout)
    )
    qc, sc = compiled(x)
    assert tuple(qc.shape) == exp_q_shape and qc.dtype == exp_q_dtype
    assert tuple(sc.shape) == exp_s_shape and sc.dtype == exp_s_dtype

    # Same contract on rmsnorm_hadamard_quant
    qr, sr = fh.rmsnorm_hadamard_quant(
        x, hadamard_block_size=128, quant=quant, group_size=gs, scale_mode=scale_mode, scale_layout=layout
    )
    assert tuple(qr.shape) == exp_q_shape and qr.dtype == exp_q_dtype
    assert tuple(sr.shape) == exp_s_shape and sr.dtype == exp_s_dtype


# ---------------------------------------------------------------------------
# 5. RoPE inverse scale condition verification
# ---------------------------------------------------------------------------


def test_rope_inverse_scale_contract():
    """Verify forward -> inverse_rope=True gives (s_fwd * s_inv * D) * x."""
    torch.manual_seed(41)
    D = 64
    x = torch.randn(2, 4, D, device="cuda", dtype=torch.float32)
    cos = torch.ones(2, D // 2, device="cuda", dtype=torch.float32)
    sin = torch.zeros(2, D // 2, device="cuda", dtype=torch.float32)

    # Default orthonormal scale (1/sqrt(D)): exact round-trip
    y_default = fh.rope_hadamard_transform(x, cos, sin)
    x_rt_default = fh.rope_hadamard_transform(y_default, cos, sin, inverse_rope=True)
    assert torch.allclose(x_rt_default, x, atol=1e-4, rtol=1e-4)

    # Custom forward scale=1.0: exact inverse requires scale=1/D
    y_s1 = fh.rope_hadamard_transform(x, cos, sin, scale=1.0)
    x_rt_s1 = fh.rope_hadamard_transform(y_s1, cos, sin, scale=1.0 / D, inverse_rope=True)
    assert torch.allclose(x_rt_s1, x, atol=1e-4, rtol=1e-4)

    # Same scale=1.0 on both passes yields D * x as documented
    x_scaled = fh.rope_hadamard_transform(y_s1, cos, sin, scale=1.0, inverse_rope=True)
    assert torch.allclose(x_scaled, D * x, atol=1e-3, rtol=1e-4)


# ---------------------------------------------------------------------------
# 6. Round 2 deep-audit regression tests
# ---------------------------------------------------------------------------


def _dequant_fp8(q: torch.Tensor, s: torch.Tensor, group_size: int, layout: str, scale_mode: str) -> torch.Tensor:
    rows, dim = q.shape
    num_groups = dim // group_size
    if layout == "blackwell_swizzled_128x4":
        s_log = _unswizzle_128x4(s, rows, num_groups)
    else:
        s_log = s
    if s_log.dtype == torch.uint8:
        s_f = torch.pow(2.0, s_log.to(torch.float32) - 127.0)
    else:
        s_f = s_log.to(torch.float32)
    return q.float() * s_f.repeat_interleave(group_size, dim=-1)


def _dequant_nvfp4(q: torch.Tensor, s: torch.Tensor, layout: str, global_scale: float = 1.0) -> torch.Tensor:
    rows = q.shape[0]
    dim = q.shape[1] * 2
    num_groups = dim // 16
    s_log = _unswizzle_128x4(s, rows, num_groups) if layout == "blackwell_swizzled_128x4" else s
    return _dequant_e2m1_packed(q) * (s_log.float() * global_scale).repeat_interleave(16, dim=-1)


def _dequant_mxfp4(q: torch.Tensor, s: torch.Tensor, layout: str) -> torch.Tensor:
    rows = q.shape[0]
    dim = q.shape[1] * 2
    num_groups = dim // 32
    s_log = _unswizzle_128x4(s, rows, num_groups) if layout == "blackwell_swizzled_128x4" else s
    s_f = torch.pow(2.0, s_log.to(torch.float32) - 127.0)
    return _dequant_e2m1_packed(q) * s_f.repeat_interleave(32, dim=-1)


@pytest.mark.parametrize(
    "layout,scale_mode",
    [
        ("row_major", "fp32_exact"),
        ("row_major", "ue8m0_pow2"),
        ("blackwell_swizzled_128x4", "ue8m0_pow2"),
    ],
)
def test_portable_fallback_fp8_wide_groups(layout: str, scale_mode: str):
    """dim=16384 FP8 with group_size=8192 (>4096 chunk) must populate all 2 groups accurately."""
    torch.manual_seed(51)
    x = torch.randn(4, 16384, device="cuda", dtype=torch.bfloat16)
    ref = fh.hadamard_transform(x.float())

    q, s = fh.fused_hadamard_transform(
        x, quant="fp8_e4m3", group_size=8192, scale_mode=scale_mode, scale_layout=layout
    )
    assert q.shape == (4, 16384) and q.dtype == torch.float8_e4m3fn
    deq = _dequant_fp8(q, s, 8192, layout, scale_mode)
    # Check both halves (group 0 and group 1) separately to catch dropped tail groups
    for g in range(2):
        sl = slice(g * 8192, (g + 1) * 8192)
        cos = torch.nn.functional.cosine_similarity(deq[:, sl].flatten(), ref[:, sl].flatten(), dim=0).item()
        assert cos > 0.995, f"FP8 wide group {g} ({layout}, {scale_mode}) cosine={cos:.6f}"


@pytest.mark.parametrize("layout", ["row_major", "blackwell_swizzled_128x4"])
@pytest.mark.parametrize("scale_mode", ["fp32_exact", "four_over_six_mse"])
def test_portable_fallback_nvfp4_dim16(layout: str, scale_mode: str):
    """dim=16 NVFP4 in portable_fallback must not deadlock warp shuffles and must match reference."""
    torch.manual_seed(53)
    x = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16)
    ref = fh.hadamard_transform(x.float())

    q, s = fh.fused_hadamard_transform(
        x, quant="nvfp4", scale_mode=scale_mode, scale_layout=layout
    )
    assert q.shape == (16, 8) and q.dtype == torch.uint8
    deq = _dequant_nvfp4(q, s, layout)
    cos = torch.nn.functional.cosine_similarity(deq.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.97, f"NVFP4 dim=16 ({layout}, {scale_mode}) cosine={cos:.6f}"


@pytest.mark.parametrize("quant,gs", [
    (None, None),
    ("fp8_e4m3", None),
    ("fp8_e4m3", 128),
    ("mxfp4", None),
    ("nvfp4", None),
])
def test_moe_dim8192_fullrow_and_wide_group(quant, gs):
    """moe_swiglu_hadamard_quant supports dim=8192 full-row (block=0) and block=128 with gs=8192."""
    torch.manual_seed(59)
    gate = torch.randn(3, 8192, device="cuda", dtype=torch.float32 if quant is None else torch.bfloat16)
    up = torch.randn_like(gate)
    idx = torch.tensor([2, 0, 1, 2], device="cuda", dtype=torch.int32)
    rw = torch.tensor([0.6, 0.4, 0.8, 0.2], device="cuda", dtype=torch.float32)

    swiglu = torch.nn.functional.silu(gate.float()[idx.long()]) * up.float()[idx.long()] * rw[:, None]
    ref_full = fh.hadamard_transform(swiglu)

    out = fh.moe_swiglu_hadamard_quant(
        gate, up, token_indices=idx, router_weights=rw, hadamard_block_size=0, quant=quant, group_size=gs
    )
    if quant is None:
        assert out.shape == (4, 8192) and out.dtype == torch.float32
        assert torch.allclose(out, ref_full, atol=1e-3, rtol=1e-3)
    else:
        q, s = out
        if quant == "fp8_e4m3":
            eff_gs = gs if gs is not None else 8192
            deq = _dequant_fp8(q, s, eff_gs, "row_major", "fp32_exact")
            thresh = 0.995
        elif quant == "mxfp4":
            deq = _dequant_mxfp4(q, s, "row_major")
            thresh = 0.96
        else:
            deq = _dequant_nvfp4(q, s, "row_major")
            thresh = 0.97
        cos = torch.nn.functional.cosine_similarity(deq.flatten(), ref_full.flatten(), dim=0).item()
        assert cos > thresh, f"MoE dim=8192 full-row ({quant}, gs={gs}) cosine={cos:.6f}"

    # Also test blocked Hadamard (block=128) with wide FP8 group_size=8192 (>4096 SMEM limit)
    if quant == "fp8_e4m3" and gs is None:
        ref_blk = fh.block_hadamard_transform(swiglu, 128)
        qb, sb = fh.moe_swiglu_hadamard_quant(
            gate, up, token_indices=idx, router_weights=rw, hadamard_block_size=128, quant="fp8_e4m3", group_size=8192
        )
        assert qb.shape == (4, 8192) and sb.shape == (4, 1)
        deqb = _dequant_fp8(qb, sb, 8192, "row_major", "fp32_exact")
        cos_b = torch.nn.functional.cosine_similarity(deqb.flatten(), ref_blk.flatten(), dim=0).item()
        assert cos_b > 0.995, f"MoE dim=8192 block=128 gs=8192 cosine={cos_b:.6f}"


@pytest.mark.parametrize("dim", [128, 4096])
@pytest.mark.parametrize("quant", ["fp8_e4m3", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("layout", ["row_major", "blackwell_swizzled_128x4"])
def test_negative_scale_quant_parity(dim: int, quant: str, layout: str):
    """Negative scale must preserve positive quantization scales and negate dequantized values."""
    torch.manual_seed(61)
    x = torch.randn(4, dim, device="cuda", dtype=torch.bfloat16)
    pos = 1.0 / math.sqrt(dim)
    gs = 128 if quant == "fp8_e4m3" else None
    smode = "ue8m0_pow2" if (quant == "fp8_e4m3" and layout == "blackwell_swizzled_128x4") else "fp32_exact"

    qp, sp = fh.fused_hadamard_transform(
        x, scale=pos, quant=quant, group_size=gs, scale_mode=smode, scale_layout=layout
    )
    qn, sn = fh.fused_hadamard_transform(
        x, scale=-pos, quant=quant, group_size=gs, scale_mode=smode, scale_layout=layout
    )

    assert torch.allclose(sp.float(), sn.float(), atol=1e-6, rtol=1e-4), (
        f"Negative scale corrupted scales for dim={dim}, quant={quant}, layout={layout}"
    )
    if quant == "fp8_e4m3":
        dp = _dequant_fp8(qp, sp, 128, layout, smode)
        dn = _dequant_fp8(qn, sn, 128, layout, smode)
    elif quant == "mxfp4":
        dp = _dequant_mxfp4(qp, sp, layout)
        dn = _dequant_mxfp4(qn, sn, layout)
    else:
        dp = _dequant_nvfp4(qp, sp, layout)
        dn = _dequant_nvfp4(qn, sn, layout)
    cos = torch.nn.functional.cosine_similarity(dn.flatten(), (-dp).flatten(), dim=0).item()
    assert cos > 0.9999, f"Negative scale dequant mismatch dim={dim} {quant} {layout}: cos={cos:.6f}"


def test_inplace_rejects_overlapping_kron_and_block():
    """in_place=True must reject expanded / overlapping views on Kronecker & block ops, while permitting row-strided slices."""
    # Expanded (stride 0) view
    base_k = torch.randn(1, 320, device="cuda", dtype=torch.bfloat16)
    exp_k = base_k.expand(4, 320)
    with pytest.raises(RuntimeError, match="in_place=True"):
        fh.hadamard_transform(exp_k, catalog="dao", factor=20, in_place=True)

    # Overlapping as_strided view
    flat_k = torch.randn(640, device="cuda", dtype=torch.bfloat16)
    ov_k = flat_k.as_strided((4, 320), (16, 1))
    with pytest.raises(RuntimeError, match="in_place=True"):
        fh.hadamard_transform(ov_k, catalog="dao", factor=20, in_place=True)

    # Non-overlapping 2D row-strided slice must still work and mutate in-place
    buf_k = torch.randn(4, 384, device="cuda", dtype=torch.bfloat16)
    sl_k = buf_k[:, :320]
    ref_k = fh.hadamard_transform(sl_k.clone(), catalog="dao", factor=20)
    out_k = fh.hadamard_transform(sl_k, catalog="dao", factor=20, in_place=True)
    assert out_k.data_ptr() == sl_k.data_ptr()
    assert torch.allclose(sl_k, ref_k, atol=1e-2, rtol=1e-2)

    # Same checks for block_hadamard_transform
    base_b = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="in_place=True"):
        fh.block_hadamard_transform(base_b.expand(4, 128), 32, in_place=True)

    flat_b = torch.randn(256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="in_place=True"):
        fh.block_hadamard_transform(flat_b.as_strided((4, 128), (16, 1)), 32, in_place=True)

    buf_b = torch.randn(4, 160, device="cuda", dtype=torch.bfloat16)
    sl_b = buf_b[:, :128]
    ref_b = fh.block_hadamard_transform(sl_b.clone(), 32)
    out_b = fh.block_hadamard_transform(sl_b, 32, in_place=True)
    assert out_b.data_ptr() == sl_b.data_ptr()
    assert torch.allclose(sl_b, ref_b, atol=1e-2, rtol=1e-2)


def test_empty_batch_validation_kron_and_block():
    """Empty [0, D] tensors must still validate dimensions and device before early return."""
    empty_13 = torch.empty(0, 13, device="cuda", dtype=torch.bfloat16)
    with pytest.raises((ValueError, RuntimeError)):
        fh.hadamard_transform(empty_13, catalog="dao", factor=20, allow_pad=False)

    empty_100 = torch.empty(0, 100, device="cuda", dtype=torch.bfloat16)
    with pytest.raises((ValueError, RuntimeError)):
        fh.block_hadamard_transform(empty_100, 32)

    empty_cpu = torch.empty(0, 128, device="cpu", dtype=torch.bfloat16)
    with pytest.raises((ValueError, RuntimeError)):
        fh.hadamard_transform(empty_cpu)
    with pytest.raises((ValueError, RuntimeError)):
        fh.block_hadamard_transform(empty_cpu, 32)


def test_rope_rejects_mismatched_cos_sin():
    """rope_hadamard_transform must reject mismatched cos/sin shapes instead of reading OOB."""
    x = torch.randn(4, 2, 64, device="cuda", dtype=torch.bfloat16)
    cos_1d = torch.ones(1, 32, device="cuda", dtype=torch.float32)
    sin_4d = torch.zeros(4, 32, device="cuda", dtype=torch.float32)
    with pytest.raises((ValueError, RuntimeError)):
        fh.rope_hadamard_transform(x, cos_1d, sin_4d)

    cos_bad = torch.ones(4, 16, device="cuda", dtype=torch.float32)
    sin_bad = torch.zeros(4, 16, device="cuda", dtype=torch.float32)
    with pytest.raises((ValueError, RuntimeError)):
        fh.rope_hadamard_transform(x, cos_bad, sin_bad)


def test_moe_rejects_nonempty_indices_on_empty_gate():
    """moe_swiglu_hadamard_quant must reject non-empty token_indices when gate/up has 0 rows."""
    gate = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    up = torch.empty(0, 128, device="cuda", dtype=torch.bfloat16)
    bad_idx = torch.tensor([0], device="cuda", dtype=torch.int32)
    with pytest.raises((ValueError, RuntimeError)):
        fh.moe_swiglu_hadamard_quant(gate, up, token_indices=bad_idx, hadamard_block_size=128, quant="fp8_e4m3")

    # Empty token_indices on empty gate succeeds cleanly
    empty_idx = torch.empty(0, device="cuda", dtype=torch.int32)
    q, s = fh.moe_swiglu_hadamard_quant(gate, up, token_indices=empty_idx, hadamard_block_size=128, quant="fp8_e4m3")
    assert q.shape == (0, 128) and q.dtype == torch.float8_e4m3fn
    assert s.shape == (0, 1) and s.dtype == torch.float32


@pytest.mark.parametrize("K,N", [(256, 256), (384, 256), (768, 512)])
@pytest.mark.parametrize("M", [16, 7])
def test_deepgemm_fp8_linear_non_512_k(K: int, N: int, M: int):
    """deepgemm_fp8_linear must handle K not divisible by 512 (scale_b 4-row TMA alignment)."""
    torch.manual_seed(67)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (K ** -0.5)
    norm_w = torch.ones(K, device="cuda", dtype=torch.bfloat16)
    w_fp8_t, s_b_t = quantize_weight_fp8_block128(w, hadamard_block_size=128)

    y = deepgemm_fp8_linear(x, w_fp8_t, s_b_t, norm_weight=norm_w, hadamard_block_size=128)
    assert y.shape == (M, N) and y.dtype == torch.bfloat16

    # Reference RMSNorm + Linear
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    y_ref = torch.nn.functional.linear(normed, w)
    cos = torch.nn.functional.cosine_similarity(y.float().flatten(), y_ref.float().flatten(), dim=0).item()
    assert cos > 0.995, f"deepgemm_fp8_linear M={M}, K={K}, N={N} cosine={cos:.6f}"


@pytest.mark.parametrize("hidden_size,intermediate_size", [(256, 512), (384, 384)])
def test_rotated_deepseek_block_non_512_k(hidden_size: int, intermediate_size: int):
    """RotatedDeepSeekBlock must work end-to-end when hidden_size is not a multiple of 512."""
    torch.manual_seed(71)
    blk = RotatedDeepSeekBlock(hidden_size=hidden_size, intermediate_size=intermediate_size).cuda()
    x = torch.randn(2, 8, hidden_size, device="cuda", dtype=torch.bfloat16)
    res = torch.randn_like(x)
    y, res_out = blk(x, res)
    y_ref, res_ref = blk.forward_bf16_reference(x, res)
    assert torch.equal(res_out, res_ref)
    cos = torch.nn.functional.cosine_similarity(y.float().flatten(), y_ref.float().flatten(), dim=0).item()
    assert cos > 0.995, f"RotatedDeepSeekBlock ({hidden_size}, {intermediate_size}) cosine={cos:.6f}"
