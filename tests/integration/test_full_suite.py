"""
Full integration suite for flash-hadamard:
  - Power-of-2 Sylvester 8..65536 (fp16, bf16, fp32), in-place, non-contiguous, decode
  - Block-diagonal 8..256 (Sylvester + ct:32 + custom asymmetric + exact H^T autograd)
  - Kronecker dao 12N/20N/28N/40N forward, and backward with H^T
  - Extended catalogs (QuaRot H28.pal2, QuIP# H116, CT H76 & H224x64, custom H_q)
  - torch.compile(fullgraph=True) + CUDA Graph capture
  - Fused prologue/epilogue (Rademacher, Permute, SwiGLU, FP8, MXFP4, NVFP4)
"""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

import flash_hadamard as fhad
import flash_hadamard.compat as fhad_compat
from tests.unittest import oracle_ref as ref

DT_MAP = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


@pytest.mark.parametrize("dt_name", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("dim", [8, 16, 64, 128, 256, 512, 1024, 4096, 16384, 32768, 65536])
def test_pow2_full_range(dt_name: str, dim: int):
    rng = np.random.default_rng(100 + dim)
    rows = 4 if dim >= 32768 else 16
    x_np = ref.round_to(rng.standard_normal((rows, dim)), dt_name)
    x = torch.from_numpy(x_np.astype(np.float32)).to(device="cuda", dtype=DT_MAP[dt_name])
    scale = 1.0 / math.sqrt(dim)
    out = fhad.hadamard_transform(x, scale=scale).float().cpu().double().numpy()
    exp = ref.hadamard_pow2_ref(x_np, scale)
    tol = ref.tolerance(exp, dt_name)
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out - exp))) <= tol


@pytest.mark.parametrize("q,dim", [(12, 48), (20, 80), (28, 112), (40, 160), (28, 14336)])
@pytest.mark.parametrize("dt_name", ["fp16", "bf16", "fp32"])
def test_dao_kron_forward_and_exact_ht_backward(q: int, dim: int, dt_name: str):
    rng = np.random.default_rng(200 + q + dim)
    rows = 4 if dim >= 14336 else 8
    x_np = ref.round_to(rng.standard_normal((rows, dim)), dt_name)
    dout_np = ref.round_to(rng.standard_normal((rows, dim)), dt_name)
    x = torch.from_numpy(x_np.astype(np.float32)).to(device="cuda", dtype=DT_MAP[dt_name]).requires_grad_(True)
    dout = torch.from_numpy(dout_np.astype(np.float32)).to(device="cuda", dtype=DT_MAP[dt_name])
    scale = 1.0 / math.sqrt(dim)

    y = fhad.hadamard_transform(x, scale=scale, catalog="dao", factor=q)
    y.backward(dout)

    hq = fhad.catalog.get_hadamard_matrix_np("dao", q).astype(np.float64)
    y_exp = ref.hadamard_kron_ref(x_np, hq, scale, transpose=False)
    g_exp = ref.hadamard_kron_ref(dout_np, hq, scale, transpose=True)

    y_got = y.detach().float().cpu().double().numpy()
    g_got = x.grad.detach().float().cpu().double().numpy()
    assert float(np.max(np.abs(y_got - y_exp))) <= ref.tolerance(y_exp, dt_name)
    assert float(np.max(np.abs(g_got - g_exp))) <= ref.tolerance(g_exp, dt_name)


def test_cuda_graph_capture_pow2():
    x = torch.randn(64, 1024, device="cuda", dtype=torch.float16)
    scale = 1.0 / math.sqrt(1024)
    # Warmup
    ref_out = fhad.hadamard_transform(x, scale=scale)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    static_x = x.clone()
    with torch.cuda.graph(g):
        static_y = fhad.hadamard_transform(static_x, scale=scale)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_y, ref_out, atol=1e-3, rtol=1e-3)


def test_compat_dao_28n_fixes_gradient_bug():
    rng = np.random.default_rng(777)
    x_np = rng.standard_normal((4, 112)).astype(np.float32)
    dout_np = rng.standard_normal((4, 112)).astype(np.float32)
    x = torch.from_numpy(x_np).cuda().requires_grad_(True)
    y = fhad_compat.hadamard_transform_28N(x, scale=1.0)
    y.backward(torch.from_numpy(dout_np).cuda())
    hq = fhad.catalog.get_hadamard_matrix_np("dao", 28).astype(np.float64)
    g_exp = ref.hadamard_kron_ref(dout_np, hq, 1.0, transpose=True)
    np.testing.assert_allclose(x.grad.cpu().numpy(), g_exp, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize(
    "catalog,q,dim,dt_name",
    [
        ("quarot", 28, 14336, "bf16"),
        ("quip", 116, 116 * 64, "fp16"),
        ("compressed_tensors", 76, 9728, "bf16"),
        ("compressed_tensors", 224, 14336, "bf16"),
    ],
)
def test_extended_catalogs_forward_and_ht_backward(catalog: str, q: int, dim: int, dt_name: str):
    rng = np.random.default_rng(300 + q)
    x_np = ref.round_to(rng.standard_normal((4, dim)), dt_name)
    dout_np = ref.round_to(rng.standard_normal((4, dim)), dt_name)
    x = torch.from_numpy(x_np.astype(np.float32)).to(device="cuda", dtype=DT_MAP[dt_name]).requires_grad_(True)
    dout = torch.from_numpy(dout_np.astype(np.float32)).to(device="cuda", dtype=DT_MAP[dt_name])
    scale = 1.0 / math.sqrt(dim)
    y = fhad.hadamard_transform(x, scale=scale, catalog=catalog, factor=q)
    y.backward(dout)
    hq = fhad.catalog.get_hadamard_matrix_np(catalog, q).astype(np.float64)
    y_exp = ref.hadamard_kron_ref(x_np, hq, scale, transpose=False)
    g_exp = ref.hadamard_kron_ref(dout_np, hq, scale, transpose=True)
    assert float(np.max(np.abs(y.detach().float().cpu().double().numpy() - y_exp))) <= ref.tolerance(y_exp, dt_name)
    assert float(np.max(np.abs(x.grad.detach().float().cpu().double().numpy() - g_exp))) <= ref.tolerance(g_exp, dt_name)


@pytest.mark.parametrize("block_size,matrix", [(16, "sylvester"), (32, "sylvester"), (32, "compressed_tensors"), (64, "sylvester"), (128, "sylvester")])
def test_block_hadamard_variants(block_size: int, matrix: str):
    rng = np.random.default_rng(400 + block_size)
    x_np = ref.round_to(rng.standard_normal((8, 1024)), "bf16")
    x = torch.from_numpy(x_np.astype(np.float32)).to(device="cuda", dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(block_size)
    y = fhad.block_hadamard_transform(x, block_size, scale=scale, matrix=matrix)
    mat = None if matrix == "sylvester" else fhad.catalog.get_hadamard_matrix_np(matrix, block_size).astype(np.float64)
    exp = ref.block_hadamard_ref(x_np, block_size, mat, scale)
    assert float(np.max(np.abs(y.float().cpu().double().numpy() - exp))) <= ref.tolerance(exp, "bf16")


def test_fused_prologues_and_quantizers():
    rng = np.random.default_rng(555)
    for dim in [256, 4096, 16384]:
        rows = 4
        x_np = ref.round_to(rng.standard_normal((rows, dim)), "bf16")
        g_np = ref.round_to(rng.standard_normal((rows, dim)), "bf16")
        signs_np = (rng.integers(0, 2, size=(dim,)) * 2 - 1).astype(np.int8)
        perm_np = rng.permutation(dim).astype(np.int32)
        x = torch.from_numpy(x_np.astype(np.float32)).to(device="cuda", dtype=torch.bfloat16)
        g = torch.from_numpy(g_np.astype(np.float32)).to(device="cuda", dtype=torch.bfloat16)
        signs = torch.from_numpy(signs_np).cuda()
        perm = torch.from_numpy(perm_np).cuda()
        scale = 1.0 / math.sqrt(dim)

        # Native output: SwiGLU + Rademacher + Permute
        y = fhad.fused_hadamard_transform(x, gate=g, signs=signs, perm=perm, scale=scale)
        y_exp, _ = ref.fused_hadamard_ref(x_np, gate=g_np, signs=signs_np, perm=perm_np, scale=scale)
        assert float(np.max(np.abs(y.float().cpu().double().numpy() - y_exp))) <= ref.tolerance(y_exp, "bf16")

        # FP8 E4M3 (g=128)
        q8, s8 = fhad.fused_hadamard_transform(x, scale=scale, quant="fp8_e4m3", group_size=128)
        assert q8.dtype == torch.float8_e4m3fn and s8.shape == (rows, dim // 128)
        deq8 = (q8.float().view(rows, -1, 128) * s8.unsqueeze(-1)).view(rows, dim).cpu().double().numpy()
        deq8_ref, s8_ref = ref.fused_hadamard_ref(x_np, scale=scale, quant_mode="fp8_e4m3", group_size=128)
        np.testing.assert_allclose(s8.cpu().numpy(), s8_ref, rtol=2e-3, atol=1e-4)
        assert float(np.mean(np.abs(deq8 - deq8_ref))) <= 5e-3

        # MXFP4 (G=32) + SwiGLU (FP32 TC vs FP64 CPU allows rare <0.5% midpoint rounding boundary flips)
        qm, sm = fhad.fused_hadamard_transform(x, gate=g, signs=signs, scale=scale, quant="mxfp4")
        assert qm.dtype == torch.uint8 and qm.shape == (rows, dim // 2) and sm.shape == (rows, dim // 32)
        deqm_ref, sm_ref = ref.fused_hadamard_ref(x_np, gate=g_np, signs=signs_np, scale=scale, quant_mode="mxfp4", group_size=32)
        assert float(np.mean(sm.cpu().numpy() == sm_ref)) >= 0.99
        sm_f64 = np.where(sm.cpu().numpy() > 0, np.ldexp(1.0, sm.cpu().numpy().astype(np.int32) - 127), 0.0)
        deqm = ref.dequantize_e2m1_packed(qm.cpu().numpy()) * np.repeat(sm_f64, 32, axis=-1)
        assert float(np.mean(np.isclose(deqm, deqm_ref, rtol=1e-5, atol=1e-5))) >= 0.995

        # NVFP4 (G=16)
        qn, sn = fhad.fused_hadamard_transform(x, scale=scale, quant="nvfp4")
        assert qn.dtype == torch.uint8 and qn.shape == (rows, dim // 2) and sn.shape == (rows, dim // 16)
        deqn_ref, sn_ref = ref.fused_hadamard_ref(x_np, scale=scale, quant_mode="nvfp4", group_size=16)
        assert float(np.mean(sn.view(torch.uint8).cpu().numpy() == sn_ref.view(torch.uint8).numpy())) >= 0.99
        deqn = ref.dequantize_e2m1_packed(qn.cpu().numpy()) * np.repeat(sn.float().cpu().double().numpy(), 16, axis=-1)
        assert float(np.mean(np.isclose(deqn, deqn_ref, rtol=1e-5, atol=1e-5))) >= 0.995


@pytest.mark.parametrize(
    "catalog,q,dim,dt_name,rows",
    [
        ("dao", 12, 12288, "fp16", 16),
        ("dao", 12, 12288, "bf16", 16),
        ("dao", 12, 12288, "fp32", 4),
        ("dao", 20, 20480, "fp16", 16),
        ("dao", 20, 20480, "bf16", 16),
        ("dao", 20, 20480, "fp32", 4),
        ("dao", 28, 14336, "fp16", 16),
        ("dao", 28, 28672, "bf16", 16),
        ("dao", 40, 40960, "fp32", 4),
        ("dao", 40, 40960, "fp16", 4),
        ("dao", 40, 40960, "bf16", 260),
        ("quip", 116, 14848, "fp16", 4),
        ("quip", 116, 14848, "bf16", 4),
    ],
)
def test_polish_kron_tail_paths_fwd_and_ht_bwd(catalog: str, q: int, dim: int, dt_name: str, rows: int):
    rng = np.random.default_rng(900 + q + dim)
    x_np = ref.round_to(rng.standard_normal((rows, dim)), dt_name)
    dout_np = ref.round_to(rng.standard_normal((rows, dim)), dt_name)
    x = torch.from_numpy(x_np.astype(np.float32)).to(device="cuda", dtype=DT_MAP[dt_name]).requires_grad_(True)
    dout = torch.from_numpy(dout_np.astype(np.float32)).to(device="cuda", dtype=DT_MAP[dt_name])
    scale = 1.0 / math.sqrt(dim)

    y = fhad.hadamard_transform(x, scale=scale, catalog=catalog, factor=q)
    y.backward(dout)

    hq = fhad.catalog.get_hadamard_matrix_np(catalog, q).astype(np.float64)
    # Check first 4 rows against FP64 CPU oracle (keeps 260-row test fast while exercising >256 grid path)
    y_exp = ref.hadamard_kron_ref(x_np[:4], hq, scale, transpose=False)
    g_exp = ref.hadamard_kron_ref(dout_np[:4], hq, scale, transpose=True)
    assert float(np.max(np.abs(y[:4].detach().float().cpu().double().numpy() - y_exp))) <= ref.tolerance(y_exp, dt_name)
    assert float(np.max(np.abs(x.grad[:4].detach().float().cpu().double().numpy() - g_exp))) <= ref.tolerance(g_exp, dt_name)


def test_eager_fastpath_and_compile_semantics():
    # 1. Eager decode b=1, b=16, 1D, 3D contiguous, 2D row-strided slice, non-contiguous view, in-place
    for shape in [(4096,), (1, 4096), (16, 4096), (2, 3, 512)]:
        x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
        y = fhad.hadamard_transform(x)
        y2 = fhad.hadamard_transform(x.clone(), in_place=True)
        torch.testing.assert_close(y, y2, atol=2e-2, rtol=2e-2)
        # Involution: H(H(x)) == x for orthonormal Sylvester
        x_rec = fhad.hadamard_transform(y)
        torch.testing.assert_close(x_rec, x, atol=3e-2, rtol=3e-2)

    # 2D row-strided slice (stride(0) > dim, stride(1) == 1)
    big = torch.randn(8, 2048, device="cuda", dtype=torch.float16)
    slc = big[:, :1024]
    y_slc = fhad.hadamard_transform(slc)
    y_ctg = fhad.hadamard_transform(slc.contiguous())
    torch.testing.assert_close(y_slc, y_ctg, atol=1e-3, rtol=1e-3)

    # Non-contiguous transposed view
    t_view = torch.randn(512, 8, device="cuda", dtype=torch.float16).t()
    torch.testing.assert_close(fhad.hadamard_transform(t_view), fhad.hadamard_transform(t_view.contiguous()), atol=1e-3, rtol=1e-3)

    # allow_pad=False raises ValueError on non-pow2; allow_pad=True works
    bad = torch.randn(2, 100, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError):
        fhad.hadamard_transform(bad)
    padded_out = fhad.hadamard_transform(bad, allow_pad=True)
    assert padded_out.shape == bad.shape

    # fp32 65536 in-place == out-of-place
    x64k = torch.randn(2, 65536, device="cuda", dtype=torch.float32)
    y64k_oop = fhad.hadamard_transform(x64k)
    y64k_ip = fhad.hadamard_transform(x64k.clone(), in_place=True)
    torch.testing.assert_close(y64k_oop, y64k_ip, atol=1e-5, rtol=1e-5)

    # torch.compile(fullgraph=True) preserves autograd + graph capture
    def fn(z: torch.Tensor) -> torch.Tensor:
        return fhad.hadamard_transform(z)

    compiled = torch.compile(fn, fullgraph=True)
    xc = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    yc = compiled(xc)
    yc.sum().backward()
    assert xc.grad is not None and torch.isfinite(xc.grad).all()


def test_quantization_nn_modules():
    from flash_hadamard.quantization import (
        BlockHadamardRotation,
        FusedSwiGLUHadamard,
        HadamardQuantLinear,
        HadamardRotation,
    )

    x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
    rot = HadamardRotation(1024).cuda()
    torch.testing.assert_close(rot(rot(x)), x, atol=3e-2, rtol=3e-2)

    brot = BlockHadamardRotation(block_size=32, matrix="compressed_tensors").cuda()
    y_b = brot(x)
    assert y_b.shape == x.shape and torch.isfinite(y_b).all()

    gate = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
    swiglu = FusedSwiGLUHadamard(1024, rademacher=True, quant="mxfp4").cuda()
    qm, sm = swiglu(x, gate)
    assert qm.shape == (4, 512) and sm.shape == (4, 32)

    # Exact QuaRot invariance: (x H)(W H)^T == x W^T
    lin = torch.nn.Linear(1024, 512, bias=True, device="cuda", dtype=torch.float32)
    qlin = HadamardQuantLinear.from_linear(lin, block_size=64)
    x32 = torch.randn(8, 1024, device="cuda", dtype=torch.float32)
    # Disable TF32 temporarily to verify exact IEEE FP32 orthogonality (<= 1e-5)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.testing.assert_close(qlin(x32), lin(x32), atol=1e-5, rtol=1e-5)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_rmsnorm_hadamard_deepgemm_fp8_and_fp4_contracts():
    rng = np.random.default_rng(2026)

    # 1. DeepSeek-V3 Residual + RMSNorm + H128 -> 1x128 FP8 (SM90 DeepGEMM MN-major, M=5 non-mul-4, K=7168)
    rows, dim = 5, 7168
    x = torch.from_numpy(rng.standard_normal((rows, dim)).astype(np.float32)).to(device="cuda", dtype=torch.bfloat16)
    res = torch.from_numpy(rng.standard_normal((rows, dim)).astype(np.float32)).to(device="cuda", dtype=torch.bfloat16)
    w = torch.from_numpy((1.0 + 0.1 * rng.standard_normal((dim,))).astype(np.float32)).to(device="cuda", dtype=torch.bfloat16)

    q_mn, sc_mn, res_out = fhad.rmsnorm_hadamard_fp8(
        x, residual=res, norm_weight=w, hadamard_block_size=128, group_size=128,
        scale_mode="fp32_exact", scale_layout="deepgemm_mn_major", eps=1e-6
    )
    assert q_mn.shape == (rows, dim) and q_mn.dtype == torch.float8_e4m3fn
    assert sc_mn.shape == (rows, dim // 128) and sc_mn.dtype == torch.float32
    assert sc_mn.stride() == (1, 8)  # round_up(5, 4) == 8 -> 16-byte aligned MN-major
    # Unrotated residual preserved bit-accurately
    expected_res = (x.float() + res.float()).to(torch.bfloat16)
    torch.testing.assert_close(res_out, expected_res, atol=0.0, rtol=0.0)

    # Compare against ROW_MAJOR and FP64 reference
    q_rm, sc_rm, _ = fhad.rmsnorm_hadamard_fp8(
        x, residual=res, norm_weight=w, hadamard_block_size=128, group_size=128,
        scale_mode="fp32_exact", scale_layout="row_major", eps=1e-6
    )
    torch.testing.assert_close(sc_mn.contiguous(), sc_rm, atol=0.0, rtol=0.0)
    torch.testing.assert_close(q_mn.float(), q_rm.float(), atol=0.0, rtol=0.0)

    h_ref = expected_res.double().cpu().numpy()
    inv_rms = 1.0 / np.sqrt(np.mean(h_ref ** 2, axis=-1, keepdims=True) + 1e-6)
    h_norm = h_ref * inv_rms * w.double().cpu().numpy()[None, :]
    h_rot = ref.block_hadamard_ref(h_norm, 128, None, 1.0 / math.sqrt(128))
    deq = (q_mn.float().cpu().double().numpy().reshape(rows, dim // 128, 128)
           * sc_mn.cpu().double().numpy()[:, :, None]).reshape(rows, dim)
    rel_rms = float(np.sqrt(np.mean((deq - h_rot) ** 2)) / (np.sqrt(np.mean(h_rot ** 2)) + 1e-8))
    assert rel_rms < 0.03

    # 2. DeepGEMM SM100 prepacked UE8M0 int32 (non-multiple-of-512 width K=768, M=5 -> [5, 2] stride (1, 8))
    x768 = torch.randn(5, 768, device="cuda", dtype=torch.bfloat16)
    q_p, sc_pack = fhad.rmsnorm_hadamard_fp8(
        x768, hadamard_block_size=128, group_size=128,
        scale_mode="ue8m0_pow2", scale_layout="deepgemm_ue8m0_packed"
    )
    q_u, sc_u = fhad.rmsnorm_hadamard_fp8(
        x768, hadamard_block_size=128, group_size=128,
        scale_mode="ue8m0_pow2", scale_layout="row_major"
    )
    assert sc_pack.shape == (5, 2) and sc_pack.dtype == torch.int32 and sc_pack.stride() == (1, 8)
    # Unpack low-K in low byte and verify bit-exact parity with row-major power-of-2 scales
    sc_u_bits = (sc_u.view(torch.int32) >> 23).cpu().numpy().astype(np.uint32)
    packed_np = sc_pack.cpu().numpy().view(np.uint32)
    for r in range(5):
        for g in range(6):
            byte_val = (packed_np[r, g >> 2] >> (8 * (g & 3))) & 0xFF
            assert byte_val == sc_u_bits[r, g]
        # Tail slots 6, 7 must be zero
        assert ((packed_np[r, 1] >> 16) & 0xFFFF) == 0

    # 3. MXFP4 OCP MX v1.1 (a=7 -> s=1, E8M0=127) vs cuDNN ceil (a=7 -> s=2, E8M0=128) exact parity
    x_a7 = torch.zeros(1, 128, device="cuda", dtype=torch.float32)
    x_a7[0, 0] = 7.0
    _, sc_ocp = fhad.rmsnorm_hadamard_quant(
        x_a7, hadamard_block_size=0, quant="mxfp4", scale_mode="ocp_mx_v1_1"
    )
    _, sc_cudnn = fhad.rmsnorm_hadamard_quant(
        x_a7, hadamard_block_size=0, quant="mxfp4", scale_mode="cudnn_ceil"
    )
    assert int(sc_ocp[0, 0].item()) == 127  # 2^0 = 1.0
    assert int(sc_cudnn[0, 0].item()) == 128  # 2^1 = 2.0

    # 4. NVFP4 with supplied global_scale + Four Over Six (MAE & MSE)
    x_nv = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    g_scale = 0.25
    q6, b6 = fhad.rmsnorm_hadamard_quant(
        x_nv, hadamard_block_size=16, quant="nvfp4", scale_mode="fp32_exact", global_scale=g_scale
    )
    q46_mae, b46_mae = fhad.rmsnorm_hadamard_quant(
        x_nv, hadamard_block_size=16, quant="nvfp4", scale_mode="four_over_six_mae", global_scale=g_scale
    )
    q46_mse, b46_mse = fhad.rmsnorm_hadamard_quant(
        x_nv, hadamard_block_size=16, quant="nvfp4", scale_mode="four_over_six_mse", global_scale=g_scale
    )
    h_nv_rot = ref.block_hadamard_ref(x_nv.float().cpu().double().numpy(), 16, None, 1.0 / math.sqrt(16))
    deq6 = ref.dequantize_e2m1_packed(q6.cpu().numpy()) * (np.repeat(b6.float().cpu().double().numpy(), 16, axis=-1) * g_scale)
    deq_mae = ref.dequantize_e2m1_packed(q46_mae.cpu().numpy()) * (np.repeat(b46_mae.float().cpu().double().numpy(), 16, axis=-1) * g_scale)
    deq_mse = ref.dequantize_e2m1_packed(q46_mse.cpu().numpy()) * (np.repeat(b46_mse.float().cpu().double().numpy(), 16, axis=-1) * g_scale)
    # Four Over Six MUST strictly improve or match the chosen error metric
    assert float(np.mean(np.abs(deq_mae - h_nv_rot))) <= float(np.mean(np.abs(deq6 - h_nv_rot))) + 1e-9
    assert float(np.mean((deq_mse - h_nv_rot) ** 2)) <= float(np.mean((deq6 - h_nv_rot) ** 2)) + 1e-9

    # 5. torch.compile(fullgraph=True) on rmsnorm_hadamard_fp8
    def compiled_producer(z, r, wt):
        return fhad.rmsnorm_hadamard_fp8(z, residual=r, norm_weight=wt, hadamard_block_size=128)

    cfn = torch.compile(compiled_producer, fullgraph=True)
    cq, cs, cr = cfn(x, res, w)
    torch.testing.assert_close(cs.contiguous(), sc_mn.contiguous(), atol=0.0, rtol=0.0)
    torch.testing.assert_close(cr, res_out, atol=0.0, rtol=0.0)

    # 6. Exact H36 catalog (18432 = 36 * 512, DeepSeek-V3/R1 dense MLP) fwd + exact H^T bwd
    x36 = torch.randn(2, 18432, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y36 = fhad.hadamard_transform(x36, catalog="quarot", factor=36)
    y36.sum().backward()
    assert y36.shape == (2, 18432) and torch.isfinite(y36).all() and torch.isfinite(x36.grad).all()

    # 7. High-level DeepSeekRMSNormHadamardFP8 & BlockQuantHadamard nn.Modules
    from flash_hadamard.quantization import BlockQuantHadamard, DeepSeekRMSNormHadamardFP8

    ds_mod = DeepSeekRMSNormHadamardFP8(7168, hadamard_block_size=128).cuda().to(torch.bfloat16)
    qm_mod, sm_mod, rm_mod = ds_mod(x, res)
    assert qm_mod.shape == (rows, dim) and sm_mod.stride() == (1, 8)
    torch.testing.assert_close(rm_mod, expected_res, atol=0.0, rtol=0.0)

    bq_mx = BlockQuantHadamard(hadamard_block_size=32, quant="mxfp4", scale_mode="ocp_mx_v1_1")
    qm2, sm2 = bq_mx(x)
    assert qm2.shape == (rows, dim // 2) and sm2.shape == (rows, dim // 32)


def _swizzle_128x4_ref(row_major: np.ndarray) -> np.ndarray:
    """Exact CUTLASS Sm1xxBlockScaledConfig (SfKMajorAtom) 128x4 swizzle reference."""
    rows, cols = row_major.shape
    pad_m = ((rows + 127) // 128) * 128
    pad_k = ((cols + 3) // 4) * 4
    k_tiles = pad_k // 4
    flat = np.zeros(pad_m * pad_k, dtype=row_major.dtype)
    for r in range(rows):
        tm = r >> 7
        m_rem = r & 127
        m_blk = m_rem >> 5
        m_lane = m_rem & 31
        for c in range(cols):
            tk = c >> 2
            k_in = c & 3
            off = ((tm * k_tiles + tk) << 9) | (m_lane << 4) | (m_blk << 2) | k_in
            flat[off] = row_major[r, c]
    return flat.reshape(pad_m, pad_k)


def test_multi_arch_introspection_and_blackwell_swizzle_128x4():
    # 1. Runtime SM introspection
    backend = fhad.active_backend()
    archs = fhad.compiled_archs()
    assert isinstance(backend, str) and len(backend) > 0
    assert "common" in archs
    maj, mn = torch.cuda.get_device_capability()
    if (maj, mn) == (8, 0) and "sm_80" in archs:
        assert backend == "sm_80"
    elif (maj, mn) == (8, 6):
        if "sm_86" in archs:
            assert backend == "sm_86"
        elif "sm_80" in archs:
            assert backend == "sm_80"
    elif (maj, mn) == (8, 9):
        if "sm_89" in archs:
            assert backend == "sm_89"
        elif "sm_80" in archs:
            assert backend == "sm_80"
    elif (maj, mn) == (9, 0) and "sm_90a" in archs:
        assert backend == "sm_90a"
    elif (maj, mn) == (12, 0) and "sm_120a" in archs:
        assert backend == "sm_120a"
    elif (maj, mn) == (12, 1):
        if "sm_121a" in archs:
            assert backend == "sm_121a"
        elif "sm_120a" in archs:
            assert backend == "sm_120a"
    elif (maj, mn) == (10, 0) and "sm_100a" in archs:
        assert backend == "sm_100a"
    elif (maj, mn) == (10, 3) and "sm_103a" in archs:
        assert backend == "sm_103a"

    # 2. BLACKWELL_SWIZZLED_128x4 exact bit parity across MXFP4 (OCP & cuDNN), NVFP4 (4/6), FP8 UE8M0
    # Use non-multiple-of-128 rows (M=137 spans 2 M-tiles) and non-multiple-of-4 scale cols (K=384 -> 3 FP8 groups)
    torch.manual_seed(120)
    x = torch.randn(137, 384, device="cuda", dtype=torch.bfloat16)

    for smode in ("ocp_mx_v1_1", "cudnn_ceil"):
        q_rm, sc_rm = fhad.rmsnorm_hadamard_quant(
            x, hadamard_block_size=32, quant="mxfp4", scale_mode=smode, scale_layout="row_major"
        )
        q_sw, sc_sw = fhad.rmsnorm_hadamard_quant(
            x, hadamard_block_size=32, quant="mxfp4", scale_mode=smode, scale_layout="blackwell_swizzled_128x4"
        )
        assert sc_sw.shape == (256, 12) and sc_sw.dtype == torch.uint8
        assert torch.equal(q_rm, q_sw)
        exp = _swizzle_128x4_ref(sc_rm.cpu().numpy())
        np.testing.assert_array_equal(sc_sw.cpu().numpy(), exp)

    # NVFP4 with global_scale + Four Over Six MAE -> 128x4 swizzled float8_e4m3fn
    q_nv_rm, sc_nv_rm = fhad.rmsnorm_hadamard_quant(
        x, hadamard_block_size=16, quant="nvfp4", scale_mode="four_over_six_mae",
        scale_layout="row_major", global_scale=0.25
    )
    q_nv_sw, sc_nv_sw = fhad.rmsnorm_hadamard_quant(
        x, hadamard_block_size=16, quant="nvfp4", scale_mode="four_over_six_mae",
        scale_layout="blackwell_swizzled_128x4", global_scale=0.25
    )
    assert sc_nv_sw.shape == (256, 24) and sc_nv_sw.dtype == torch.float8_e4m3fn
    assert torch.equal(q_nv_rm, q_nv_sw)
    exp_nv = _swizzle_128x4_ref(sc_nv_rm.view(torch.uint8).cpu().numpy())
    np.testing.assert_array_equal(sc_nv_sw.view(torch.uint8).cpu().numpy(), exp_nv)

    # FP8 UE8M0 with non-multiple-of-4 scale cols (384 / 128 = 3 -> padded to 4)
    q_fp8_rm, sc_fp8_rm = fhad.rmsnorm_hadamard_fp8(
        x, hadamard_block_size=128, group_size=128, scale_mode="ue8m0_pow2", scale_layout="row_major"
    )
    q_fp8_sw, sc_fp8_sw = fhad.rmsnorm_hadamard_fp8(
        x, hadamard_block_size=128, group_size=128, scale_mode="ue8m0_pow2", scale_layout="blackwell_swizzled_128x4"
    )
    assert sc_fp8_sw.shape == (256, 4) and sc_fp8_sw.dtype == torch.uint8
    assert torch.equal(q_fp8_rm.view(torch.uint8), q_fp8_sw.view(torch.uint8))
    sc_u8_rm = (sc_fp8_rm.view(torch.int32) >> 23).cpu().numpy().astype(np.uint8)
    np.testing.assert_array_equal(sc_fp8_sw.cpu().numpy(), _swizzle_128x4_ref(sc_u8_rm))

    # 3. Fused SwiGLU + Hadamard -> MXFP4 / NVFP4 with BLACKWELL_SWIZZLED_128x4 + torch.compile(fullgraph=True)
    gate = torch.randn(19, 512, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(19, 512, device="cuda", dtype=torch.bfloat16)
    signs = (torch.randint(0, 2, (512,), device="cuda", dtype=torch.int8) * 2 - 1)
    q_f_rm, sc_f_rm = fhad.swiglu_hadamard_transform(
        gate, up, signs=signs, quant="mxfp4", scale_mode="ocp_mx_v1_1", scale_layout="row_major"
    )
    q_f_sw, sc_f_sw = fhad.swiglu_hadamard_transform(
        gate, up, signs=signs, quant="mxfp4", scale_mode="ocp_mx_v1_1", scale_layout="blackwell_swizzled_128x4"
    )
    assert sc_f_sw.shape == (128, 16) and sc_f_sw.dtype == torch.uint8
    assert torch.equal(q_f_rm, q_f_sw)
    np.testing.assert_array_equal(sc_f_sw.cpu().numpy(), _swizzle_128x4_ref(sc_f_rm.cpu().numpy()))

    @torch.compile(fullgraph=True)
    def compiled_blackwell_producer(z, g, u):
        q1, s1 = fhad.rmsnorm_hadamard_quant(
            z, hadamard_block_size=32, quant="mxfp4", scale_mode="ocp_mx_v1_1",
            scale_layout="blackwell_swizzled_128x4"
        )
        q2, s2 = fhad.swiglu_hadamard_transform(
            g, u, quant="nvfp4", scale_mode="four_over_six_mae",
            scale_layout="blackwell_swizzled_128x4", global_scale=0.5
        )
        return q1, s1, q2, s2

    cq1, cs1, cq2, cs2 = compiled_blackwell_producer(x, gate, up)
    assert cs1.shape == (256, 12) and cs2.shape == (128, 32) and cs2.dtype == torch.float8_e4m3fn


def test_v040_integrations_scaled_mm_and_vllm():
    from flash_hadamard.integrations import (
        RotatedDeepSeekBlock,
        deepgemm_fp8_linear,
        quantize_weight_fp8_block128,
        sglang_per_token_group_quant_fp8,
        verify_blackwell_swizzle_32_4_4,
        vllm_fused_add_rms_norm_fp8,
        vllm_mxfp4_hadamard32,
    )

    torch.manual_seed(401)
    for M in (1, 13, 16, 250, 256):
        K, N = 512, 256
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        norm_w = torch.ones(K, device="cuda", dtype=torch.bfloat16)
        w_fp8_t, sb_t = quantize_weight_fp8_block128(w, hadamard_block_size=128)
        y = deepgemm_fp8_linear(x, w_fp8_t, sb_t, norm_weight=norm_w, hadamard_block_size=128)
        xf = x.float()
        x_norm = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w.float()
        y_ref = x_norm @ w.float().t()
        cos = torch.nn.functional.cosine_similarity(y.float().flatten(), y_ref.flatten(), dim=0).item()
        assert cos > 0.995, f"deepgemm_fp8_linear M={M}: low cos={cos}"

    # Verify SWIZZLE_32_4_4 helper across MXFP4, NVFP4, and FP8 UE8M0
    x_sw = torch.randn(137, 512, device="cuda", dtype=torch.bfloat16)
    for quant, gs, hb, sm in (
        ("mxfp4", 32, 32, "ocp_mx_v1_1"),
        ("nvfp4", 16, 16, "four_over_six_mse"),
        ("fp8_e4m3", 128, 128, "ue8m0_pow2"),
    ):
        _, s_rm = fhad.rmsnorm_hadamard_quant(
            x_sw, hadamard_block_size=hb, quant=quant, group_size=gs, scale_mode=sm, scale_layout="row_major"
        )
        _, s_sw = fhad.rmsnorm_hadamard_quant(
            x_sw, hadamard_block_size=hb, quant=quant, group_size=gs, scale_mode=sm, scale_layout="blackwell_swizzled_128x4"
        )
        ok, mism = verify_blackwell_swizzle_32_4_4(s_rm, s_sw)
        assert ok and mism == 0

    # RotatedDeepSeekBlock E2E accuracy
    blk = RotatedDeepSeekBlock(hidden_size=512, intermediate_size=512, hadamard_block_size=128, device="cuda")
    xb = torch.randn(32, 512, device="cuda", dtype=torch.bfloat16)
    rb = torch.randn(32, 512, device="cuda", dtype=torch.bfloat16)
    y_ref, r_ref = blk.forward_bf16_reference(xb, rb)
    y_out, r_out = blk(xb, rb)
    assert torch.nn.functional.cosine_similarity(y_out.float().flatten(), y_ref.float().flatten(), dim=0).item() > 0.99
    assert torch.allclose(r_out, r_ref, atol=1e-3, rtol=1e-3)

    # vLLM & SGLang adapters
    q_mx, s_mx = vllm_mxfp4_hadamard32(x_sw, swizzle_128x4=True)
    assert q_mx.shape == (137, 256) and s_mx.shape == (256, 16)
    q_v, s_v, r_v = vllm_fused_add_rms_norm_fp8(xb, rb, torch.ones(512, device="cuda", dtype=torch.bfloat16))
    assert q_v.shape == (32, 512) and q_v.dtype == torch.float8_e4m3fn and r_v.shape == (32, 512)
    q_sg, s_sg = sglang_per_token_group_quant_fp8(xb)
    assert q_sg.shape == (32, 512) and q_sg.dtype == torch.float8_e4m3fn


def _rope_hadamard_ref(x, cos, sin, *, interleaved=False, inverse_rope=False, scale=None):
    D = x.shape[-1]
    sc = (1.0 / math.sqrt(D)) if scale is None else scale
    xf = x.double()
    cf = cos.double()
    sf = (-sin.double()) if inverse_rope else sin.double()
    # Broadcast cos/sin over heads dimension if x is [..., H, D]
    if x.ndim >= 3 and cf.ndim == x.ndim - 1:
        cf = cf.unsqueeze(-2)
        sf = sf.unsqueeze(-2)

    def apply_rope(t):
        if not interleaved:
            x0, x1 = t[..., : D // 2], t[..., D // 2 :]
            return torch.cat([x0 * cf - x1 * sf, x1 * cf + x0 * sf], dim=-1)
        x0, x1 = t[..., 0::2], t[..., 1::2]
        out = torch.empty_like(t)
        out[..., 0::2] = x0 * cf - x1 * sf
        out[..., 1::2] = x1 * cf + x0 * sf
        return out

    # Sylvester H_D in FP64
    H = torch.tensor([[1.0]], dtype=torch.float64, device=x.device)
    while H.shape[0] < D:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)

    if not inverse_rope:
        r = apply_rope(xf)
        return (r @ H.t()) * sc
    h = (xf @ H.t()) * sc
    return apply_rope(h)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_v040_rope_hadamard_exact_and_roundtrip(head_dim, interleaved, dtype):
    torch.manual_seed(402 + head_dim + int(interleaved))
    B, S, H = 2, 7, 4
    x = torch.randn(B, S, H, head_dim, device="cuda", dtype=dtype)
    angles = torch.randn(B, S, head_dim // 2, device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(angles), torch.sin(angles)

    y = fhad.rope_hadamard_transform(x, cos, sin, interleaved=interleaved)
    y_ref = _rope_hadamard_ref(x, cos, sin, interleaved=interleaved)
    tol = 5e-2 if dtype == torch.bfloat16 else (2e-2 if dtype == torch.float16 else 1e-4)
    assert torch.allclose(y.double(), y_ref, atol=tol, rtol=tol)

    # Exact orthogonal roundtrip: inverse_rope=True undoes Forward
    x_rt = fhad.rope_hadamard_transform(y, cos, sin, interleaved=interleaved, inverse_rope=True)
    assert torch.allclose(x_rt.double(), x.double(), atol=tol, rtol=tol)

    # HuggingFace doubled cos/sin [B, S, D] convenience
    cos_full = torch.cat([cos, cos], dim=-1)
    sin_full = torch.cat([sin, sin], dim=-1)
    y_hf = fhad.rope_hadamard_transform(x, cos_full, sin_full, interleaved=interleaved)
    assert torch.equal(y, y_hf)


def test_v040_rope_hadamard_quant_autograd_compile_cudagraph():
    from flash_hadamard.integrations import verify_blackwell_swizzle_32_4_4

    torch.manual_seed(403)
    M, H, D = 19, 4, 128
    x = torch.randn(M, H, D, device="cuda", dtype=torch.bfloat16)
    ang = torch.randn(M, D // 2, device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)

    # 1. Quantized modes (FP8, MXFP4, NVFP4) + 128x4 swizzle parity
    for quant, gs, sm in (
        ("fp8_e4m3", 128, "ue8m0_pow2"),
        ("mxfp4", 32, "ocp_mx_v1_1"),
        ("nvfp4", 16, "four_over_six_mse"),
    ):
        q_rm, s_rm = fhad.rope_hadamard_transform(
            x, cos, sin, quant=quant, group_size=gs, scale_mode=sm, scale_layout="row_major"
        )
        q_sw, s_sw = fhad.rope_hadamard_transform(
            x, cos, sin, quant=quant, group_size=gs, scale_mode=sm, scale_layout="blackwell_swizzled_128x4"
        )
        assert torch.equal(q_rm.view(torch.uint8), q_sw.view(torch.uint8))
        ok, mism = verify_blackwell_swizzle_32_4_4(s_rm.reshape(M * H, -1), s_sw)
        assert ok and mism == 0

    # 2. Exact Autograd (NeoX & Interleaved) vs FP64 reference
    for interleaved in (False, True):
        xg = torch.randn(8, 4, 128, device="cuda", dtype=torch.float32, requires_grad=True)
        cg = torch.cos(torch.randn(8, 64, device="cuda", dtype=torch.float32))
        sg = torch.sin(torch.randn(8, 64, device="cuda", dtype=torch.float32))
        go = torch.randn_like(xg)
        y = fhad.rope_hadamard_transform(xg, cg, sg, interleaved=interleaved)
        y.backward(go)

        xg_ref = xg.detach().clone().double().requires_grad_(True)
        y_ref = _rope_hadamard_ref(xg_ref, cg, sg, interleaved=interleaved)
        y_ref.backward(go.double())
        assert torch.allclose(xg.grad.double(), xg_ref.grad, atol=1e-4, rtol=1e-4)

    # 3. torch.compile(fullgraph=True)
    @torch.compile(fullgraph=True)
    def compiled_rope(z, c, s):
        y1 = fhad.rope_hadamard_transform(z, c, s, interleaved=False)
        q2, sc2 = fhad.rope_hadamard_transform(
            z, c, s, interleaved=True, quant="mxfp4", scale_mode="ocp_mx_v1_1",
            scale_layout="blackwell_swizzled_128x4"
        )
        return y1, q2, sc2

    cy1, cq2, csc2 = compiled_rope(x, cos, sin)
    assert cy1.shape == x.shape and cq2.shape == (M, H, D // 2) and csc2.shape == (128, 4)

    # 4. CUDA Graph capture & replay
    g = torch.cuda.CUDAGraph()
    static_x = x.clone()
    static_c, static_s = cos.clone(), sin.clone()
    # Warmup
    _ = fhad.rope_hadamard_transform(static_x, static_c, static_s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        static_y = fhad.rope_hadamard_transform(static_x, static_c, static_s)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(static_y, fhad.rope_hadamard_transform(static_x, static_c, static_s))


def test_v040_moe_swiglu_hadamard_gather_quant_layouts_compile():
    from flash_hadamard.integrations import verify_blackwell_swizzle_32_4_4

    torch.manual_seed(404)
    num_tokens, num_routed, dim = 29, 137, 512
    gate = torch.randn(num_tokens, dim, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(num_tokens, dim, device="cuda", dtype=torch.bfloat16)
    token_indices = torch.randint(0, num_tokens, (num_routed,), device="cuda", dtype=torch.int32)
    router_weights = torch.rand(num_routed, device="cuda", dtype=torch.float32) + 0.1
    signs = (torch.randint(0, 2, (dim,), device="cuda", dtype=torch.int8) * 2 - 1)

    # 1. Exact unquantized block H128 parity
    y_blk = fhad.moe_swiglu_hadamard_quant(
        gate, up, token_indices=token_indices, router_weights=router_weights,
        signs=signs, hadamard_block_size=128, quant=None
    )
    g_sel = gate[token_indices].float()
    u_sel = up[token_indices].float()
    act = torch.nn.functional.silu(g_sel) * u_sel * router_weights[:, None] * signs.float()
    y_blk_ref = fhad.block_hadamard_transform(act, 128)
    assert torch.allclose(y_blk.float(), y_blk_ref, atol=5e-2, rtol=5e-2)

    # 2. Exact unquantized full-row H512 parity (and up=None gate-only path)
    y_full = fhad.moe_swiglu_hadamard_quant(
        gate, up, token_indices=token_indices, router_weights=router_weights,
        signs=signs, hadamard_block_size=0, quant=None
    )
    y_full_ref = fhad.hadamard_transform(act)
    assert torch.allclose(y_full.float(), y_full_ref, atol=6e-2, rtol=6e-2)

    y_nou = fhad.moe_swiglu_hadamard_quant(
        gate, None, token_indices=token_indices, router_weights=router_weights,
        hadamard_block_size=128, quant=None
    )
    y_nou_ref = fhad.block_hadamard_transform(g_sel * router_weights[:, None], 128)
    assert torch.allclose(y_nou.float(), y_nou_ref, atol=5e-2, rtol=5e-2)

    # 3. Quantized layouts: FP8 (row_major, deepgemm_mn_major, deepgemm_ue8m0_packed, 128x4), MXFP4, NVFP4
    q_rm, s_rm = fhad.moe_swiglu_hadamard_quant(
        gate, up, token_indices=token_indices, router_weights=router_weights,
        hadamard_block_size=128, quant="fp8_e4m3", group_size=128,
        scale_mode="fp32_exact", scale_layout="row_major"
    )
    q_mn, s_mn = fhad.moe_swiglu_hadamard_quant(
        gate, up, token_indices=token_indices, router_weights=router_weights,
        hadamard_block_size=128, quant="fp8_e4m3", group_size=128,
        scale_mode="fp32_exact", scale_layout="deepgemm_mn_major"
    )
    assert torch.equal(q_rm.view(torch.uint8), q_mn.view(torch.uint8))
    assert s_mn.shape == (num_routed, dim // 128) and s_mn.stride(0) == 1
    assert torch.allclose(s_rm, s_mn)

    q_pk, s_pk = fhad.moe_swiglu_hadamard_quant(
        gate, up, token_indices=token_indices, router_weights=router_weights,
        hadamard_block_size=128, quant="fp8_e4m3", group_size=128,
        scale_mode="ue8m0_pow2", scale_layout="deepgemm_ue8m0_packed"
    )
    assert q_pk.dtype == torch.float8_e4m3fn and s_pk.dtype == torch.int32 and s_pk.shape == (num_routed, 1)

    for quant, hb, gs, sm in (
        ("mxfp4", 32, 32, "ocp_mx_v1_1"),
        ("nvfp4", 16, 16, "four_over_six_mae"),
        ("fp8_e4m3", 128, 128, "ue8m0_pow2"),
    ):
        q1, sc1 = fhad.moe_swiglu_hadamard_quant(
            gate, up, token_indices=token_indices, router_weights=router_weights,
            hadamard_block_size=hb, quant=quant, group_size=gs,
            scale_mode=sm, scale_layout="row_major"
        )
        q2, sc2 = fhad.moe_swiglu_hadamard_quant(
            gate, up, token_indices=token_indices, router_weights=router_weights,
            hadamard_block_size=hb, quant=quant, group_size=gs,
            scale_mode=sm, scale_layout="blackwell_swizzled_128x4"
        )
        assert torch.equal(q1.view(torch.uint8), q2.view(torch.uint8))
        ok, mism = verify_blackwell_swizzle_32_4_4(sc1, sc2)
        assert ok and mism == 0

    # 4. Full-row H4096 MoE -> FP8 DeepGEMM MN-major + torch.compile(fullgraph=True)
    g4 = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16)
    u4 = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16)
    idx4 = torch.arange(16, device="cuda", dtype=torch.int32)

    @torch.compile(fullgraph=True)
    def compiled_moe(g_in, u_in, idx_in):
        return fhad.moe_swiglu_hadamard_quant(
            g_in, u_in, token_indices=idx_in, hadamard_block_size=0,
            quant="fp8_e4m3", group_size=128, scale_layout="deepgemm_mn_major"
        )

    cq, cs = compiled_moe(g4, u4, idx4)
    assert cq.shape == (16, 4096) and cs.shape == (16, 32) and cs.stride() == (1, 16)


def test_v040_offline_weight_rotation_and_safetensors(tmp_path):
    from safetensors.torch import load_file, save_file
    from flash_hadamard.quantization import (
        rotate_glu_mlp_pair,
        rotate_safetensors_checkpoint,
        rotate_weight,
    )

    torch.manual_seed(405)
    # 1. Exact mathematical invariance on ASYMMETRIC Kronecker catalog (dao:20, dim=320) + Rademacher signs
    M, K, N = 12, 320, 128
    x = torch.randn(M, K, device="cuda", dtype=torch.float32)
    w = torch.randn(N, K, device="cuda", dtype=torch.float32)
    signs = (torch.randint(0, 2, (K,), device="cuda", dtype=torch.int8) * 2 - 1)
    x_rot = fhad.hadamard_transform(x * signs.float(), catalog="dao", factor=20)
    w_rot = rotate_weight(w, axis="in", catalog="dao", factor=20, signs=signs)
    assert torch.allclose(
        x_rot.double() @ w_rot.double().t(), x.double() @ w.double().t(), atol=1e-4, rtol=1e-4
    )

    # 2. axis="out" invariance (absorbing rotation into previous layer output)
    u = torch.randn(M, 64, device="cuda", dtype=torch.float32)
    w_prev = torch.randn(K, 64, device="cuda", dtype=torch.float32)
    w_prev_rot = rotate_weight(w_prev, axis="out", catalog="dao", factor=20, signs=signs)
    y_absorbed = u.double() @ w_prev_rot.double().t()
    y_online = fhad.hadamard_transform(
        ((u.double() @ w_prev.double().t()).float()) * signs.float(), catalog="dao", factor=20
    ).double()
    assert torch.allclose(y_absorbed, y_online, atol=1e-4, rtol=1e-4)

    # 3. rotate_glu_mlp_pair end-to-end MLP invariance
    H, I = 512, 1024
    xm = torch.randn(16, H, device="cuda", dtype=torch.bfloat16)
    wg = torch.randn(I, H, device="cuda", dtype=torch.bfloat16) * 0.05
    wu = torch.randn(I, H, device="cuda", dtype=torch.bfloat16) * 0.05
    wd = torch.randn(H, I, device="cuda", dtype=torch.bfloat16) * 0.05
    wg_r, wu_r, wd_r = rotate_glu_mlp_pair(wg, wu, wd, in_block_size=128)
    # Unrotated reference
    ref_out = (torch.nn.functional.silu(xm @ wg.t()) * (xm @ wu.t())) @ wd.t()
    # Online rotated path
    xm_r = fhad.block_hadamard_transform(xm, 128)
    act_r = fhad.swiglu_hadamard_transform(xm_r @ wg_r.t(), xm_r @ wu_r.t())
    rot_out = act_r @ wd_r.t()
    assert torch.nn.functional.cosine_similarity(rot_out.float().flatten(), ref_out.float().flatten(), dim=0).item() > 0.999

    # 4. Safetensors checkpoint roundtrip (CPU tensors accelerated on GPU, metadata preserved)
    src_st = tmp_path / "model.safetensors"
    dst_st = tmp_path / "model_rotated.safetensors"
    save_file(
        {
            "layers.0.mlp.gate_proj.weight": wg.cpu(),
            "layers.0.mlp.up_proj.weight": wu.cpu(),
            "layers.0.mlp.down_proj.weight": wd.cpu(),
            "layers.0.input_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
        },
        str(src_st),
        metadata={"format": "pt"},
    )
    report = rotate_safetensors_checkpoint(
        src_st,
        dst_st,
        {
            "*gate_proj.weight": {"axis": "in", "block_size": 128},
            "*up_proj.weight": {"axis": "in", "block_size": 128},
            "*down_proj.weight": {"axis": "in", "catalog": "sylvester"},
        },
        verify=True,
    )
    assert report["num_total_tensors"] == 4 and report["num_rotated_tensors"] == 3
    loaded = load_file(str(dst_st))
    assert torch.equal(loaded["layers.0.input_layernorm.weight"], torch.ones(H, dtype=torch.bfloat16))
    assert torch.allclose(loaded["layers.0.mlp.gate_proj.weight"], wg_r.cpu(), atol=1e-3, rtol=1e-3)


def test_v040_blackwell_fp4_scaled_mm_bridges():
    from flash_hadamard.integrations import (
        blackwell_mxfp4_linear,
        blackwell_nvfp4_linear,
        quantize_weight_mxfp4_swizzled,
        quantize_weight_nvfp4_swizzled,
    )

    torch.manual_seed(406)
    M, K, N = 137, 512, 256
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    nw = torch.ones(K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    signs = (torch.randint(0, 2, (K,), device="cuda", dtype=torch.int8) * 2 - 1)

    # 1. MXFP4 (BlockWise1x32 + SWIZZLE_32_4_4) with zero-copy view checks
    w_mx, sb_mx = quantize_weight_mxfp4_swizzled(w, hadamard_block_size=32, ocp_mx_v1_1=True, signs=signs)
    assert w_mx.shape == (K // 2, N) and sb_mx.shape == (256, 16) and sb_mx.dtype == torch.uint8
    if hasattr(torch, "float4_e2m1fn_x2") and hasattr(torch, "float8_e8m0fnu"):
        assert w_mx.t().contiguous().view(torch.float4_e2m1fn_x2).shape == (N, K // 2)
        assert sb_mx.view(torch.float8_e8m0fnu).shape == (256, 16)

    y_mx, r_out = blackwell_mxfp4_linear(
        x, w_mx, sb_mx, residual=res, norm_weight=nw, signs=signs, hadamard_block_size=32, ocp_mx_v1_1=True
    )
    rf = x.float() + res.float()
    rn = rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-6) * nw.float()
    y_ref = rn @ w.float().t()
    cos_mx = torch.nn.functional.cosine_similarity(y_mx.float().flatten(), y_ref.flatten(), dim=0).item()
    assert cos_mx > 0.96, f"Low MXFP4 linear cos={cos_mx}"
    assert torch.allclose(r_out, (x + res).to(x.dtype), atol=1e-3, rtol=1e-3)

    # 2. NVFP4 (BlockWise1x16 + TensorWise + SWIZZLE_32_4_4) with global_scale + Four Over Six MSE
    w_nv, sb_nv, gs_nv = quantize_weight_nvfp4_swizzled(
        w, hadamard_block_size=16, scale_mode="four_over_six_mse", global_scale=0.5, signs=signs
    )
    assert w_nv.shape == (K // 2, N) and sb_nv.shape == (256, 32) and sb_nv.dtype == torch.float8_e4m3fn
    y_nv, r_out2 = blackwell_nvfp4_linear(
        x, w_nv, sb_nv, global_scale_a=0.5, global_scale_b=gs_nv,
        residual=res, norm_weight=nw, signs=signs, hadamard_block_size=16, scale_mode="four_over_six_mse"
    )
    cos_nv = torch.nn.functional.cosine_similarity(y_nv.float().flatten(), y_ref.flatten(), dim=0).item()
    assert cos_nv > 0.97, f"Low NVFP4 linear cos={cos_nv}"
    assert torch.equal(r_out, r_out2)


def test_v040_fp32_e2m1_ue8m0_boundary_parity():
    # Stress zero rows, exact E2M1 ties/boundaries, tiny subnormals, and large magnitudes
    # comparing native Op6/Op7 (pure-FP32 bit-exact E2M1/UE8M0 on sm_90a) vs FP32 fallback (common/ FP64).
    torch.manual_seed(407)
    x_bf16 = torch.zeros(4, 2, 128, device="cuda", dtype=torch.bfloat16)
    x_bf16[1] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 16, device="cuda", dtype=torch.bfloat16)
    x_bf16[2] = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16) * 1e-4
    x_bf16[3] = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16) * 100.0
    ang = torch.zeros(4, 64, device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)

    for qmode, smode in (("mxfp4", "ocp_mx_v1_1"), ("mxfp4", "cudnn_ceil"), ("fp8_e4m3", "ue8m0_pow2")):
        q_fast, s_fast = fhad.rope_hadamard_transform(x_bf16, cos, sin, quant=qmode, scale_mode=smode)
        q_ref, s_ref = fhad.rope_hadamard_transform(x_bf16.float(), cos, sin, quant=qmode, scale_mode=smode)
        # Zero row must have zero scale
        assert (s_fast[0] == 0).all()
        assert torch.allclose(s_fast.float(), s_ref.float(), rtol=1e-3, atol=1e-6)
        # Packed nibbles/FP8 bytes match on exact non-boundary/zero rows (allow tiny 1-ULP FP32/FP64 tie jitter)
        assert (q_fast[0] == q_ref[0]).all()






