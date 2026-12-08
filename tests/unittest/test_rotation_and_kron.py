"""Regression tests for offline weight rotation catalog parity and Kronecker 12N oracle checks."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import flash_hadamard as fh
from flash_hadamard.quantization import rotate_weight
from tests.unittest import oracle_ref as ref


@pytest.mark.parametrize(
    "catalog,block_size",
    [
        ("compressed_tensors", 32),
        ("sylvester", 32),
        ("dao", 12),
        ("dao", 20),
        ("quarot", 28),
    ],
)
@pytest.mark.parametrize("transpose", [False, True])
def test_rotate_weight_block_matches_online_catalog(catalog: str, block_size: int, transpose: bool):
    """Offline block rotation must use the requested catalog matrix and transpose flag."""
    torch.manual_seed(17)
    dim = block_size * 4
    x = torch.randn(8, dim, device="cuda", dtype=torch.float32)
    w = torch.randn(24, dim, device="cuda", dtype=torch.float32)

    w_rot = rotate_weight(w, axis="in", block_size=block_size, catalog=catalog, transpose=transpose)
    x_rot = fh.block_hadamard_transform(x, block_size, matrix=catalog, transpose=transpose)

    y_ref = (x.double() @ w.double().t()).float()
    y_rot = (x_rot.double() @ w_rot.double().t()).float()
    torch.testing.assert_close(y_rot, y_ref, atol=1e-4, rtol=1e-4)

    # Specifically verify compressed_tensors:32 does not silently fall back to Sylvester
    if catalog == "compressed_tensors" and block_size == 32:
        eye = torch.eye(32, device="cuda", dtype=torch.float32)
        w_ct = rotate_weight(eye, axis="in", block_size=32, catalog="compressed_tensors", transpose=transpose)
        w_syl = rotate_weight(eye, axis="in", block_size=32, catalog="sylvester", transpose=transpose)
        assert float((w_ct - w_syl).abs().max().item()) > 0.1


def test_rotate_weight_block_axis_out_asymmetric_catalog():
    """axis='out' with a non-symmetric block catalog satisfies U @ W_rot^T == (U @ W^T) @ H^T."""
    torch.manual_seed(23)
    in_dim, out_dim = 48, 80  # 80 = 4 * 20
    u = torch.randn(6, in_dim, device="cuda", dtype=torch.float32)
    w = torch.randn(out_dim, in_dim, device="cuda", dtype=torch.float32)

    w_rot = rotate_weight(w, axis="out", block_size=20, catalog="dao", transpose=False)
    lhs = (u.double() @ w_rot.double().t()).float()
    rhs = fh.block_hadamard_transform((u.double() @ w.double().t()).float(), 20, matrix="dao", transpose=False)
    torch.testing.assert_close(lhs, rhs, atol=1e-4, rtol=1e-4)


def test_rotate_weight_block_rejects_unsupported_catalog_size():
    """Unsupported (catalog, block_size) pairs must raise ValueError instead of falling back to Sylvester."""
    w = torch.randn(16, 64, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="not in catalog"):
        rotate_weight(w, axis="in", block_size=64, catalog="dao")


@pytest.mark.parametrize(
    "dt_name,dt",
    [
        ("fp16", torch.float16),
        ("bf16", torch.bfloat16),
        ("fp32", torch.float32),
    ],
)
def test_kron_12n_12288_matches_fp64_oracle(dt_name: str, dt: torch.dtype):
    """Verify Dao 12N (dim=12288) in FP16/BF16/FP32 against the independent FP64 Kronecker oracle."""
    rng = np.random.default_rng(12288)
    rows, dim, q = 16, 12288, 12
    x_np = ref.round_to(rng.standard_normal((rows, dim)), dt_name)
    x = torch.from_numpy(x_np.astype(np.float32)).to(device="cuda", dtype=dt)
    scale = 1.0 / math.sqrt(dim)

    y = fh.hadamard_transform(x, scale=scale, catalog="dao", factor=q)
    hq = fh.catalog.get_hadamard_matrix_np("dao", q).astype(np.float64)
    y_exp = ref.hadamard_kron_ref(x_np, hq, scale, transpose=False)

    max_err = float(np.max(np.abs(y.float().cpu().double().numpy() - y_exp)))
    assert max_err <= ref.tolerance(y_exp, dt_name), f"kron_12N_{dt_name}_12288 max_err={max_err}"
