"""Contract and smoke tests: catalog invariants, the build and torch.compile."""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

import flash_hadamard as fhad
from tests.unittest import oracle_ref as ref


def test_catalog_orthogonality_and_invariants():
    cats = fhad.list_catalogs()
    assert set(cats.keys()) >= {"sylvester", "dao", "quarot", "quip", "compressed_tensors"}
    assert cats["dao"] == [12, 20, 28, 40]
    assert len(cats["compressed_tensors"]) == 66

    # dao:12 is symmetric; dao:20, 28 and 40 are not
    assert fhad.is_symmetric("dao", 12) is True
    assert fhad.is_symmetric("dao", 20) is False
    assert fhad.is_symmetric("dao", 28) is False
    assert fhad.is_symmetric("dao", 40) is False
    assert fhad.is_symmetric("compressed_tensors", 224) is True

    # Verify Dao H28 != QuaRot H28 == QuIP# H28 (V2)
    h28_dao = fhad.get_hadamard_matrix("dao", 28)
    h28_quarot = fhad.get_hadamard_matrix("quarot", 28)
    h28_quip = fhad.get_hadamard_matrix("quip", 28)
    assert not torch.equal(h28_dao, h28_quarot)
    assert torch.equal(h28_quarot, h28_quip)

    # Verify compressed-tensors N=14336 resolves to 224x64, QuaRot resolves to 28x512
    assert fhad.catalog.resolve_factor(14336, "compressed_tensors") == (224, 64)
    assert fhad.catalog.resolve_factor(14336, "quarot") == (28, 512)
    assert fhad.catalog.resolve_factor(14336, "dao") == (28, 512)

    # Verify allow_pad=False rejects non-power-of-two Sylvester
    with pytest.raises(ValueError, match="not a power of 2"):
        fhad.catalog.resolve_factor(137, "sylvester", allow_pad=False)


def test_smoke_pow2_fp32_dim8_and_autograd():
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((16, 8)).astype(np.float32)
    x = torch.from_numpy(x_np).cuda().requires_grad_(True)
    scale = 1.0 / math.sqrt(8)
    y = fhad.hadamard_transform(x, scale=scale)
    expected = ref.hadamard_pow2_ref(x_np, scale=scale)
    np.testing.assert_allclose(y.detach().cpu().numpy(), expected, atol=1e-5, rtol=1e-5)

    # Autograd backward
    loss = (y * torch.arange(1, 9, device="cuda", dtype=torch.float32)).sum()
    loss.backward()
    grad_expected = ref.hadamard_pow2_ref(
        np.tile(np.arange(1, 9, dtype=np.float64), (16, 1)), scale=scale
    )
    np.testing.assert_allclose(x.grad.cpu().numpy(), grad_expected, atol=1e-5, rtol=1e-5)


def test_smoke_torch_compile_fullgraph():
    x = torch.randn(8, 8, device="cuda", dtype=torch.float32)
    fn = torch.compile(lambda t: fhad.hadamard_transform(t, scale=1.0 / math.sqrt(8)), fullgraph=True)
    y_eager = fhad.hadamard_transform(x, scale=1.0 / math.sqrt(8))
    y_comp = fn(x)
    torch.testing.assert_close(y_comp, y_eager, atol=1e-5, rtol=1e-5)
