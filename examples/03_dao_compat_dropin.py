#!/usr/bin/env python3
"""
Example 03: flash_hadamard.compat in place of Dao-AILab fast_hadamard_transform, with H_q^T in the backward pass.
"""

import math
import torch
import flash_hadamard.compat as fht


def main() -> None:
    x = torch.randn(8, 14336, device="cuda", dtype=torch.float32, requires_grad=True)
    y = fht.hadamard_transform_28N(x, scale=1.0 / math.sqrt(14336))
    dy = torch.randn_like(y)
    y.backward(dy)

    # Verify exact adjoint property <H x, dy> == <x, H^T dy>
    lhs = (y.detach() * dy).sum().item()
    rhs = (x.detach() * x.grad).sum().item()
    rel_err = abs(lhs - rhs) / max(abs(lhs), 1e-6)
    print(f"Adjoint check <H28 x, dy> vs <x, grad>: lhs={lhs:.4f}, rhs={rhs:.4f}, rel_err={rel_err:.2e}")
    assert rel_err < 1e-4


if __name__ == "__main__":
    main()
