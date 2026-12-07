#!/usr/bin/env python3
"""
Example 01: Quickstart — Sylvester, Kronecker (Llama-3 14336), exact H^T autograd,
and torch.compile(fullgraph=True).
"""

import torch
import flash_hadamard as fh


def main() -> None:
    torch.manual_seed(0)

    # 1. Power-of-2 Sylvester Hadamard (orthonormal by default: scale = 1/sqrt(dim))
    x = torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16)
    y = fh.hadamard_transform(x)
    x_rec = fh.hadamard_transform(y)  # H is involutory when orthonormal
    print(f"Sylvester 4096 roundtrip max_err: {(x_rec - x).abs().max().item():.5f}")

    # 2. Real LLM non-power-of-2 shapes with explicit catalog selection
    #    Notice Dao H28 (had.28.will), QuaRot H28 (had.28.pal2), and compressed_tensors H224x64
    #    are distinct orthogonal matrices — never silently substituted
    mlp = torch.randn(16, 14336, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_dao = fh.hadamard_transform(mlp, catalog="dao", factor=28)
    y_quarot = fh.hadamard_transform(mlp, catalog="quarot", factor=28)
    y_ct224 = fh.hadamard_transform(mlp, catalog="compressed_tensors", factor=224)
    print("Catalog 14336 outputs:", y_dao.shape, y_quarot.shape, y_ct224.shape)

    # 3. Backward pass with H_q^T for non-symmetric matrices
    loss = (y_dao * torch.randn_like(y_dao)).sum()
    loss.backward()
    print(f"Exact H_28^T grad finite={mlp.grad.isfinite().all().item()}, norm={mlp.grad.float().norm().item():.3f}")

    # 4. torch.compile(fullgraph=True)
    @torch.compile(fullgraph=True)
    def compiled_block(t: torch.Tensor) -> torch.Tensor:
        return fh.hadamard_transform(t) + 0.5 * fh.block_hadamard_transform(t, 32, matrix="compressed_tensors")

    out = compiled_block(x)
    print(f"torch.compile(fullgraph=True) output: {tuple(out.shape)}, dtype={out.dtype}")


if __name__ == "__main__":
    main()
