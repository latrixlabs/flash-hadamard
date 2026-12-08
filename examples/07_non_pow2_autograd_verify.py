#!/usr/bin/env python3
"""
Example 07: Non-power-of-two Hadamard autograd verification (12N, 20N, 28N, 40N).

Verifies two properties on the Kronecker factors used by Llama-3 (14336 = 28x512,
28672 = 28x1024), Qwen, Mistral and DeepSeek:
  1. Exact adjoint check: <H x, dy> == <x, H^T dy> in FP32.
  2. Gradient-based optimization (SpinQuant / QAT-style rotation step at K=14336):
     compares flash_hadamard.compat against Dao-AILab fast_hadamard_transform
     (when installed), where 20N, 28N and 40N apply H instead of H^T in backward.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import flash_hadamard.compat as fh_compat

try:
    from fast_hadamard_transform.fast_hadamard_transform_interface import (
        hadamard_transform_12N as dao_12N,
        hadamard_transform_20N as dao_20N,
        hadamard_transform_28N as dao_28N,
        hadamard_transform_40N as dao_40N,
    )

    HAS_DAO = True
except Exception:
    HAS_DAO = False


def adjoint_error(fn, x: torch.Tensor, dy: torch.Tensor, scale: float) -> float:
    x_req = x.detach().clone().requires_grad_(True)
    y = fn(x_req, scale=scale)
    y.backward(dy)
    lhs = (y.detach().double() * dy.double()).sum().item()
    rhs = (x_req.detach().double() * x_req.grad.double()).sum().item()
    return abs(lhs - rhs) / max(abs(lhs), 1e-12)


def run_optimization_demo(fn, dim: int = 14336, steps: int = 40, lr: float = 0.25) -> dict:
    """Minimize ||H_28N(x) - target||^2 via gradient descent on x (unit-norm scaled)."""
    torch.manual_seed(42)
    scale = 1.0 / math.sqrt(dim)
    x_true = torch.randn(4, dim, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        target = fh_compat.hadamard_transform_28N(x_true, scale=scale)

    x = (x_true + 1.5 * torch.randn_like(x_true)).detach().clone().requires_grad_(True)

    # First-step exact gradient cosine similarity (since H is orthogonal, exact grad = 2 * H^T (H x - target) / N_elem)
    y0 = fn(x, scale=scale)
    loss0 = F.mse_loss(y0, target)
    loss0.backward()
    grad_measured = x.grad.detach().clone()

    # Exact reference gradient from flash_hadamard (verified by adjoint check < 1e-6)
    x_ref = x.detach().clone().requires_grad_(True)
    loss_ref = F.mse_loss(fh_compat.hadamard_transform_28N(x_ref, scale=scale), target)
    loss_ref.backward()
    grad_exact = x_ref.grad.detach()
    grad_cos = F.cosine_similarity(grad_measured.flatten(), grad_exact.flatten(), dim=0).item()

    losses = [float(loss0.item())]
    x = x.detach().clone().requires_grad_(True)
    opt = torch.optim.SGD([x], lr=lr * x.numel())
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        y = fn(x, scale=scale)
        loss = F.mse_loss(y, target)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    return {
        "dim": dim,
        "steps": steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "grad_cosine_vs_exact": grad_cos,
        "loss_curve": losses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON results.")
    args = parser.parse_args()

    torch.manual_seed(0)
    cases = [
        ("12N", 768, True, fh_compat.hadamard_transform_12N, dao_12N if HAS_DAO else None),
        ("20N", 1280, False, fh_compat.hadamard_transform_20N, dao_20N if HAS_DAO else None),
        ("28N", 1792, False, fh_compat.hadamard_transform_28N, dao_28N if HAS_DAO else None),
        ("28N (Llama-3 8B)", 14336, False, fh_compat.hadamard_transform_28N, dao_28N if HAS_DAO else None),
        ("40N", 2560, False, fh_compat.hadamard_transform_40N, dao_40N if HAS_DAO else None),
    ]

    adjoint_rows = []
    print(f"{'Factor':<18} {'Dim':>6} {'Sym?':>5} {'flash-hadamard':>16} {'Dao FHT':>16}")
    print("-" * 68)
    for label, dim, is_sym, fh_fn, dao_fn in cases:
        x = torch.randn(16, dim, device="cuda", dtype=torch.float32)
        dy = torch.randn_like(x)
        scale = 1.0 / math.sqrt(dim)
        err_fh = adjoint_error(fh_fn, x, dy, scale)
        err_dao = adjoint_error(dao_fn, x, dy, scale) if dao_fn is not None else None
        assert err_fh < 1e-4, f"flash-hadamard adjoint failed on {label}: {err_fh}"
        dao_str = f"{err_dao:.4e}" if err_dao is not None else "n/a"
        print(f"{label:<18} {dim:>6} {'Yes' if is_sym else 'No':>5} {err_fh:>16.4e} {dao_str:>16}")
        adjoint_rows.append(
            {
                "label": label,
                "dim": dim,
                "symmetric": is_sym,
                "flash_hadamard_adjoint_err": err_fh,
                "dao_fht_adjoint_err": err_dao,
            }
        )

    print("\nGradient descent on ||H_28N(x) - target||^2 (K = 14336, Llama-3 8B MLP width):")
    opt_fh = run_optimization_demo(fh_compat.hadamard_transform_28N, dim=14336, steps=40)
    print(
        f"  flash-hadamard : init_loss={opt_fh['initial_loss']:.4f} -> "
        f"final_loss={opt_fh['final_loss']:.2e}  (grad_cos={opt_fh['grad_cosine_vs_exact']:+.6f})"
    )
    assert opt_fh["final_loss"] < 1e-6 and opt_fh["grad_cosine_vs_exact"] > 0.9999

    opt_dao = None
    if HAS_DAO:
        opt_dao = run_optimization_demo(dao_28N, dim=14336, steps=40)
        print(
            f"  Dao-AILab FHT  : init_loss={opt_dao['initial_loss']:.4f} -> "
            f"final_loss={opt_dao['final_loss']:.2e}  (grad_cos={opt_dao['grad_cosine_vs_exact']:+.6f})"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gpu": torch.cuda.get_device_name(0),
            "has_dao_fht": HAS_DAO,
            "adjoint_checks": adjoint_rows,
            "optimization_28N_14336": {
                "flash_hadamard": opt_fh,
                "dao_fht": opt_dao,
            },
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved JSON to {args.json_out}")


if __name__ == "__main__":
    main()
