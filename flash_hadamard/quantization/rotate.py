"""
GPU-accelerated offline weight rotation toolkit for QuaRot / SpinQuant / DeepSeek-V3 / MXFP4 / NVFP4.

Preserves exact mathematical invariance across symmetric AND asymmetric orthogonal catalogs:
  - axis="in":  W_rot = (W * s) @ Q^T   =>  (X * s @ Q^T) @ W_rot^T = X @ W^T
  - axis="out": W_rot = Q @ (s[:, None] * W)  =>  U @ W_rot^T = (U @ W^T) * s @ Q^T
"""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any, Literal

import torch

import flash_hadamard as fh


def _apply_hadamard_rows(
    mat_2d: torch.Tensor,
    *,
    block_size: int | None = None,
    catalog: str | torch.Tensor = "sylvester",
    factor: int | None = None,
    transpose: bool = False,
) -> torch.Tensor:
    if block_size is not None and block_size > 0:
        return fh.block_hadamard_transform(mat_2d, block_size, matrix=catalog, transpose=transpose)
    return fh.hadamard_transform(mat_2d, catalog=catalog, factor=factor, transpose=transpose)


@torch.no_grad()
def rotate_weight(
    weight: torch.Tensor,
    *,
    axis: Literal["in", "out"] = "in",
    catalog: str | torch.Tensor = "sylvester",
    factor: int | None = None,
    block_size: int | None = None,
    signs: torch.Tensor | None = None,
    transpose: bool = False,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """
    GPU-accelerated offline Hadamard rotation of a 2D Linear weight `[out_features, in_features]`.

    Args:
        weight:     2D tensor `[N, K]` (CPU or CUDA; float32, float16, or bfloat16).
        axis:       `"in"` rotates along `K` (`W_rot = (W * signs) @ Q^T`, cancelling online
                    input rotation `x -> (x * signs) @ Q^T`); `"out"` rotates along `N`
                    (`W_rot = Q @ (signs[:, None] * W)`, absorbing an output rotation into the weight).
        catalog:    Matrix family (`"sylvester"`, `"dao"`, `"quarot"`, `"quip"`,
                    `"compressed_tensors"`, or custom dense `[q, q]` tensor).
        factor:     Optional Kronecker outer factor `q` (auto-resolved if omitted).
        block_size: Optional block-diagonal block size (uses `catalog` matrix and `transpose`;
                    e.g. `16, 32, 64, 128, 256` for Sylvester, or `32` with `catalog="compressed_tensors"`).
        signs:      Optional 1D Rademacher sign vector in `{-1, +1}` along the rotated axis.
        transpose:  If True, apply `Q^T` instead of `Q`.
        device:     CUDA device used for acceleration when `weight` resides on CPU.
    """
    if weight.ndim != 2:
        raise ValueError(f"rotate_weight expects a 2D weight [N, K], got shape {tuple(weight.shape)}")
    if axis not in ("in", "out"):
        raise ValueError(f"axis must be 'in' or 'out', got {axis!r}")

    orig_device = weight.device
    orig_dtype = weight.dtype
    run_dev = torch.device(device) if device is not None else (
        orig_device if orig_device.type == "cuda" else torch.device("cuda")
    )
    if orig_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        work = weight.to(device=run_dev, dtype=torch.float32)
    else:
        work = weight.to(device=run_dev)

    if axis == "out":
        work = work.t().contiguous()
    else:
        work = work.contiguous()

    if signs is not None:
        s_dev = signs.to(device=run_dev, dtype=work.dtype)
        if s_dev.ndim != 1 or s_dev.numel() != work.shape[-1]:
            raise ValueError(
                f"signs length {s_dev.numel()} does not match rotated axis width {work.shape[-1]}"
            )
        work = work * s_dev

    rot = _apply_hadamard_rows(
        work,
        block_size=block_size,
        catalog=catalog,
        factor=factor,
        transpose=transpose,
    )

    if axis == "out":
        rot = rot.t().contiguous()
    return rot.to(device=orig_device, dtype=orig_dtype)


@torch.no_grad()
def rotate_glu_mlp_pair(
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    in_block_size: int | None = 128,
    in_catalog: str = "sylvester",
    in_factor: int | None = None,
    in_signs: torch.Tensor | None = None,
    down_block_size: int | None = None,
    down_catalog: str = "sylvester",
    down_factor: int | None = None,
    down_signs: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Jointly rotate a SwiGLU MLP weight triple `(gate_proj, up_proj, down_proj)`:
      - `gate_proj` & `up_proj` are rotated along `axis="in"` (matching online RMSNorm+Hadamard).
      - `down_proj` is rotated along `axis="in"` (matching online SwiGLU+Hadamard / MoE Hadamard).
    """
    g_rot = rotate_weight(
        gate_proj,
        axis="in",
        block_size=in_block_size,
        catalog=in_catalog,
        factor=in_factor,
        signs=in_signs,
        device=device,
    )
    u_rot = rotate_weight(
        up_proj,
        axis="in",
        block_size=in_block_size,
        catalog=in_catalog,
        factor=in_factor,
        signs=in_signs,
        device=device,
    )
    d_rot = rotate_weight(
        down_proj,
        axis="in",
        block_size=down_block_size,
        catalog=down_catalog,
        factor=down_factor,
        signs=down_signs,
        device=device,
    )
    return g_rot, u_rot, d_rot


def _match_rule(name: str, rules: dict[str, dict[str, Any]] | list[tuple[str, dict[str, Any]]]) -> dict[str, Any] | None:
    items = rules.items() if isinstance(rules, dict) else rules
    for pattern, cfg in items:
        if name == pattern or fnmatch.fnmatch(name, pattern):
            return cfg
    return None


@torch.no_grad()
def rotate_safetensors_checkpoint(
    src_path: str | Path,
    dst_path: str | Path,
    rules: dict[str, dict[str, Any]] | list[tuple[str, dict[str, Any]]],
    *,
    verify: bool = True,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """
    Stream a `.safetensors` checkpoint through GPU-accelerated `rotate_weight`, preserve
    unmatched tensors and metadata verbatim, and optionally verify Frobenius norm invariance.

    Example `rules`:
        {
            "*gate_proj.weight": {"axis": "in", "block_size": 128},
            "*up_proj.weight":   {"axis": "in", "block_size": 128},
            "*down_proj.weight": {"axis": "in", "catalog": "sylvester"},
        }
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, str] = {}
    out_tensors: dict[str, torch.Tensor] = {}
    rotated_names: list[str] = []
    max_norm_rel_err = 0.0

    with safe_open(str(src), framework="pt", device="cpu") as f:
        raw_meta = f.metadata()
        if raw_meta:
            metadata = dict(raw_meta)
        for key in f.keys():
            t = f.get_tensor(key)
            cfg = _match_rule(key, rules)
            if cfg is not None and t.ndim == 2:
                rot = rotate_weight(
                    t,
                    axis=cfg.get("axis", "in"),
                    catalog=cfg.get("catalog", "sylvester"),
                    factor=cfg.get("factor"),
                    block_size=cfg.get("block_size"),
                    signs=cfg.get("signs"),
                    transpose=bool(cfg.get("transpose", False)),
                    device=device,
                )
                if verify:
                    n_orig = float(t.float().norm().item())
                    n_rot = float(rot.float().norm().item())
                    rel = abs(n_rot - n_orig) / max(n_orig, 1e-12)
                    max_norm_rel_err = max(max_norm_rel_err, rel)
                    tol = 5e-2 if t.dtype in (torch.bfloat16, torch.float16) else 1e-4
                    if rel > tol:
                        raise RuntimeError(
                            f"Orthogonality check failed for {key!r}: norm rel_err={rel:.3e} > {tol}"
                        )
                out_tensors[key] = rot.contiguous()
                rotated_names.append(key)
            else:
                out_tensors[key] = t.contiguous()

    metadata["flash_hadamard_rotated"] = "true"
    metadata["flash_hadamard_version"] = fh.__version__
    save_file(out_tensors, str(dst), metadata=metadata)
    return {
        "src": str(src),
        "dst": str(dst),
        "num_total_tensors": len(out_tensors),
        "num_rotated_tensors": len(rotated_names),
        "rotated_keys": rotated_names,
        "max_norm_rel_err": max_norm_rel_err,
    }


__all__ = [
    "rotate_weight",
    "rotate_glu_mlp_pair",
    "rotate_safetensors_checkpoint",
]
