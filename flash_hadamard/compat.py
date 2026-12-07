"""
Compatibility layer with the interface of Dao-AILab `fast_hadamard_transform`.

Same signatures, default scale=1.0, implicit zero-padding and the same H_12, H_20.will,
H_28.will and H_40.tpal matrices as fast-hadamard-transform v1.1.0.post2. The one difference
is the backward pass of the 20N, 28N and 40N variants, which applies H^T instead of H.
"""

from __future__ import annotations

import torch

from . import hadamard_transform as _hadamard_transform


def hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _hadamard_transform(x, scale=scale, catalog="sylvester", allow_pad=True)


def hadamard_transform_12N(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _hadamard_transform(x, scale=scale, catalog="dao", factor=12, allow_pad=True)


def hadamard_transform_20N(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _hadamard_transform(x, scale=scale, catalog="dao", factor=20, allow_pad=True)


def hadamard_transform_28N(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _hadamard_transform(x, scale=scale, catalog="dao", factor=28, allow_pad=True)


def hadamard_transform_40N(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _hadamard_transform(x, scale=scale, catalog="dao", factor=40, allow_pad=True)


__all__ = [
    "hadamard_transform",
    "hadamard_transform_12N",
    "hadamard_transform_20N",
    "hadamard_transform_28N",
    "hadamard_transform_40N",
]
