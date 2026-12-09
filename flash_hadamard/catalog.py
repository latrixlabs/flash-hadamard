"""
Verified Hadamard matrix catalog registry for flash-hadamard.

Supports six catalog modes:
  - "sylvester":          Standard natural-order H_{2^k} (always symmetric)
  - "dao":                Dao fast-hadamard-transform v1.1.0.post2 (12, 20.will, 28.will, 40.tpal)
  - "quarot":             QuaRot catalog (12, 20, 28.pal2, 36, 40, 52, 60, 108, 140, 156, 172)
  - "quip":               QuIP# catalog (12, 20, 28.pal2, 36, 52, 60, 108, 116, 124, 140, 156, 172)
  - "compressed_tensors": All 66 vLLM/compressed-tensors matrices up to 256 (incl. 32.pal, 224.pal)
  - torch.Tensor:         Arbitrary user-supplied [q, q] matrix (Hadamard, orthogonal, WUSH, etc.)

All catalog matrices are verified against H @ H.T == q * I_q and carry exact symmetry
metadata so autograd backward ALWAYS applies H_q^T when asymmetric.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

_PKG_DIR = Path(__file__).resolve().parent
_DATA_PATH = _PKG_DIR / "catalog_data.json"
_MANIFEST_PATH = _PKG_DIR / "catalog_manifest.json"

BUILTIN_CATALOG_IDS: dict[tuple[str, int], int] = {
    ("dao", 12): 1,
    ("dao", 20): 2,
    ("dao", 28): 3,
    ("dao", 40): 4,
    ("quarot", 28): 5,
    ("quip", 28): 5,  # Byte-identical to quarot:28 (had.28.pal2)
    ("compressed_tensors", 28): 5,  # Byte-identical to had.28.pal2
    ("compressed_tensors", 32): 6,
    ("compressed_tensors", 76): 7,
    ("compressed_tensors", 224): 8,
}

_MANIFEST: dict[str, Any] | None = None
_PACKED: dict[str, np.ndarray] | None = None
_DEVICE_CACHE: dict[tuple[str, int, str, torch.dtype], torch.Tensor] = {}


def _load_manifest() -> dict[str, Any]:
    global _MANIFEST
    if _MANIFEST is None:
        _MANIFEST = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    return _MANIFEST


# Load the small catalog manifest eagerly so cold `torch.compile(fullgraph=True)`
# calls never trace `Path.open()` inside `resolve_factor()`.
if _MANIFEST_PATH.is_file():
    _load_manifest()


def _load_packed() -> dict[str, np.ndarray]:
    global _PACKED
    if _PACKED is None:
        raw = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
        _PACKED = {
            k: np.frombuffer(base64.b64decode(v), dtype=np.uint8).copy()
            for k, v in raw.items()
        }
    return _PACKED


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def list_catalogs() -> dict[str, list[int]]:
    """Return available catalog families and their supported integer factors q."""
    manifest = _load_manifest()
    out: dict[str, list[int]] = {"sylvester": []}
    for fam, entries in manifest["families"].items():
        out[fam] = sorted(int(k) for k in entries.keys())
    return out


def is_symmetric(catalog: str, q: int) -> bool:
    """Return True iff the catalog's order-q matrix satisfies H_q == H_q.T."""
    if catalog == "sylvester":
        return True
    manifest = _load_manifest()
    fam = manifest["families"].get(catalog)
    if fam is None or str(q) not in fam:
        raise ValueError(f"Unknown matrix ({catalog!r}, q={q})")
    return bool(fam[str(q)]["is_symmetric"])


def sylvester_matrix_np(n: int) -> np.ndarray:
    """Construct exact Sylvester Hadamard matrix H_n in int8 ({-1, +1})."""
    if not is_power_of_two(n):
        raise ValueError(f"Sylvester order must be a power of 2, got {n}")
    h = np.array([[1]], dtype=np.int8)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def get_hadamard_matrix_np(catalog: str, q: int) -> np.ndarray:
    """Return the exact order-q matrix from `catalog` as a contiguous int8 numpy array."""
    if catalog == "sylvester":
        return sylvester_matrix_np(q)
    packed = _load_packed()
    key = f"{catalog}__{q}"
    if key not in packed:
        raise ValueError(f"Matrix ({catalog!r}, q={q}) not in catalog")
    bits = np.unpackbits(packed[key], bitorder="little")[: q * q]
    return np.where(bits == 1, 1, -1).astype(np.int8).reshape(q, q)


@torch.compiler.assume_constant_result
def get_hadamard_matrix(
    catalog: str,
    q: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a cached (q, q) torch.Tensor for the requested catalog matrix."""
    dev = torch.device(device)
    cache_key = (catalog, int(q), str(dev), dtype)
    cached = _DEVICE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    arr = get_hadamard_matrix_np(catalog, q)
    t = torch.from_numpy(arr).to(device=dev, dtype=dtype).contiguous()
    _DEVICE_CACHE[cache_key] = t
    return t


def resolve_factor(
    dim: int,
    catalog: str,
    factor: int | None = None,
    allow_pad: bool = False,
) -> tuple[int, int]:
    """
    Resolve (q, inner_pow2) such that dim <= q * inner_pow2 (or dim == q * inner_pow2
    when allow_pad=False), using each ecosystem catalog's exact selection rule.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    if catalog == "sylvester":
        if factor is not None and factor != 1:
            raise ValueError(f"sylvester catalog expects factor=None or 1, got {factor}")
        padded = next_power_of_two(dim)
        if not allow_pad and padded != dim:
            raise ValueError(
                f"dim={dim} is not a power of 2 for catalog='sylvester'. "
                "Specify a Kronecker catalog ('dao', 'quarot', 'quip', 'compressed_tensors'), "
                "a custom H_q tensor, or pass allow_pad=True."
            )
        return 1, padded

    manifest = _load_manifest()
    if catalog not in manifest["families"]:
        raise ValueError(
            f"Unknown catalog {catalog!r}; expected one of: "
            f"sylvester, {', '.join(sorted(manifest['families'].keys()))}, or a 2D torch.Tensor"
        )
    available = {int(k) for k in manifest["families"][catalog].keys()}

    if factor is not None:
        if factor not in available:
            raise ValueError(f"factor={factor} is not available in catalog {catalog!r}")
        min_inner = (dim + factor - 1) // factor
        inner = next_power_of_two(min_inner)
        if not allow_pad and factor * inner != dim:
            raise ValueError(
                f"dim={dim} is not {factor} * 2^r (nearest padded: {factor * inner}); "
                "pass allow_pad=True to opt in to zero-padding"
            )
        return factor, inner

    # Automatic exact resolution following each upstream catalog's exact order
    order: list[int] = manifest["resolution_orders"][catalog]
    for q in order:
        if dim % q == 0 and is_power_of_two(dim // q):
            return q, dim // q

    # Fall back to pure power-of-two if exact
    if is_power_of_two(dim) and catalog != "compressed_tensors":
        return 1, dim

    if allow_pad:
        # For explicit allow_pad=True without factor, pad to next power of 2
        return 1, next_power_of_two(dim)

    raise ValueError(
        f"dim={dim} has no exact q * 2^r factorization in catalog {catalog!r}. "
        "Pass an explicit factor=..., a custom H_q tensor, or allow_pad=True."
    )


def builtin_catalog_id(catalog: str, q: int) -> int:
    return BUILTIN_CATALOG_IDS.get((catalog, int(q)), 0)
