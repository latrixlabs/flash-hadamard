# Catalogs and Exact Autograd

Quantization methods for LLMs do not agree on one Hadamard matrix for a given size, and a matrix from one source does not undo a rotation made with another. The transpose matters as well: most of these matrices are not symmetric, so a backward pass that applies $H_q$ where it should apply $H_q^T$ gives wrong gradients.

flash-hadamard ships 93 matrices in 5 named families, records where each one comes from, accepts any 2D tensor as a custom matrix, and applies the exact transpose in the backward pass.

## Catalog registry

Every matrix in `flash_hadamard/catalog_data.json` is checked by the generator and by the tests to satisfy:

$$H_q \, H_q^T = q \, I_q, \qquad H_{ij} \in \{-1, +1\}$$

| Catalog | Source | Orders and example widths | Symmetry |
|---|---|---|---|
| `sylvester` | Power-of-2 $H_{2^k}$ | $1 \dots 65536$ (`fp16`, `bf16`, `fp32`) | Symmetric ($H^T = H$) |
| `dao` | Dao-AILab `fast-hadamard-transform` | 12 (12288), 20 (20480), 28 (14336, 28672), 40 (40960) | Non-symmetric for 20, 28, 40 |
| `quarot` | QuaRot / SpinQuant Paley constructions | 12..172 incl. 28 (14336, 7168), 36 (`18432 = 36×512`) | Varies, recorded per matrix |
| `quip` | QuIP# randomized Hadamard tables | 12..172 incl. 116 (`14848 = 116×128`) | Varies, recorded per matrix |
| `compressed_tensors` | vLLM / Neural Magic `compressed-tensors` (66 matrices) | 32 (`H32.pal` block), 76 (9728), 224 (`14336 = 224×64`) | Varies, recorded per matrix |
| Custom `torch.Tensor` | Any dense $M \in \mathbb{R}^{q \times q}$ | WUSH (non-orthogonal), FlatQuant, OSTQuant, DuQuant++ | Any; the backward pass uses the transpose |

To list the catalogs and their orders:

```python
import flash_hadamard as fh

print(fh.list_catalogs())
print("dao:28 symmetric?", fh.is_symmetric("dao", 28))        # False
print("quarot:36 symmetric?", fh.is_symmetric("quarot", 36))  # True
```

## Exact backward for non-symmetric matrices

For a Kronecker transform $M = H_q \otimes H_{2^r}$, the adjoint is:

$$M^T = (H_q \otimes H_{2^r})^T = H_q^T \otimes H_{2^r}$$

`dao:20`, `dao:28` and `dao:40` are not symmetric ($H_q \neq H_q^T$). Calling the forward kernel in the backward pass, as upstream `fast-hadamard-transform` does, gives gradients with a relative error of order 1.

flash-hadamard registers adjoint rules for `hadamard_kron` and `block_hadamard` in `flash_hadamard/_torch/custom_ops.py`: the backward pass calls the same kernel with `transpose` flipped. The tests compare the result with a float64 CPU reference for every non-symmetric catalog and for a custom asymmetric matrix.

```python
import torch
import flash_hadamard.compat as fht

x = torch.randn(8, 14336, device="cuda", dtype=torch.float32, requires_grad=True)
dy = torch.randn_like(x)
y = fht.hadamard_transform_28N(x, scale=1.0 / (14336 ** 0.5))
y.backward(dy)

# Adjoint identity <H x, dy> == <x, H^T dy> holds to ~1e-7 in FP32
lhs = (y.detach() * dy).sum().item()
rhs = (x.detach() * x.grad).sum().item()
assert abs(lhs - rhs) / (abs(lhs) + 1e-8) < 1e-5
```

## Padding

Zero-padding a vector whose length is not a power of two and truncating the output breaks orthogonality ($H^T H \neq I$). The default is therefore `allow_pad=False`, which raises a `ValueError` for such a length unless you:

1. select a Kronecker catalog (`catalog="dao"`, `"quarot"`, `"quip"` or `"compressed_tensors"`), or
2. opt in with `allow_pad=True`.

## Catalogs under `torch.compile`

`get_hadamard_matrix()` is decorated with `@torch.compiler.assume_constant_result`. Dynamo therefore treats a catalog matrix as a constant and does not break the graph, even the first time the matrix is loaded.

Next: [Quantization Producers](quantization-producers.md).
