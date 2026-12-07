# Migrating from fast-hadamard-transform

`flash_hadamard.compat` has the same functions as `fast-hadamard-transform`, so existing code only needs a different import.

## Compatibility module

Replace the import:

```python
# Before
# from fast_hadamard_transform import hadamard_transform
# from fast_hadamard_transform.fast_hadamard_transform_interface import (
#     hadamard_transform_12N, hadamard_transform_20N,
#     hadamard_transform_28N, hadamard_transform_40N,
# )

# After
from flash_hadamard.compat import (
    hadamard_transform,
    hadamard_transform_12N,
    hadamard_transform_20N,
    hadamard_transform_28N,
    hadamard_transform_40N,
)
```

### What changes

1. **Gradients.** `hadamard_transform_20N`, `hadamard_transform_28N` and `hadamard_transform_40N` apply the transpose $H_q^T \otimes H_{2^r}$ in `.backward()`. `fast-hadamard-transform` applies the forward matrix there, which is wrong for these three sizes.
2. **Forward outputs stay the same.** The `dao` matrices for `12N`, `20N`, `28N` and `40N` are identical to the originals, and `compat` keeps `allow_pad=True` as its default.
3. **Compilation.** The functions work under `torch.compile(fullgraph=True)` and in CUDA Graphs.
4. **Speed.** On GH200, throughput is 1.5×–4.9× higher and decode latency 2.5×–3.9× lower. The [library comparison](../performance/three-way-comparison.md) has the other GPUs.

## Moving to the native API

New code should use the main API:

| `fast-hadamard-transform` | `flash-hadamard` | Difference |
|---|---|---|
| `hadamard_transform(x, scale)` | `fh.hadamard_transform(x, scale)` | Defaults to `scale=1/sqrt(N)` and `allow_pad=False`; supports `N=65536` and `in_place=True` |
| `hadamard_transform_28N(x, scale)` | `fh.hadamard_transform(x, scale, catalog="dao", factor=28)` | The catalog is named (`dao`, `quarot`, `quip` or `compressed_tensors`), and the backward pass uses the transpose |
| `silu(g) * up` → `hadamard_transform` | `fh.swiglu_hadamard_transform(g, up, signs=s, quant="mxfp4")` | One kernel instead of several passes, about 4× faster |
| PyTorch RMSNorm + block H128 + FP8 | `fh.rmsnorm_hadamard_fp8(x, residual=r, norm_weight=w)` | One kernel that writes the DeepGEMM scale layouts |
