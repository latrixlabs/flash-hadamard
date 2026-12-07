# Layers and Utilities

## Layers

| Module | Role |
|---|---|
| `HadamardRotation` | Full-row Sylvester or Kronecker rotation, with optional random signs |
| `BlockHadamardRotation` | Block-diagonal rotation with a Sylvester, catalog (`ct:32`) or custom matrix |
| `FusedSwiGLUHadamard` | SwiGLU, random signs, transform and optional FP8 or FP4 quantization in one pass (the R4 rotation of QuaRot and SpinQuant) |
| `HadamardQuantLinear` | Rotated `nn.Linear`, with `from_linear()` and `rotate_weight_()` |
| `DeepSeekRMSNormHadamardFP8` | RMSNorm with a learned `weight`, residual output, `H128` and FP8 for DeepGEMM |
| `BlockQuantHadamard` | Block transform with MXFP4 (OCP MX or cuDNN rounding) or NVFP4 (`global_scale`, Four Over Six) |

## Utilities

- `flash_hadamard.active_backend(device=None)`: name of the backend selected for the device, such as `"sm_90a"`, `"sm_120a"` or `"common"`.
- `flash_hadamard.compiled_archs()`: list of the backends in the loaded binary, such as `["sm_90a", "sm_120a", "sm_100a", "sm_103a", "common"]`.
- `flash_hadamard.list_catalogs()`: dict from catalog name to its supported orders, sorted.
- `flash_hadamard.get_hadamard_matrix(catalog, q, *, device="cpu", dtype=torch.float32)`: the `(q, q)` matrix, cached. Decorated with `@torch.compiler.assume_constant_result`.
- `flash_hadamard.is_symmetric(catalog, q)`: `bool`.
- `flash_hadamard.load_extension(ext_dir=None)`: loads `flash_hadamard._C`, or a `.so` from `ext_dir` or `FLASH_HADAMARD_EXT_DIR`, and returns `torch.ops.flash_hadamard`.
- `flash_hadamard.compat`: `hadamard_transform` and `hadamard_transform_{12,20,28,40}N` with the interface of `fast-hadamard-transform`.
