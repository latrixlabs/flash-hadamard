# Operators

## `hadamard_transform`

```python
flash_hadamard.hadamard_transform(
    x: torch.Tensor,
    scale: float | None = None,
    *,
    catalog: str | torch.Tensor = "sylvester",
    factor: int | None = None,
    transpose: bool = False,
    in_place: bool = False,
    allow_pad: bool = False,
) -> torch.Tensor
```

Applies a Hadamard transform along the last dimension of a CUDA tensor `x` (`float16`, `bfloat16` or `float32`): the full-row Sylvester transform for power-of-two sizes ($N \in \{1 \dots 65536\}$), or a Kronecker transform $M = H_q \otimes H_{2^r}$.

- **`scale`**: Output multiplier. Defaults to $1 / \sqrt{\text{padded\_dim}}$, which makes the transform orthonormal.
- **`catalog`**: `"sylvester"`, `"dao"`, `"quarot"`, `"quip"`, `"compressed_tensors"`, or a custom 2D `torch.Tensor` of shape `(q, q)`.
- **`factor`**: Outer Kronecker order $q$, for example `12, 20, 28, 36, 40, 76, 116, 224`. Resolved from `catalog` if omitted.
- **`transpose`**: Applies $H_q^T \otimes H_{2^r}$. The backward pass flips it.
- **`in_place`**: Overwrites `x`. Requires `requires_grad=False` and a contiguous or 2D row-strided tensor.
- **`allow_pad`**: Default `False`, which raises a `ValueError` for an unsupported size instead of zero-padding it.

## `block_hadamard_transform`

```python
flash_hadamard.block_hadamard_transform(
    x: torch.Tensor,
    block_size: int,
    scale: float | None = None,
    *,
    matrix: str | torch.Tensor = "sylvester",
    transpose: bool = False,
    in_place: bool = False,
) -> torch.Tensor
```

Applies an independent transform to each `block_size`-wide slice of the last dimension. The block can be a Sylvester matrix (`2..65536`), a dense catalog matrix (for example `matrix="compressed_tensors"` with `block_size=32`), or any dense 2D `torch.Tensor`, orthogonal or not (as in WUSH). The backward pass applies $M^T$.

## `fused_hadamard_transform` and `swiglu_hadamard_transform`

```python
flash_hadamard.fused_hadamard_transform(
    x: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
    scale: float | None = None,
    quant: Literal["none", "fp8_e4m3", "mxfp4", "nvfp4"] | None = None,
    group_size: int | None = None,
    scale_mode: str = "fp32_exact",
    scale_layout: Literal["row_major", "blackwell_swizzled_128x4"] = "row_major",
    global_scale: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]

flash_hadamard.swiglu_hadamard_transform(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    signs: torch.Tensor | None = None,
    scale: float | None = None,
    quant: Literal["none", "fp8_e4m3", "mxfp4", "nvfp4"] | None = None,
    group_size: int | None = None,
    scale_mode: str = "fp32_exact",
    scale_layout: Literal["row_major", "blackwell_swizzled_128x4"] = "row_major",
    global_scale: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

`Permute -> SwiGLU(gate, x) -> Rademacher(signs) -> Sylvester H_dim -> Optional Quantization` in one pass. Returns `out` when `quant` is `None` or `"none"`, and `(q_out, scales)` for `"fp8_e4m3"` (`group_size=dim` or `128`), `"mxfp4"` (`G=32`) and `"nvfp4"` (`G=16`). `scale_layout="blackwell_swizzled_128x4"` writes the scales as `[round_up(M, 128), round_up(K/G, 4)]`, padded with zeros. `scale_mode` selects OCP MX or cuDNN rounding, and `global_scale` applies to NVFP4.

## `rmsnorm_hadamard_quant` and `rmsnorm_hadamard_fp8`

```python
flash_hadamard.rmsnorm_hadamard_quant(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 128,
    quant: Literal["fp8_e4m3", "mxfp4", "nvfp4"] = "fp8_e4m3",
    group_size: int | None = None,
    scale_mode: Literal[
        "fp32_exact", "cudnn_ceil", "ue8m0_pow2", "ocp_mx_v1_1",
        "four_over_six_mae", "four_over_six_mse",
    ] = "fp32_exact",
    scale_layout: Literal[
        "row_major", "deepgemm_mn_major", "deepgemm_ue8m0_packed", "blackwell_swizzled_128x4"
    ] = "row_major",
    eps: float = 1e-6,
    global_scale: float = 1.0,
    residual_in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]

flash_hadamard.rmsnorm_hadamard_fp8(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 128,
    group_size: int = 128,
    scale_mode: Literal["fp32_exact", "ue8m0_pow2"] = "fp32_exact",
    scale_layout: Literal[
        "row_major", "deepgemm_mn_major", "deepgemm_ue8m0_packed", "blackwell_swizzled_128x4"
    ] = "deepgemm_mn_major",
    eps: float = 1e-6,
    residual_in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
```

Residual add, RMSNorm, block transform and quantization in one pass, for `dim >= 128` and a multiple of `128`, with `hadamard_block_size in {0, 16, 32, 64, 128}`. Returns `(q_out, scales)` when `residual is None`, and `(q_out, scales, residual_out)` otherwise, where `residual_out = cast(x + residual)` is the sum before normalization and rotation.

- **FP8** (`quant="fp8_e4m3"`, or `rmsnorm_hadamard_fp8`): `group_size in {32, 64, 128}`. `"deepgemm_ue8m0_packed"` requires `group_size=128` and `scale_mode="ue8m0_pow2"`; `"blackwell_swizzled_128x4"` requires `scale_mode="ue8m0_pow2"`.
- **MXFP4** (`quant="mxfp4"`): `group_size=32`, `scale_layout` in `{"row_major", "blackwell_swizzled_128x4"}`, `scale_mode` in `{"ocp_mx_v1_1", "ue8m0_pow2", "cudnn_ceil", "fp32_exact"}`.
- **NVFP4** (`quant="nvfp4"`): `group_size=16`, `scale_layout` in `{"row_major", "blackwell_swizzled_128x4"}`, a `global_scale`, and optionally `scale_mode` in `{"four_over_six_mae", "four_over_six_mse"}`.

## `rope_hadamard_transform`

```python
flash_hadamard.rope_hadamard_transform(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    scale: float | None = None,
    interleaved: bool = False,
    inverse_rope: bool = False,
    quant: Literal["fp8_e4m3", "mxfp4", "nvfp4"] | None = None,
    group_size: int | None = None,
    scale_mode: str = "fp32_exact",
    scale_layout: Literal["row_major", "blackwell_swizzled_128x4"] = "row_major",
    global_scale: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

RoPE (NeoX split-half or interleaved) followed by a block transform (`head_dim ∈ {64, 128, 256}`), in one pass and without shared memory, with optional FP8, MXFP4 or NVFP4 quantization for the KV cache. `inverse_rope=True` computes $\text{RoPE}(\cos, -\sin)(s \cdot H_D\, x)$, which is always the exact adjoint (used by `.backward()`) and is the exact inverse whenever $s_{\text{fwd}} \cdot s_{\text{inv}} = 1 / D$ (including the default `scale=None` = $1 / \sqrt{D}$).

## `moe_swiglu_hadamard_quant`

```python
flash_hadamard.moe_swiglu_hadamard_quant(
    gate: torch.Tensor,
    up: torch.Tensor | None = None,
    *,
    token_indices: torch.Tensor | None = None,
    router_weights: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    hadamard_block_size: int = 128,
    scale: float | None = None,
    quant: Literal["fp8_e4m3", "mxfp4", "nvfp4"] | None = "fp8_e4m3",
    group_size: int | None = None,
    scale_mode: str = "fp32_exact",
    scale_layout: Literal[
        "row_major", "deepgemm_mn_major", "deepgemm_ue8m0_packed", "blackwell_swizzled_128x4"
    ] = "row_major",
    global_scale: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

`Gather(token_indices) -> Optional SwiGLU(gate, up) -> Optional RouterWeight -> Optional Rademacher -> Sylvester Hadamard (Block H_{16..256} or Full-Row H_dim) -> Optional FP8/MXFP4/NVFP4` in one pass, for token-grouped MoE layers.
