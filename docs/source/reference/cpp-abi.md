# C++ ABI

Header: `cpp/include/flash_hadamard/api.h`.

The C++ ABI is in `namespace fhad`. Every launch function:

- takes 64-bit (`int64_t`) element counts and row strides, so it is safe past `2^31` elements;
- runs asynchronously on the `cudaStream_t` passed by the caller, without allocating or synchronizing, so it can be captured in a CUDA Graph;
- returns a `cudaError_t`: `cudaSuccess` when the kernel was launched, `cudaErrorInvalidValue` or `cudaErrorNotSupported` when the descriptor is invalid or not supported.

## Enums

```cpp
namespace fhad {

enum class DType : int32_t { FP32 = 0, FP16 = 1, BF16 = 2 };

enum class QuantMode : int32_t {
    NONE = 0,
    FP8_E4M3 = 1,
    MXFP4 = 2,
    NVFP4 = 3,
};

enum class ScaleMode : int32_t {
    FP32_EXACT = 0,              // FP8: max(a/448, 1e-12) | MXFP4: cuDNN ceil | NVFP4: standard
    UE8M0_POW2 = 1,              // FP8: 2^ceil(log2(a/448)) | MXFP4: OCP MX v1.1 floor
    NVFP4_FOUR_OVER_SIX_MAE = 2, // NVFP4: Four Over Six (t in {4, 6}, MAE)
    NVFP4_FOUR_OVER_SIX_MSE = 3, // NVFP4: Four Over Six (t in {4, 6}, MSE)
};

enum class ScaleLayout : int32_t {
    ROW_MAJOR = 0,                 // [M, K/G]
    DEEPGEMM_MN_MAJOR = 1,         // SM90 DeepGEMM: FP32 [K/G, round_up(M, 4)]
    DEEPGEMM_UE8M0_PACKED = 2,     // SM100 DeepGEMM: int32 [ceil(K/512), round_up(M, 4)]
    BLACKWELL_SWIZZLED_128x4 = 3,  // Blackwell CUTLASS SfKMajorAtom 128x4 swizzled scales
};

enum class BuiltinCatalogId : int32_t {
    CUSTOM_OR_GENERIC = 0,
    DAO_12 = 1,
    DAO_20 = 2,
    DAO_28 = 3,
    DAO_40 = 4,
    QUAROT_28 = 5,
    CT_32 = 6,
    CT_76 = 7,
    CT_224 = 8,
};

} // namespace fhad
```

## Launchers

### `launch_hadamard_pow2(const HadamardPow2Desc&, cudaStream_t)`

Full-row Sylvester transform for power-of-two sizes ($N \in \{1 \dots 65536\}$). Supports `in_place = true` (`out_ptr == x_ptr`), 64-bit row strides and optional zero-padding (`padded_dim >= dim`).

### `launch_hadamard_kron(const HadamardKronDesc&, cudaStream_t)`

Kronecker transform $M = (H_q^T \text{ if transpose else } H_q) \otimes H_{\text{inner\_pow2}}$ in one kernel, with `padded_dim == q * inner_pow2`. The matrix is read from `hq_f32_ptr` and `hq_native_ptr`, and is never assumed to be symmetric.

### `launch_block_hadamard(const BlockHadamardDesc&, cudaStream_t)`

Block-diagonal transform over consecutive slices of `block_size`. With `mat_f32_ptr == nullptr` the block is the Sylvester matrix $H_{\text{block\_size}}$. With a `[block_size, block_size]` matrix it can be any dense block, orthogonal or not (as in WUSH), and `transpose` applies.

### `launch_fused_hadamard(const FusedHadamardDesc&, cudaStream_t)`

`Permute -> SwiGLU -> Rademacher -> Sylvester H_dim -> (NONE | FP8_E4M3 | MXFP4 | NVFP4)` in one pass. FP8 is per row or grouped (`group_size=128`), MXFP4 uses `G=32` and NVFP4 `G=16`. The trailing fields have defaults (`scale_mode = ScaleMode::FP32_EXACT`, `scale_layout = ScaleLayout::ROW_MAJOR`, `global_scale = 1.0f`); set `scale_layout` to `BLACKWELL_SWIZZLED_128x4` to write the scales in that layout.

### `launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc&, cudaStream_t)`

`Residual-Add (unrotated residual_out) -> RMSNorm -> Rademacher -> Block Sylvester H_b (b in {0, 16, 32, 64, 128}) -> Grouped FP8 / MXFP4 / NVFP4` in one pass, for `dim >= 128` with `dim % 128 == 0`.

- FP8: `group_size in {32, 64, 128}`, with `ROW_MAJOR`, `DEEPGEMM_MN_MAJOR`, `DEEPGEMM_UE8M0_PACKED` or `BLACKWELL_SWIZZLED_128x4` scales.
- MXFP4: `group_size == 32`, with `ROW_MAJOR` or `BLACKWELL_SWIZZLED_128x4` scales and OCP MX or cuDNN rounding.
- NVFP4: `group_size == 16`, with `ROW_MAJOR` or `BLACKWELL_SWIZZLED_128x4` scales, `global_scale` and optional Four Over Six.

### `launch_rope_hadamard(const RopeHadamardDesc&, cudaStream_t)`

RoPE (NeoX split-half or interleaved) followed by a block transform, in one pass and without shared memory. `head_dim` is 64, 128 or 256; the portable fallback accepts any power of two in `[16, 256]`. The output can be FP8, MXFP4 or NVFP4, with `ROW_MAJOR` or `BLACKWELL_SWIZZLED_128x4` scales. With `inverse_rope = true` the kernel computes $\text{RoPE}(\cos, -\sin)(s \cdot H_D\, x)$, which is both the inverse and the backward pass.

### `launch_moe_fused_hadamard(const MoeFusedHadamardDesc&, cudaStream_t)`

`Gather(token_indices) -> Optional SwiGLU(gate, up) -> Optional RouterWeight -> Optional Rademacher -> Sylvester Hadamard (Block H_{16..256} or Full-Row H_{dim}) -> Optional FP8 / MXFP4 / NVFP4` in one pass, for token-grouped MoE layers. Scales can be `ROW_MAJOR`, `DEEPGEMM_MN_MAJOR`, `DEEPGEMM_UE8M0_PACKED` or `BLACKWELL_SWIZZLED_128x4`.

## Runtime introspection

```cpp
const char* active_arch_name(int device = -1);  // cached per device ordinal, zero GPU sync
const char* compiled_archs();                   // e.g. "sm_90a;sm_120a;sm_100a;sm_103a;common"
```

## Example

```cpp
#include "flash_hadamard/api.h"
#include <cmath>

void run_bf16_4096(const void* d_in, void* d_out, int64_t rows, cudaStream_t stream) {
    fhad::HadamardPow2Desc desc{};
    desc.x_ptr = d_in;
    desc.out_ptr = d_out;
    desc.rows = rows;
    desc.dim = 4096;
    desc.padded_dim = 4096;
    desc.x_row_stride = 4096;
    desc.out_row_stride = 4096;
    desc.scale = 1.0f / std::sqrt(4096.0f);
    desc.dtype = fhad::DType::BF16;
    desc.in_place = (d_in == d_out);
    cudaError_t err = fhad::launch_hadamard_pow2(desc, stream);
    (void)err;
}
```
