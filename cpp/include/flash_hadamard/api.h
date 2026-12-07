// flash-hadamard: C++20 ABI between the PyTorch bindings, C++ applications and the kernels.
//
// The kernels behind the launch entry points below are in cpp/flash_hadamard/kernels/, one
// directory per architecture plus common/. dispatch.cu selects the backend at run time.
// The descriptor structs are a stable contract: existing fields keep their layout and meaning.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace fhad {

enum class DType : int32_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
};

enum class QuantMode : int32_t {
    NONE = 0,       // Output has same dtype as input (FP32 / FP16 / BF16)
    FP8_E4M3 = 1,   // Output: float8_e4m3fn, scales: float32 per-row (or per-group)
    MXFP4 = 2,      // Output: uint8 packed 2x E2M1 per byte, scales: uint8 E8M0 per group_size=32
    NVFP4 = 3,      // Output: uint8 packed 2x E2M1 per byte, scales: float8_e4m3fn per group_size=16
};

enum class ScaleMode : int32_t {
    // FP8: exact FP32 s = max(a / 448, 1e-12)
    // MXFP4: cuDNN batch-invariant ceil s = 2^ceil(log2(a / 6))
    // NVFP4: standard RNE_E4M3(a / (6 * g))
    FP32_EXACT = 0,
    // FP8: DeepSeek-V3 / DeepGEMM power-of-2 UE8M0 s = 2^ceil(log2(a / 448))
    // MXFP4: OCP MX v1.1 default (delta=0) floor s = 2^(floor(log2(a)) - 2)
    UE8M0_POW2 = 1,
    // NVFP4: Four Over Six (evaluate t in {4, 6}, pick lower MAE block)
    NVFP4_FOUR_OVER_SIX_MAE = 2,
    // NVFP4: Four Over Six (evaluate t in {4, 6}, pick lower MSE block)
    NVFP4_FOUR_OVER_SIX_MSE = 3,
};

enum class ScaleLayout : int32_t {
    // Standard row-major [M, K / group_size]
    ROW_MAJOR = 0,
    // DeepGEMM SM90: MN-major FP32 [K / group_size, aligned_M], aligned_M = round_up(M, 4), 16B aligned
    DEEPGEMM_MN_MAJOR = 1,
    // DeepGEMM SM100: MN-major prepacked int32 [ceil(K / (4 * group_size)), aligned_M], 4x UE8M0 bytes/int32 (low K in low byte)
    DEEPGEMM_UE8M0_PACKED = 2,
    // Blackwell CUTLASS / TensorRT-LLM / vLLM / FlashInfer 128x4 SfAtom swizzled block-scale layout:
    //   buffer shape [round_up(M, 128), round_up(K / group_size, 4)] (zero-padded tail).
    //   offset(m, k) = ((m / 128) * ceil(num_groups / 4) + (k / 4)) * 512
    //                + (m % 32) * 16 + ((m % 128) / 32) * 4 + (k % 4)
    BLACKWELL_SWIZZLED_128x4 = 3,
};

// Built-in fast-path catalog IDs matching fhad::catalog::kMat_* in catalog_tables.h.
// When builtin_id == 0 (CUSTOM_OR_GENERIC), kernels read H_q directly from hq_f32_ptr / hq_native_ptr.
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

// Full-row Sylvester power-of-two Walsh-Hadamard transform:
//   y[r, 0:dim] = scale * (H_{padded_dim} @ pad0(x[r, 0:dim]))[0:dim]
// All offsets and strides are 64-bit (in elements, never int32) to prevent >2^31 overflow.
struct HadamardPow2Desc {
    const void* x_ptr;
    void* out_ptr;            // May alias x_ptr when in_place == true
    int64_t rows;
    int64_t dim;              // Logical row width
    int64_t padded_dim;       // Power of two >= dim (== dim unless allow_pad=true)
    int64_t x_row_stride;     // Stride between rows in elements (contiguous: dim)
    int64_t out_row_stride;   // Stride between output rows in elements
    float scale;
    DType dtype;
    bool in_place;
};

// Single-kernel Kronecker Hadamard transform:
//   M = (H_q^T if transpose else H_q) ⊗ H_{inner_pow2}
//   padded_dim = q * inner_pow2, index i = c * inner_pow2 + j (c in [0, q), j in [0, inner_pow2))
//   Apply H_{inner_pow2} within each contiguous chunk of length inner_pow2,
//   then apply H_q (or H_q^T when transpose==true) across the q chunks.
struct HadamardKronDesc {
    const void* x_ptr;
    void* out_ptr;            // May alias x_ptr when in_place == true
    const float* hq_f32_ptr;  // Contiguous row-major [q, q] FP32 matrix (untransposed H_q)
    const void* hq_native_ptr;// Contiguous row-major [q, q] matrix in `dtype` (untransposed H_q)
    int64_t rows;
    int64_t dim;
    int64_t padded_dim;       // q * inner_pow2
    int64_t x_row_stride;
    int64_t out_row_stride;
    int32_t q;                // Outer factor >= 1
    int32_t inner_pow2;       // Power of two >= 1
    BuiltinCatalogId builtin_id;
    float scale;
    DType dtype;
    bool transpose;           // when true, multiply by H_q^T; H_q is never assumed to be symmetric
    bool in_place;
};

// Block-diagonal transform over contiguous blocks of size `block_size` along the last dimension.
//   If mat_f32_ptr == nullptr: Sylvester H_{block_size} (block_size must be a power of 2).
//   If mat_f32_ptr != nullptr: arbitrary dense [block_size, block_size] matrix (or its transpose).
struct BlockHadamardDesc {
    const void* x_ptr;
    void* out_ptr;            // May alias x_ptr when in_place == true
    const float* mat_f32_ptr; // Nullable: nullptr => Sylvester H_{block_size}
    const void* mat_native_ptr;// Nullable: same dtype as x when mat_f32_ptr != nullptr
    int64_t num_blocks;       // Total independent blocks = rows * (dim / block_size)
    int64_t rows;
    int64_t dim;              // Divisible by block_size
    int64_t x_row_stride;
    int64_t out_row_stride;
    int32_t block_size;       // e.g. 8, 16, 32, 64, 128, 256
    float scale;
    DType dtype;
    bool transpose;
    bool in_place;
};

// Fused Prologue -> Sylvester Power-of-2 Hadamard -> Optional Quantization Epilogue.
//   Prologue (applied in order before Hadamard):
//     1. If perm_ptr != nullptr:  v[i] = x[r, perm[i]] (gather permutation, int32 indices in [0, dim))
//     2. If gate_ptr != nullptr:  v[i] = silu(gate[r, i]) * v[i]   (SwiGLU, silu(g) = g / (1 + exp(-g)))
//     3. If signs_ptr != nullptr: v[i] = signs[i] * v[i]           (Rademacher int8 in {-1, +1})
//   Core:
//     h = scale * (H_{dim} @ v)   (dim is a power of 2)
//   Epilogue (determined by quant_mode):
//     NONE:     out[r, i] = cast<dtype>(h[i])
//     FP8_E4M3: per-row (or per-group) absmax scale = max(|h|) / 448.0f (min 1e-12f);
//               out = clamp(h / scale, -448, 448) as float8_e4m3fn; scales = float32
//     MXFP4:    group_size = 32; per-group E8M0 power-of-2 scale = 2^ceil(log2(max(|h|)/6.0f)) (0 if amax==0);
//               quantize each value to nearest E2M1 FP4 nibble {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6};
//               pack 2 nibbles per uint8 (low nibble = even index, high nibble = odd index);
//               scales stored as uint8 E8M0 biased exponent (exp + 127, or 0 for zero group).
//     NVFP4:    group_size = 16; per-group FP8 E4M3 scale = cast_e4m3(max(|h|) / 6.0f) (min 1e-6f);
//               quantize to nearest E2M1 FP4 nibble using the rounded E4M3 scale; pack 2 nibbles/uint8.
struct FusedHadamardDesc {
    const void* x_ptr;
    const void* gate_ptr;     // Nullable: SwiGLU gate tensor (same shape & dtype as x)
    const int8_t* signs_ptr;  // Nullable: [dim] Rademacher signs in {-1, +1}
    const int32_t* perm_ptr;  // Nullable: [dim] gather permutation indices
    void* out_ptr;            // Output tensor (dtype or fp8 or packed uint8)
    void* scales_ptr;         // Nullable when quant_mode == NONE
    int64_t rows;
    int64_t dim;              // Power of two
    int64_t x_row_stride;
    int64_t gate_row_stride;
    int64_t out_row_stride;   // In output elements (or bytes for packed FP4: dim/2)
    float scale;
    DType dtype;              // Input dtype (FP32 / FP16 / BF16)
    QuantMode quant_mode;
    int32_t group_size;       // 32 for MXFP4, 16 for NVFP4, dim (or group) for FP8
    // Quantization scaling & layout fields (default-initialized):
    ScaleMode scale_mode = ScaleMode::FP32_EXACT;
    ScaleLayout scale_layout = ScaleLayout::ROW_MAJOR;
    float global_scale = 1.0f;
};

// DeepSeek-V3 / DeepGEMM / vLLM-compatible Residual-Add + RMSNorm -> Optional Block Sylvester Hadamard
// -> Grouped FP8 E4M3FN / MXFP4 (OCP v1.1 & cuDNN) / NVFP4 (global scale & Four Over Six) producer.
//   Pipeline per row r in [0, rows), col j in [0, dim):
//     1. If residual_ptr != nullptr: h[j] = x[r, j] + residual[r, j];
//        residual_out[r, j] = cast<dtype>(h[j])  (preserves unrotated residual stream)
//     2. If norm_weight_ptr != nullptr:
//        inv_rms = rsqrt(mean_j(h[j]^2) + eps); h[j] = h[j] * inv_rms * norm_weight[j]
//     3. If signs_ptr != nullptr: h[j] *= signs[j]
//     4. If hadamard_block_size > 0: apply orthonormal Sylvester H_b (scaled by 1/sqrt(b))
//        on each contiguous block of size b = hadamard_block_size along dim.
//     5. Quantize each contiguous group of size group_size into out_ptr & scales_ptr
//        honoring quant_mode, scale_mode, and scale_layout.
struct RmsNormHadamardQuantDesc {
    const void* x_ptr;
    const void* residual_ptr;          // Nullable
    void* residual_out_ptr;            // Required when residual_ptr != nullptr (may alias residual_ptr)
    const void* norm_weight_ptr;       // Nullable: [dim] gamma in norm_weight_dtype
    const int8_t* signs_ptr;           // Nullable: [dim] Rademacher {-1, +1}
    void* out_ptr;                     // [rows, dim] fp8_e4m3fn or [rows, dim/2] uint8 packed E2M1
    void* scales_ptr;                  // Scales buffer laid out per scale_layout
    int64_t rows;                      // M
    int64_t dim;                       // K (divisible by group_size and by hadamard_block_size if > 0)
    int64_t x_row_stride;
    int64_t residual_row_stride;
    int64_t residual_out_row_stride;
    int64_t out_row_stride;            // In elements (FP8) or bytes (packed FP4: >= dim/2)
    int64_t scale_stride;              // Row stride (num_groups) for ROW_MAJOR; aligned_M = round_up(M, 4) for MN_MAJOR / UE8M0_PACKED
    int32_t hadamard_block_size;       // 0 (none) or power-of-2 in {16, 32, 64, 128}
    int32_t group_size;                // FP8: 32, 64, or 128; MXFP4: 32; NVFP4: 16
    float eps;                         // RMSNorm epsilon (default 1e-6)
    float global_scale;                // NVFP4 supplied global dequant scale g (default 1.0f; reconstruct = g * b * q)
    DType dtype;                       // x / residual dtype
    DType norm_weight_dtype;           // norm_weight dtype
    QuantMode quant_mode;              // FP8_E4M3 | MXFP4 | NVFP4
    ScaleMode scale_mode;
    ScaleLayout scale_layout;
};

// Operator 6: Single-pass RoPE (NeoX split-half or Interleaved) + Block-Hadamard
// (head_dim in {64, 128, 256}) -> Optional FP8 / MXFP4 / NVFP4 for Attention Q/K & KV-cache.
//   Forward  (inverse_rope == false): y = scale * H_{head_dim} @ (RoPE(cos, +sin) @ x)
//   Backward (inverse_rope == true):  y = RoPE(cos, -sin) @ (scale * H_{head_dim} @ x)
//     (exact mathematical adjoint & orthogonal inverse when scale = 1/sqrt(head_dim)).
struct RopeHadamardDesc {
    const void* x_ptr;             // [rows, num_heads, head_dim] (BF16 / FP16 / FP32)
    const void* cos_ptr;           // [rows, head_dim/2] (or [1, head_dim/2] when cos_row_stride == 0)
    const void* sin_ptr;           // [rows, head_dim/2] (or [1, head_dim/2] when cos_row_stride == 0)
    void* out_ptr;                 // [rows, num_heads, head_dim] or packed FP4 [..., head_dim/2]
    void* scales_ptr;              // Nullable when quant_mode == NONE
    int64_t rows;                  // Total tokens (B * S)
    int32_t num_heads;
    int32_t head_dim;              // 64, 128, or 256 (any pow2 in [16, 256] in fallback)
    int64_t x_row_stride;          // Elements per token row (contiguous: num_heads * head_dim)
    int64_t out_row_stride;        // Output elements (or bytes for packed FP4) per token row
    int64_t cos_row_stride;        // Elements per token row in cos/sin (0 for broadcast, or head_dim/2)
    int64_t scale_stride;          // Row stride in scale elements (num_groups_per_head for ROW_MAJOR)
    float scale;                   // Orthonormal 1/sqrt(head_dim)
    float global_scale;            // NVFP4 global dequant scale
    DType dtype;                   // x dtype (FP32 / FP16 / BF16)
    DType rope_dtype;              // cos/sin dtype (FP32 / FP16 / BF16)
    QuantMode quant_mode;          // NONE | FP8_E4M3 | MXFP4 | NVFP4
    ScaleMode scale_mode;
    ScaleLayout scale_layout;      // ROW_MAJOR | BLACKWELL_SWIZZLED_128x4
    int32_t group_size;            // FP8: 32/64/128/head_dim; MXFP4: 32; NVFP4: 16
    bool interleaved;              // false = NeoX/Llama split-half; true = GPT-J/DeepSeek interleaved
    bool inverse_rope;             // false = H_D(RoPE(x)); true = RoPE^{-1}(H_D(x))
};

// Operator 7: Single-pass MoE Token-Grouped Gather + Optional SwiGLU + Optional Router Weight
// + Optional Rademacher Signs + Sylvester Hadamard (Block H_{16/32/64/128} or Full-Row H_{dim})
// -> Optional FP8 / MXFP4 / NVFP4 across ROW_MAJOR, DEEPGEMM_MN_MAJOR, DEEPGEMM_UE8M0_PACKED,
// and BLACKWELL_SWIZZLED_128x4.
struct MoeFusedHadamardDesc {
    const void* gate_ptr;          // [num_tokens, dim] source tokens (or [num_routed, dim] if token_indices == nullptr)
    const void* up_ptr;            // Nullable: [num_tokens, dim] SwiGLU up tensor (nullptr => no SwiGLU)
    const int32_t* token_indices;  // Nullable: [num_routed] gather index into source tokens
    const float* router_weights;   // Nullable: [num_routed] scalar multiplier per routed token
    const int8_t* signs_ptr;       // Nullable: [dim] Rademacher signs in {-1, +1}
    void* out_ptr;                 // [num_routed, dim] or packed FP4 [num_routed, dim/2]
    void* scales_ptr;              // Nullable when quant_mode == NONE
    int64_t num_routed;            // M_routed
    int64_t dim;                   // Power of 2 (when block==0) or multiple of hadamard_block_size
    int64_t gate_row_stride;       // Elements per source row in gate_ptr
    int64_t up_row_stride;         // Elements per source row in up_ptr
    int64_t out_row_stride;        // Elements (or bytes for FP4) per output row
    int64_t scale_stride;          // num_groups for ROW_MAJOR; aligned_M for DEEPGEMM_MN_MAJOR / UE8M0_PACKED
    int32_t hadamard_block_size;   // 0 => full-row Sylvester H_dim; or 16/32/64/128 block Sylvester
    int32_t group_size;            // FP8: 32/64/128/dim; MXFP4: 32; NVFP4: 16
    float scale;                   // Orthonormal 1/sqrt(block_or_dim)
    float global_scale;            // NVFP4 global dequant scale
    DType dtype;                   // Input dtype (FP32 / FP16 / BF16)
    QuantMode quant_mode;          // NONE | FP8_E4M3 | MXFP4 | NVFP4
    ScaleMode scale_mode;
    ScaleLayout scale_layout;      // ROW_MAJOR | DEEPGEMM_MN_MAJOR | DEEPGEMM_UE8M0_PACKED | BLACKWELL_SWIZZLED_128x4
};

// Multi-arch runtime dispatch entry points implemented under cpp/flash_hadamard/kernels/.
// Must return non-zero cudaError_t (or throw std::runtime_error) on unsupported configuration.
cudaError_t launch_hadamard_pow2(const HadamardPow2Desc& desc, cudaStream_t stream);
cudaError_t launch_hadamard_kron(const HadamardKronDesc& desc, cudaStream_t stream);
cudaError_t launch_block_hadamard(const BlockHadamardDesc& desc, cudaStream_t stream);
cudaError_t launch_fused_hadamard(const FusedHadamardDesc& desc, cudaStream_t stream);
cudaError_t launch_rmsnorm_hadamard_quant(const RmsNormHadamardQuantDesc& desc, cudaStream_t stream);
cudaError_t launch_rope_hadamard(const RopeHadamardDesc& desc, cudaStream_t stream);
cudaError_t launch_moe_fused_hadamard(const MoeFusedHadamardDesc& desc, cudaStream_t stream);

// Runtime architecture introspection (zero GPU sync; cached per device ordinal).
// Pass device < 0 to query the current CUDA device.
const char* active_arch_name(int device = -1);
const char* compiled_archs();

}  // namespace fhad
