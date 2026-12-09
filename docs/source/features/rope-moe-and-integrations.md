# RoPE, MoE and Integrations

This page covers the two operators for serving, `rope_hadamard_transform` and `moe_swiglu_hadamard_quant`, the bridges in `flash_hadamard.integrations` to `F.scaled_mm` in PyTorch 2.15, vLLM and SGLang, and offline rotation of checkpoints with `flash_hadamard.quantization.rotate`.

## RoPE with a block transform

`rope_hadamard_transform` applies rotary position embeddings, in the split-half form of NeoX and Llama or the interleaved form of GPT-J and DeepSeek, followed by an orthonormal transform per head ($H_{64}$, $H_{128}$ or $H_{256}$). It can quantize the result for the KV cache to FP8, MXFP4 or NVFP4 in the same pass, and uses no shared memory.

$$
\text{Forward: } y = s \cdot H_D \big(\text{RoPE}(\cos, +\sin)\, x\big) \qquad
\text{Adjoint: } y = \text{RoPE}(\cos, -\sin)\big(s \cdot H_D\, x\big)
$$

Because $H_D^T = H_D$ and $\text{RoPE}(\cos, \sin)^T = \text{RoPE}(\cos, -\sin)$, `inverse_rope=True` always computes the exact adjoint (transpose) for any `scale`, so `.backward()` uses it in one kernel launch. Since the unnormalized Sylvester matrix satisfies $H_D^2 = D \cdot I$, applying `inverse_rope=True` after the forward pass yields $(s_{\text{fwd}} \cdot s_{\text{inv}} \cdot D)\, x$: it is the **exact inverse** whenever $s_{\text{fwd}} \cdot s_{\text{inv}} = 1 / D$ — in particular with the default orthonormal `scale=None` ($s = 1 / \sqrt{D}$), or by passing `scale=1.0 / (D * s_fwd)` when using a custom forward scale.

```python
import torch
import flash_hadamard as fh

B, S, H, D = 2, 1024, 32, 128
q = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
angles = torch.randn(B, S, D // 2, device="cuda", dtype=torch.float32)
cos, sin = torch.cos(angles), torch.sin(angles)

# 1. Attention Q (unquantized BF16, exact single-kernel autograd + torch.compile safe)
q_rot = fh.rope_hadamard_transform(q, cos, sin, interleaved=False)

# 2. KV-Cache K (single-pass RoPE + H_128 -> MXFP4 + Blackwell 128x4 swizzled scales)
k_fp4, k_scales = fh.rope_hadamard_transform(
    q.detach(),
    cos,
    sin,
    interleaved=True,               # DeepSeek / GPT-J interleaved RoPE
    quant="mxfp4",
    scale_mode="ocp_mx_v1_1",
    scale_layout="blackwell_swizzled_128x4",
)
```

- `cos` and `sin` have shape `[..., D // 2]`, or the doubled `[..., D]` that HuggingFace models produce, which is sliced.
- The input can be `bfloat16`, `float16` or `float32`, and `cos` and `sin` can have a different dtype from the input.
- `quant` is `None`, `"fp8_e4m3"`, `"mxfp4"` or `"nvfp4"`, and `scale_layout` is `"row_major"` or `"blackwell_swizzled_128x4"`.

## MoE gather with SwiGLU

In the token-grouped MLP layers of mixture-of-experts models (DeepSeek-V3 and R1, Mixtral, Qwen-MoE), `moe_swiglu_hadamard_quant` replaces up to 5 passes over memory with one kernel. Every step except the transform is optional:

1. Gather the token rows: `src = token_indices[r]`.
2. `SiLU(gate[src]) * up[src]`; pass `up=None` for layers without a gate.
3. Multiply by the per-token `router_weights[r]`.
4. Apply random signs, `signs ∈ {-1, +1}^K`.
5. Transform: blocks of `hadamard_block_size ∈ {16, 32, 64, 128, 256}`, or the full row up to `dim=8192` with `hadamard_block_size=0`.
6. Quantize to FP8, MXFP4 or NVFP4, with scales in the `row_major`, `deepgemm_mn_major`, `deepgemm_ue8m0_packed` or `blackwell_swizzled_128x4` layout.

```python
import torch
import flash_hadamard as fh

gate = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
up = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
token_indices = torch.randint(0, 4096, (8192,), device="cuda", dtype=torch.int32)
router_weights = torch.rand(8192, device="cuda", dtype=torch.float32)

# Single-pass MoE Gather + SwiGLU + RouterWeight + Block-H128 -> DeepGEMM MN-major FP8
q_fp8, scales_mn = fh.moe_swiglu_hadamard_quant(
    gate,
    up,
    token_indices=token_indices,
    router_weights=router_weights,
    hadamard_block_size=128,
    quant="fp8_e4m3",
    group_size=128,
    scale_layout="deepgemm_mn_major",
)
```

## `F.scaled_mm`, vLLM and SGLang

`flash_hadamard.integrations` passes the output of `rmsnorm_hadamard_fp8(..., scale_layout="deepgemm_mn_major")` to `torch.nn.functional.scaled_mm` in PyTorch 2.15 without copying, with `F.ScalingType.BlockWise1x128` for activations and `F.ScalingType.BlockWise128x128` for weights. Decode shapes with `M % 4 != 0` work as well, because the scale buffer already has DeepGEMM's 16-byte alignment.

```python
import torch
from flash_hadamard.integrations import (
    quantize_weight_fp8_block128,
    deepgemm_fp8_linear,
    RotatedDeepSeekBlock,
    verify_blackwell_swizzle_32_4_4,
    vllm_mxfp4_hadamard32,
    vllm_fused_add_rms_norm_fp8,
    sglang_per_token_group_quant_fp8,
)

# 1. Offline rotate & 128x128 FP8 quantize a weight [N, K]
w_fp8_t, scales_b_t = quantize_weight_fp8_block128(weight, hadamard_block_size=128)

# 2. Residual + RMSNorm + H128 -> DeepGEMM MN-major FP8 -> F.scaled_mm(BlockWise1x128), without copies
y, residual_out = deepgemm_fp8_linear(
    x, w_fp8_t, scales_b_t, residual=residual, norm_weight=gamma, hadamard_block_size=128
)

# 3. Full Rotated DeepSeek-V3 / Llama MLP block (on GH200: 2.02x faster than BF16, cos > 0.9985)
block = RotatedDeepSeekBlock(hidden_size=7168, intermediate_size=2048, device="cuda")
out, res_out = block(x, residual)
```

### MXFP4 and NVFP4 on Blackwell

On B200 and B300, `blackwell_mxfp4_linear` (`BlockWise1x32`) and `blackwell_nvfp4_linear` (`[BlockWise1x16, TensorWise]`) pass the packed FP4 output as a `.view(torch.float4_e2m1fn_x2)` and the 128x4 scales (`float8_e8m0fnu` or `float8_e4m3fn`) to `F.scaled_mm(..., swizzle_a=F.SwizzleType.SWIZZLE_32_4_4)`, again without copying. On Hopper the same functions run an exact dequantized reference instead:

```python
from flash_hadamard.integrations import (
    quantize_weight_mxfp4_swizzled,
    blackwell_mxfp4_linear,
    quantize_weight_nvfp4_swizzled,
    blackwell_nvfp4_linear,
)

w_mx, sb_mx = quantize_weight_mxfp4_swizzled(weight, hadamard_block_size=32)
y_mx = blackwell_mxfp4_linear(x, w_mx, sb_mx, hadamard_block_size=32)

w_nv, sb_nv, gs = quantize_weight_nvfp4_swizzled(weight, hadamard_block_size=16, global_scale=0.5)
y_nv = blackwell_nvfp4_linear(x, w_nv, sb_nv, global_scale_a=0.5, global_scale_b=gs)
```

## Offline checkpoint rotation

`flash_hadamard.quantization` rotates weights offline on the GPU. The rotation leaves the layer output unchanged, $(X \operatorname{diag}(s) Q^T)(W \operatorname{diag}(s) Q^T)^T = X W^T$, for the symmetric Sylvester matrices and for the non-symmetric catalogs (`dao`, `quarot`, `quip`, `compressed_tensors`):

```python
from flash_hadamard.quantization import (
    rotate_weight,
    rotate_glu_mlp_pair,
    rotate_safetensors_checkpoint,
)

# Rotate a single weight along input or output axis
w_in_rot = rotate_weight(w, axis="in", catalog="dao", factor=20, signs=signs)
w_out_rot = rotate_weight(w_prev, axis="out", catalog="dao", factor=20, signs=signs)

# Stream an entire safetensors checkpoint on GPU with Frobenius orthogonality verification
report = rotate_safetensors_checkpoint(
    "model.safetensors",
    "model_rotated.safetensors",
    rules={
        "*gate_proj.weight": {"axis": "in", "block_size": 128},
        "*up_proj.weight":   {"axis": "in", "block_size": 128},
        "*down_proj.weight": {"axis": "in", "catalog": "sylvester"},
    },
    verify=True,
)
```
