const a=`<HomeHero>

# flash-hadamard Documentation

</HomeHero>

flash-hadamard is a CUDA library of Hadamard transforms for LLM inference. Each operator rotates activations with a Hadamard matrix and fuses the work around it into the same kernel: residual add, RMSNorm, SwiGLU, RoPE, MoE token gather, and quantization to FP8, MXFP4 or NVFP4. It ships as a PyTorch extension and as a standalone C++20 / CUDA library under the Apache-2.0 license.

## Architecture

<ArchitectureDiagram />

Inference stacks call the Python API, directly or through the wrappers in \`flash_hadamard.integrations\`. From there a call takes one of two paths. Plain inference calls go straight to the C++ entry points, which keeps single-token decode cheap. Calls under \`torch.compile\` or with autograd go through registered PyTorch custom ops, so graphs compile without breaks and the backward pass applies the exact transpose $H_q^T$. Both paths, and standalone C++ applications, share one descriptor ABI. At launch it picks the kernel backend that matches the GPU, and falls back to a portable implementation on any other CUDA GPU.

## Operators

| Function | Fused into one kernel | Output |
|---|---|---|
| \`hadamard_transform\` | Full-row Sylvester transform, or a Kronecker product $H_q \\otimes H_{2^r}$ with a catalog matrix | Input dtype |
| \`block_hadamard_transform\` | Block-diagonal transform with a Sylvester or custom matrix | Input dtype |
| \`fused_hadamard_transform\` | Permute, SwiGLU, random signs, full-row transform, quantization | Input dtype, FP8, MXFP4, NVFP4 |
| \`rmsnorm_hadamard_quant\` | Residual add, RMSNorm, random signs, block transform, quantization | FP8, MXFP4, NVFP4 |
| \`rope_hadamard_transform\` | RoPE (NeoX or interleaved), head-wise transform, quantization | Input dtype, FP8, MXFP4, NVFP4 |
| \`moe_swiglu_hadamard_quant\` | Token gather, SwiGLU, router weights, random signs, transform, quantization | Input dtype, FP8, MXFP4, NVFP4 |

\`swiglu_hadamard_transform\` and \`rmsnorm_hadamard_fp8\` are presets of the fused and RMSNorm operators. The [operator reference](reference/python/operators.md) lists every argument.

## Quantization formats

| Format | Element | Block scale | Consumed by |
|---|---|---|---|
| FP8 | E4M3 | FP32 or UE8M0, per 32, 64 or 128 values | DeepGEMM, vLLM, SGLang, \`F.scaled_mm\` |
| MXFP4 | E2M1 | UE8M0 per 32 values, OCP MX or cuDNN rounding | vLLM, Blackwell \`F.scaled_mm\` |
| NVFP4 | E2M1 | E4M3 per 16 values, plus an FP32 global scale | Blackwell \`F.scaled_mm\` |

Scales are written row-major, in DeepGEMM's layouts, or in the swizzled 128×4 layout that Blackwell GEMMs read directly. See [Quantization Producers](features/quantization-producers.md) for the rounding modes.

## Supported GPUs

| Architecture | Target | GPUs |
|---|---|---|
| Ampere | sm_80, sm_86 | A100, A30, RTX 3090, A40, A6000, A10 |
| Ada Lovelace | sm_89 | RTX 4090, L40S, L40, L4 |
| Hopper | sm_90a | H100, H200, GH200 |
| Blackwell | sm_100a, sm_103a | B200, GB200, B300, GB300 |
| Blackwell RTX | sm_120a | RTX 5090, RTX PRO 4000 to 6000 |
| DGX Spark | sm_121a | GB10 |

All targets build into a single wheel. Measured results for each GPU are in the Performance section.

## Documentation

<DocSections />
`;export{a as default};
