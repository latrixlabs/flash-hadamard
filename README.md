<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/brand/banner-dark.svg">
    <img alt="flash-hadamard by LatrixLabs" src="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/brand/banner-light.svg" width="100%" align="top">
  </picture>
</p>

<p align="center">
  <a href="https://docs.latrixlabs.com/flash-hadamard/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/button-documentation-dark.svg"><img alt="Documentation" src="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/button-documentation-light.svg" height="44" align="top"></picture></a><a
     href="https://docs.latrixlabs.com/flash-hadamard/quick-start-guide"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/button-quick-start-dark.svg"><img alt="Quick Start" src="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/button-quick-start-light.svg" height="44" align="top"></picture></a><a
     href="https://docs.latrixlabs.com/flash-hadamard/performance/three-way-comparison"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/button-benchmarks-dark.svg"><img alt="Benchmarks" src="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/button-benchmarks-light.svg" height="44" align="top"></picture></a><a
     href="https://github.com/latrixlabs/flash-hadamard/blob/main/CHANGELOG.md"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/button-changelog-dark.svg"><img alt="Changelog" src="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/button-changelog-light.svg" height="44" align="top"></picture></a>
</p>

flash-hadamard is a CUDA library of Hadamard transforms for LLM inference. Each operator rotates activations with a Hadamard matrix and fuses the work around it into the same kernel: residual add, RMSNorm, SwiGLU, RoPE, MoE token gather, and quantization to FP8, MXFP4 or NVFP4. It ships as a PyTorch extension and as a standalone C++20 / CUDA library under the Apache-2.0 license.

## Performance

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/comparison-dark.svg">
    <img alt="Full-row transform throughput of flash-hadamard, Meta HadaCore and Dao-AILab fast-hadamard-transform on A100, H100 and B200" src="https://raw.githubusercontent.com/latrixlabs/flash-hadamard/main/docs/source/_static/readme/comparison-light.svg" width="100%" align="top">
  </picture>
</p>

Each panel shows how fast a library transforms a BF16 tensor that is not in cache (256 MiB, or 512 MiB on the B200), next to a plain copy of the same tensor. The table gives the geometric mean speedup of flash-hadamard across FP16 and BF16 inputs at dimensions 16 to 32768.

| GPU | vs. [Meta HadaCore](https://github.com/meta-pytorch/applied-ai) | vs. [Dao-AILab fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform) |
|---|---:|---:|
| A100 SXM4 80GB | 1.07× | 2.32× |
| H100 SXM5 80GB | 1.05× | 2.67× |
| B200 192GB | 1.75× | 5.14× |

All three libraries are compiled natively for each GPU and timed in interleaved trials. The documentation has the [methodology](https://docs.latrixlabs.com/flash-hadamard/performance/comparison/methodology), the [results for all eight GPUs](https://docs.latrixlabs.com/flash-hadamard/performance/comparison/results) (including decode latency and the cases where another library is faster), and our [Blackwell rival benchmarks & Qwen4-35B-A3B case study](https://docs.latrixlabs.com/flash-hadamard/performance/qwen4-35b-a3b) comparing against NVIDIA TransformerEngine 2.21 and FlashInfer 0.7.6 on GB200 and RTX 5090. The raw measurements are in [`benchmarks/fair_3way`](https://github.com/latrixlabs/flash-hadamard/tree/main/benchmarks/fair_3way) and [`benchmarks/qwen4_35b_a3b`](https://github.com/latrixlabs/flash-hadamard/tree/main/benchmarks/qwen4_35b_a3b).

## Supported GPUs

| Generation | GPUs |
|---|---|
| Ampere | A100, A30, A40, A10, RTX A6000, RTX 3090 |
| Ada Lovelace | L40S, L40, L4, RTX 4090 |
| Hopper | H100, H200, GH200 |
| Blackwell | B200, GB200, B300, GB300, RTX PRO 4000 to 6000, RTX 5090, DGX Spark |

One wheel covers all of them and picks the kernels for the GPU it runs on. Other CUDA GPUs use a portable fallback.

## Installation

```bash
pip install --no-build-isolation flash-hadamard
```

Downloads a prebuilt wheel matching your Python, PyTorch, and CUDA versions from [GitHub Releases](https://github.com/latrixlabs/flash-hadamard/releases/tag/v0.5.1) when available, and falls back to building from source otherwise.

You can also install a prebuilt wheel directly from [GitHub Releases (`v0.5.1`)](https://github.com/latrixlabs/flash-hadamard/releases/tag/v0.5.1) without needing a local CUDA Toolkit (`nvcc` / `CUDA_HOME`), for example on Linux `x86_64` with Python 3.12, PyTorch 2.12, and CUDA 13:

```bash
pip install https://github.com/latrixlabs/flash-hadamard/releases/download/v0.5.1/flash_hadamard-0.5.1%2Bcu13torch2.12cxx11abitrue-cp312-cp312-linux_x86_64.whl
```

Set `FLASH_HADAMARD_FORCE_BUILD=1` to build from source unconditionally. Requires Linux, Python 3.10 or later, and a CUDA build of PyTorch 2.4 or later. See [Build & Installation](https://docs.latrixlabs.com/flash-hadamard/installation/build-from-source) for the full wheel matrix, source builds, and the standalone C++ library.

## Usage

```python
import torch
import flash_hadamard as fh

# Orthonormal transform along the last dimension
x = torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16)
y = fh.hadamard_transform(x)

# Widths that are not a power of two: 14336 = 28 x 512, with the 28 x 28 factor from a catalog
w = torch.randn(16, 14336, device="cuda", dtype=torch.bfloat16)
z = fh.hadamard_transform(w, catalog="quarot", factor=28)

# Residual add, RMSNorm, a block transform and FP8 quantization in one kernel
h = torch.randn(4096, 7168, device="cuda", dtype=torch.bfloat16)
residual = torch.randn_like(h)
q, scales, residual = fh.rmsnorm_hadamard_quant(
    h, residual=residual, hadamard_block_size=128, quant="fp8_e4m3"
)
```

The [Quick Start](https://docs.latrixlabs.com/flash-hadamard/quick-start-guide) walks through these with their output, and [`examples/`](https://github.com/latrixlabs/flash-hadamard/tree/main/examples) has seven runnable scripts.

## Operators

| Function | Fused into one kernel | Output |
|---|---|---|
| `hadamard_transform` | Full-row Sylvester transform, or a Kronecker product with a catalog matrix | Input dtype |
| `block_hadamard_transform` | Block-diagonal transform with a Sylvester or custom matrix | Input dtype |
| `fused_hadamard_transform` | Permute, SwiGLU, random signs, full-row transform, quantization | Input dtype, FP8, MXFP4, NVFP4 |
| `rmsnorm_hadamard_quant` | Residual add, RMSNorm, random signs, block transform, quantization | FP8, MXFP4, NVFP4 |
| `rope_hadamard_transform` | RoPE (NeoX or interleaved), head-wise transform, quantization | Input dtype, FP8, MXFP4, NVFP4 |
| `moe_swiglu_hadamard_quant` | Token gather, SwiGLU, router weights, random signs, transform, quantization | Input dtype, FP8, MXFP4, NVFP4 |

The [operator reference](https://docs.latrixlabs.com/flash-hadamard/reference/python/operators) lists every argument.

## Citation

```bibtex
@software{kultur2026flashhadamard,
  author  = {K{\"u}lt{\"u}r, Hamza Yi{\u{g}}it and Sat{\i}lm{\i}{\c{s}}, Talha},
  title   = {flash-hadamard: Hadamard transforms with fused quantization for LLM inference},
  year    = {2026},
  version = {0.5.1},
  url     = {https://github.com/latrixlabs/flash-hadamard}
}
```

## Acknowledgements

- [fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform) by Dao-AILab, whose interface `flash_hadamard.compat` follows.
- [HadaCore](https://arxiv.org/abs/2412.08832) by Agarwal et al., which moved the transform onto Tensor Cores.
- [QuaRot](https://arxiv.org/abs/2404.00456), [QuIP#](https://arxiv.org/abs/2402.04396) and [compressed-tensors](https://github.com/vllm-project/compressed-tensors), whose matrices make up the catalogs, and N. J. A. Sloane's [Library of Hadamard Matrices](https://neilsloane.com/hadamard/), where those matrices come from.
- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), the [OCP Microscaling Formats specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) and [Four Over Six](https://arxiv.org/abs/2512.02010), which define the quantized formats and scale layouts the operators write.

## License

[Apache License 2.0](https://github.com/latrixlabs/flash-hadamard/blob/main/LICENSE)
