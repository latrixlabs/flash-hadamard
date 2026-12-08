const a=`# Quick Start

This guide installs flash-hadamard, checks that it found your GPU, and walks through the three things most users need: a plain transform, a transform for a layer width that is not a power of two, and a transform that quantizes its output in the same pass.

## Prerequisites

- An NVIDIA GPU from the Ampere generation or newer. See [Supported GPUs](index.md#supported-gpus).
- Linux, Python 3.10 or later, and a CUDA build of PyTorch 2.4 or later.
- For building from source only: CUDA Toolkit 12.2 or later (Hopper needs 12.4, Blackwell needs 12.8) and GCC 11 or later. Prebuilt wheels do not require a local CUDA Toolkit.

## Install

Install from PyPI (downloads a matching prebuilt wheel from [GitHub Releases](https://github.com/latrixlabs/flash-hadamard/releases/tag/v0.5.0) when available, or builds from source otherwise):

\`\`\`bash
pip install --no-build-isolation flash-hadamard
\`\`\`

Or install a matching prebuilt wheel directly from [GitHub Releases (\`v0.5.0\`)](https://github.com/latrixlabs/flash-hadamard/releases/tag/v0.5.0), for example on Linux \`x86_64\` with Python 3.12, PyTorch 2.12, and CUDA 13:

\`\`\`bash
pip install https://github.com/latrixlabs/flash-hadamard/releases/download/v0.5.0/flash_hadamard-0.5.0%2Bcu13torch2.12cxx11abitrue-cp312-cp312-linux_x86_64.whl
\`\`\`

To build from a local source checkout instead:

\`\`\`bash
git clone https://github.com/latrixlabs/flash-hadamard.git flash-hadamard
cd flash-hadamard
FLASH_HADAMARD_FORCE_BUILD=1 pip install --no-build-isolation --no-deps -e .
\`\`\`

The source build detects the GPUs in the machine and compiles kernels for their architecture only. See [Build & Installation](installation/build-from-source.md) for the full prebuilt wheel matrix, multi-architecture builds, and the standalone C++ library.

## Verify the installation

\`\`\`python
import flash_hadamard as fh

print(fh.__version__, fh.active_backend(), fh.compiled_archs())
\`\`\`

\`\`\`text
0.5.0 sm_90a ['sm_90a', 'common']
\`\`\`

\`active_backend()\` is the kernel set selected for the current GPU, here a Hopper card. \`common\` is the portable fallback, which is always compiled in.

## Run a transform

\`hadamard_transform\` applies a Hadamard matrix along the last dimension of a CUDA tensor. The default scale is $1/\\sqrt{n}$, which makes the transform orthonormal, so applying it twice returns the input:

\`\`\`python
import torch
import flash_hadamard as fh

x = torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16)
y = fh.hadamard_transform(x)
x_rec = fh.hadamard_transform(y)

print((x_rec.float() - x.float()).abs().max().item())
\`\`\`

\`\`\`text
0.015625
\`\`\`

The difference is \`bfloat16\` rounding. The input can be \`float16\`, \`bfloat16\` or \`float32\`, and the last dimension any power of two up to 65536.

## Use a catalog matrix

Many model widths are not powers of two. Llama-3-8B has MLP width 14336, which the default transform rejects:

\`\`\`text
ValueError: dim=14336 is not a power of 2 for catalog='sylvester' (pass allow_pad=True to zero-pad)
\`\`\`

Zero-padding would break orthogonality. Instead, factor the width as $q \\cdot 2^r$ and take the $q \\times q$ factor from a catalog. Here $14336 = 28 \\cdot 512$:

\`\`\`python
x = torch.randn(16, 14336, device="cuda", dtype=torch.bfloat16, requires_grad=True)
y = fh.hadamard_transform(x, catalog="quarot", factor=28)
y.sum().backward()
\`\`\`

\`list_catalogs()\` returns the available families and the orders each one provides:

| Catalog | Orders |
|---|---|
| \`dao\` | 12, 20, 28, 40 |
| \`quarot\` | 11 orders from 12 to 172 |
| \`quip\` | 12 orders from 12 to 172 |
| \`compressed_tensors\` | 66 orders from 1 to 256 |

> [!NOTE]
> Catalog matrices are not always symmetric. The backward pass applies the transpose $H_q^T$, so gradients are exact for every catalog. See [Catalogs & Exact Autograd](features/catalogs-and-autograd.md).

## Quantize in the same pass

The producer operators normalize, rotate and quantize in one kernel, so no full-precision intermediate is written to memory. This call adds the residual, applies RMSNorm and a 128-wide block transform, and writes FP8 with one scale per 128 values:

\`\`\`python
x = torch.randn(64, 7168, device="cuda", dtype=torch.bfloat16)
residual = torch.randn_like(x)
gamma = torch.ones(7168, device="cuda", dtype=torch.bfloat16)

q, scales, residual_out = fh.rmsnorm_hadamard_fp8(x, residual=residual, norm_weight=gamma)
\`\`\`

| Output | Shape | Dtype |
|---|---|---|
| \`q\` | 64 × 7168 | \`float8_e4m3fn\` |
| \`scales\` | 64 × 56 | \`float32\` |
| \`residual_out\` | 64 × 7168 | \`bfloat16\` |

\`residual_out\` is the unrotated sum \`x + residual\`, ready for the next layer.

\`rmsnorm_hadamard_quant\` takes the same inputs and also produces the two 4-bit formats:

\`\`\`python
q, scales = fh.rmsnorm_hadamard_quant(
    x, hadamard_block_size=32, quant="mxfp4", scale_mode="ocp_mx_v1_1"
)
q, scales = fh.rmsnorm_hadamard_quant(
    x, hadamard_block_size=16, quant="nvfp4", global_scale=0.25
)
\`\`\`

| Format | \`q\` | \`scales\` |
|---|---|---|
| MXFP4 | 64 × 3584, \`uint8\` | 64 × 224, \`uint8\` |
| NVFP4 | 64 × 3584, \`uint8\` | 64 × 448, \`float8_e4m3fn\` |

Each byte of \`q\` packs two 4-bit values. [Quantization Producers](features/quantization-producers.md) covers the scale layouts and rounding modes.

## Compile

Every operator works under \`torch.compile\` without graph breaks:

\`\`\`python
@torch.compile(fullgraph=True)
def rotate(t: torch.Tensor) -> torch.Tensor:
    return fh.hadamard_transform(t) + 0.5 * fh.block_hadamard_transform(t, 32)

out = rotate(torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16))
\`\`\`

## Next steps

- [Operators](reference/python/operators.md) lists every operator and argument.
- [RoPE, MoE & Integrations](features/rope-moe-and-integrations.md) covers the RoPE and MoE operators and the wrappers for vLLM, SGLang and \`F.scaled_mm\`.
- [Migration](reference/migration-from-dao.md) shows how to move from \`fast-hadamard-transform\`.
- The \`examples/\` directory has five runnable scripts that cover the same ground in more depth.
`;export{a as default};
