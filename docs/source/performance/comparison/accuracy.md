# Autograd and Accuracy

## Non-power-of-two sizes and autograd

HadaCore does not support dimensions that are not powers of two. Models such as Llama-3 8B and 70B, Qwen-2.5, Mistral and DeepSeek have MLP widths of the form `12N`, `20N`, `28N` or `40N`, so this section compares flash-hadamard with Dao-AILab fast-hadamard-transform only.

Speedup of flash-hadamard in BF16 on the datacenter GPUs:

| GPU | `12N` (12288) | `20N` (20480) | `28N` (14336 / 28672) | `40N` (40960) | Geometric mean |
|---|---:|---:|---:|---:|---:|
| A100 SXM4 | 1.60× | 2.65× | 2.47× / 2.70× | 3.51× | 2.17× |
| H100 SXM5 | 1.47× | 1.75× | 2.33× / 2.31× | 4.02× | 1.98× |
| GH200 480GB | 1.68× | 1.98× | 2.62× / 2.64× | 4.54× | 2.20× |
| B200 192GB | 2.57× | 3.06× | 4.30× / 4.23× | 7.04× | 3.26× |

The adjoint check reports $\frac{|\langle H x, \mathrm{d}y \rangle - \langle x, \nabla_x \rangle|}{|\langle H x, \mathrm{d}y \rangle|}$ in FP32:

| Outer Factor | Dimension | Is $H_q$ Symmetric? | `flash-hadamard` Adjoint Error | Dao-AILab `fast-hadamard-transform` Adjoint Error |
|---|---:|:---:|---:|---:|
| 12N (`H12`) | 768 | Yes | 9.50e-07 (PASS) | 9.50e-07 (PASS) |
| 20N (`H20`) | 1280 | No ($H_{20}^T \neq H_{20}$) | 2.06e-06 (PASS) | 4.7850 (FAIL) |
| 28N (`H28`) | 1792 | No ($H_{28}^T \neq H_{28}$) | 1.20e-07 (PASS) | 3.1128 (FAIL) |
| 40N (`H40`) | 2560 | No ($H_{40}^T \neq H_{40}$) | 1.90e-07 (PASS) | 1.4453 (FAIL) |

The backward pass of fast-hadamard-transform applies $H_q$ instead of $H_q^T$, which gives wrong gradients for `20N`, `28N` and `40N`. flash-hadamard applies the transpose in the backward pass.

## Numerical accuracy

Measured on H100 SXM5 80GB against an FP64 reference with the same $1/\sqrt{N}$ scaling (`x ~ N(0, 1)`):

| Dtype | Dim | `flash-hadamard` `max_abs` / `RMSE` | Meta `HadaCore` `max_abs` / `RMSE` | Dao-AILab `fast-hadamard-transform` `max_abs` / `RMSE` |
|---|---:|---:|---:|---:|
| `fp16` | 16 | 0.000977 / 0.000216 | 0.000977 / 0.000216 | 0.000977 / 0.000216 |
| `fp16` | 256 | 0.001531 / 0.000294 | 0.001485 / 0.000296 | 0.001485 / 0.000208 |
| `fp16` | 4096 | 0.001930 / 0.000360 | 0.002072 / 0.000360 | 0.001746 / 0.000207 |
| `fp16` | 32768 | 0.002370 / 0.000359 | 0.002721 / 0.000428 | 0.001877 / 0.000208 |
| `bf16` | 16 | 0.007690 / 0.001689 | 0.007690 / 0.001689 | 0.007690 / 0.001689 |
| `bf16` | 256 | 0.011799 / 0.002366 | 0.012363 / 0.002328 | 0.007786 / 0.001654 |
| `bf16` | 4096 | 0.016892 / 0.002873 | 0.015751 / 0.002881 | 0.013162 / 0.001663 |
| `bf16` | 32768 | 0.016951 / 0.002876 | 0.026367 / 0.003328 | 0.015331 / 0.001663 |

fast-hadamard-transform accumulates in FP32 through every stage and has the lowest RMSE, about one rounding step. Both Tensor Core implementations round between passes. flash-hadamard accumulates in FP32 inside each pass, while HadaCore accumulates FP16 inputs in FP16 and needs more passes at 32K. As a result, the maximum error of flash-hadamard is 36% lower than HadaCore's for BF16 at 32K (0.0170 against 0.0264) and 13% lower for FP16 at 32K (0.00237 against 0.00272).

![Error against the FP64 reference](../../_static/charts/3way_fp64_accuracy.svg)
