# Quantization Producers

The producers combine the steps before a quantized GEMM into one kernel: the operations ahead of the transform, the Hadamard rotation, and quantization into the layout that the consumer reads. The activations pass through memory once.

## FP8 for DeepGEMM

One kernel runs the whole path from the residual stream to the FP8 input of the GEMM:

$$\text{res\_out} = \text{cast}(x + \text{residual}) \;\longrightarrow\; \text{RMSNorm}(\text{res\_out}, \gamma, \varepsilon) \;\longrightarrow\; \text{signs} \;\longrightarrow\; H_b \;\longrightarrow\; \text{FP8 E4M3FN } (1\times 128)$$

- **Residual stream.** `residual_out` receives `cast<dtype>(x + residual)` from before the normalization and the rotation, bit for bit, as vLLM's `fused_add_rms_norm` does. With `residual_in_place=True` it is written over `residual`.
- **Widths.** A block transform with `H128` lines up with DeepSeek-V3's 1×128 activation tiles and 128×128 weight tiles. It needs no padding for any width that is a multiple of 128, such as `7168`, `18432`, `5120`, `6144`, `2048`, `2560`, `3840`, `5376`, `10240`, `15360`, `21504` and `25600`.
- **Scale layouts.** The scales are written in the layout the consumer expects:

| `scale_layout` | Consumer | Shape | Strides | Storage |
|---|---|---|---|---|
| `"row_major"` | PyTorch, vLLM | `[M, K/G]` | `[K/G, 1]` | `float32` |
| `"deepgemm_mn_major"` | DeepGEMM SM90 | `[M, K/G]` | `[1, round_up(M, 4)]` | 16B-aligned MN-major `float32` |
| `"deepgemm_ue8m0_packed"` | DeepGEMM SM100 | `[M, ceil(K/512)]` | `[1, round_up(M, 4)]` | 4× UE8M0 bytes/`int32` (low K in low byte, zero tail) |
| `"blackwell_swizzled_128x4"` | Blackwell CUTLASS / TRT-LLM / vLLM / FlashInfer | `[round_up(M, 128), round_up(K/G, 4)]` | Swizzled 512B `SfKMajorAtom` tiles | `uint8` (UE8M0 for FP8/MXFP4) or `float8_e4m3fn` (NVFP4), zero-padded tail |

### FP8 scale formulas

Here `a` is the largest absolute value in the group after the transform.
- `scale_mode="fp32_exact"`: $s = \max(a / 448.0,\, 10^{-12})$
- `scale_mode="ue8m0_pow2"`: $s = 2^{\lceil \log_2(a / 448.0) \rceil}$ (0 if $a = 0$), computed from the IEEE exponent rather than with `log2`.

```python
import torch
import flash_hadamard as fh

x = torch.randn(64, 7168, device="cuda", dtype=torch.bfloat16)
res = torch.randn_like(x)
gamma = torch.ones(7168, device="cuda", dtype=torch.bfloat16)

# SM90 DeepGEMM MN-major FP32 producer
q_fp8, scales_mn, res_out = fh.rmsnorm_hadamard_fp8(
    x,
    residual=res,
    norm_weight=gamma,
    hadamard_block_size=128,
    group_size=128,
    scale_mode="fp32_exact",
    scale_layout="deepgemm_mn_major",
)
assert scales_mn.stride() == (1, 64)  # directly consumable by DeepGEMM SM90!

# SM100 DeepGEMM prepacked UE8M0 int32 producer
q_fp8_p, scales_ue8m0, _ = fh.rmsnorm_hadamard_fp8(
    x,
    residual=res,
    norm_weight=gamma,
    hadamard_block_size=128,
    group_size=128,
    scale_mode="ue8m0_pow2",
    scale_layout="deepgemm_ue8m0_packed",
)
```

## MXFP4 for vLLM

MXFP4 packs 2 E2M1 values per `uint8` (the even index in the low nibble, the odd one in the high nibble), with one UE8M0 scale per 32 elements. Implementations differ by 1 exponent step at boundary values such as $a = 7.0$:

| `scale_mode` | Formula | Value at $a = 7.0$ | Standard |
|---|---|---|---|
| `"ocp_mx_v1_1"` (`"ue8m0_pow2"`) | $s = 2^{\lfloor \log_2 a \rfloor - 2}$ ($\delta=0$) | $s = 1.0$ (`E8M0 = 127`) | OCP Microscaling Formats (MX) |
| `"cudnn_ceil"` (`"fp32_exact"`) | $s = 2^{\lceil \log_2(a / 6) \rceil}$ | $s = 2.0$ (`E8M0 = 128`) | cuDNN |

```python
q_mx, sc_mx = fh.rmsnorm_hadamard_quant(
    x, hadamard_block_size=32, quant="mxfp4", scale_mode="ocp_mx_v1_1"
)
```

## NVFP4

NVFP4 reconstructs a value as $\hat{x} = g \cdot b \cdot q$, where $g$ is an FP32 `global_scale` for the whole tensor, $b$ is a `float8_e4m3fn` scale per 16 elements, and $q$ is an E2M1 value.

With Four Over Six (`scale_mode="four_over_six_mae"` or `"four_over_six_mse"`), the kernel computes both $b_6 = \text{RNE}_{E4M3}(a / (6g))$ and $b_4 = \text{RNE}_{E4M3}(a / (4g))$ in registers and keeps, for each block of 16 elements, the candidate with the lower error. This needs no extra pass over memory:

```python
q_nv, b_nv = fh.rmsnorm_hadamard_quant(
    x,
    hadamard_block_size=16,
    quant="nvfp4",
    scale_mode="four_over_six_mae",
    global_scale=0.25,
)
```

## Fused full-row transform

For the `down_proj` input in QuaRot and SpinQuant (the R4 rotation), `swiglu_hadamard_transform` runs the permutation, `SwiGLU(gate, up)`, random signs, the full-row transform $H_N$ and optional quantization (FP8 with `group_size=128` or per row, MXFP4 or NVFP4) in one kernel:

```python
gate = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
up = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
signs = (torch.randint(0, 2, (4096,), device="cuda", dtype=torch.int8) * 2 - 1)

q_mx, sc_mx = fh.swiglu_hadamard_transform(
    gate,
    up,
    signs=signs,
    quant="mxfp4",
    scale_mode="ocp_mx_v1_1",
    scale_layout="blackwell_swizzled_128x4",
)
```

Next: [Hopper Benchmarks](../performance/gh200-benchmarks.md) or [Blackwell Benchmarks](../performance/blackwell-benchmarks.md).
