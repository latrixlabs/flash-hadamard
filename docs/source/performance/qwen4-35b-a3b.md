---
title: Qwen4-35B-A3B & Blackwell Rivals
description: Zero-strawman GB200 (sm_100a) and RTX 5090 (sm_120a) benchmarks against NVIDIA TransformerEngine 2.21, FlashInfer 0.7.6 CuTe-DSL, TorchAO 0.19, and torch.compile, plus full 40-layer Qwen/Qwen4-35B-A3B native FP4 quantization.
---

# Qwen4-35B-A3B & Blackwell Rival Benchmarks

This page evaluates `flash-hadamard` on two fronts:

1. **Zero-strawman Blackwell head-to-head benchmarks** on **NVIDIA GB200 (`sm_100a`)** and **RTX 5090 (`sm_120a`)** against production CUDA/Triton quantization libraries — **NVIDIA TransformerEngine 2.21** (including pre-quantized FP4 weights via `te.quantized_model_init`), **FlashInfer 0.7.6.post1** (CuTe-DSL `sm_100a`/`sm_120a`), **PyTorch TorchAO 0.19**, and **`torch.compile` (Inductor + Triton 3.9)** — measured both in **zero-Python-overhead CUDA Graphs** and **256 MiB cold-L2 interleaved trials**.
2. **Real end-to-end 40-layer, 10,240-expert evaluation** of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`hidden_size = 2048`, 256 routed experts per layer with `top_k = 8` and `moe_intermediate_size = 512`, 10 full-attention layers with `head_dim = 256`) on native **GB200 `tcgen05` MXFP4/NVFP4**, **single 32 GB RTX 5090 `sm_120a` NVFP4**, and **GH200 `sm_90a` Hopper FP8**.

Every number comes from reproducible scripts in [`examples/`](https://github.com/latrixlabs/flash-hadamard/tree/main/examples) and [`scripts/`](https://github.com/latrixlabs/flash-hadamard/tree/main/scripts) with raw JSON logs under [`benchmarks/qwen4_35b_a3b/`](https://github.com/latrixlabs/flash-hadamard/tree/main/benchmarks/qwen4_35b_a3b).

---

## 1. Zero-strawman Blackwell head-to-head (`GB200` & `RTX 5090`)

Comparing FP4 against BF16 alone proves hardware Tensor Core speed, not library quality. To test `flash-hadamard` fairly against real production alternatives, we ran all four libraries on identical NGC `26.11` (`PyTorch 2.15`, `CUDA 13.5`, `Triton 3.9.0`) environments on **GB200 (`sm_100a`)** and **RTX 5090 (`sm_120a`)**, capturing **CUDA Graphs** to strip out all Python / `te.autocast` dispatch overhead.

> [!IMPORTANT]
> **Two production capability gaps surfaced directly on Blackwell hardware:**
> 1. **NVIDIA TransformerEngine 2.21 cannot combine RHT and Four Over Six:** calling `NVFP4Quantizer(with_rht=True, nvfp4_use_4over6=True)` aborts inside `quantizer.cpp:2633` with `Assertion failed: !this->with_rht. NVFP4 4over6 quantization does not support RHT.` In addition, TE 2.21 applies RHT only to the **columnwise** (transposed) output (`columnwise=True`), so rowwise-only `NVFP4Quantizer(rowwise=True, columnwise=False, with_rht=True)` calls measure unrotated rowwise RTN. `flash-hadamard` fuses `Block-H16 + Four Over Six (MAE/MSE) + NVFP4 + 128×4 swizzle` directly on rowwise activations in a single Tensor Core kernel.
> 2. **NVIDIA TransformerEngine 2.21 fails on small-batch decode (`M = 1, 8`):** `NVFP4Quantizer` aborts inside `quantizer.cpp:2018` (`M < 16`), whereas `flash-hadamard` runs `M = 1, 8, 32` in `1.79–2.79 µs`.

### Pure GPU CUDA-Graph fused producers (zero Python overhead)

All timings below are median **microseconds per call inside a captured CUDA Graph** (20 replay steps × 30 trials). Lower is better.

| Operator & Shape (CUDA Graph, 0 Python Overhead) | `flash-hadamard` (1 kernel, w/ Hadamard) | `FlashInfer 0.7.6` CuTe-DSL / Unfused Baseline | `NVIDIA TE 2.21` `4/6 MSE` *(no RHT)* | `NVIDIA TE 2.21` `RTN` *(rowwise, no RHT/4/6)* |
|---|---:|---:|---:|---:|
| **Dense 4K `[4096×4096]` NVFP4 `4/6 MSE`** — RTX 5090 | **14.26 µs** *(H16+4/6)* | 20.01 µs *(FI no Had)* · 32.36 µs *(+H16, 2.27×)* | 65.34 µs *(4.58×)* | 17.72 µs *(1.24×)* |
| **Dense 4K `[4096×4096]` NVFP4 `4/6 MSE`** — GB200 | **19.20 µs** *(H16+4/6)* | 23.44 µs *(FI no Had)* · 31.04 µs *(+H16, 1.62×)* | 83.52 µs *(4.35×)* | **14.28 µs** *(0.74×, rowwise RTN)* |
| **Dense 4K `[4096×4096]` MXFP4 (`128×4`)** — RTX 5090 | **9.45 µs** *(H32)* | **7.63 µs** *(FI no Had)* · 20.21 µs *(+H32, 2.14×)* | *N/A* | *N/A* |
| **Dense 4K `[4096×4096]` MXFP4 (`128×4`)** — GB200 | **11.77 µs** *(H32)* | **9.86 µs** *(FI no Had)* · 17.93 µs *(+H32, 1.52×)* | *N/A* | *N/A* |
| **MoE Gather+SwiGLU+Router → NVFP4 `4/6`** — RTX 5090 | **5.84 µs** *(H16+4/6)* | **8.79 µs** *(Triton MoE+fh H16+4/6, **1.50×** exact match)* · 11.31 µs *(gather+FI silu_mul, no router/Had)* | 23.26 µs *(3.98×)* | 8.29 µs *(1.42×)* |
| **MoE Gather+SwiGLU+Router → NVFP4 `4/6`** — GB200 | **9.51 µs** *(H16+4/6)* | **11.71 µs** *(Triton MoE+fh H16+4/6, **1.23×** exact match)* · 12.02 µs *(gather+FI silu_mul, no router/Had)* | 31.37 µs *(3.30×)* | 14.09 µs *(1.48×)* |
| **MoE Gather+SwiGLU+Router → MXFP4** — RTX 5090 | **4.42 µs** *(H32)* | 7.24 µs *(Triton MoE+fh H32, **1.64×**)* · 7.43 µs *(Triton MoE+FI no Had, 1.68×)* | *N/A* | *N/A* |
| **MoE Gather+SwiGLU+Router → MXFP4** — GB200 | **6.89 µs** *(H32)* | 9.24 µs *(Triton MoE+fh H32, **1.34×**)* · 8.24 µs *(Triton MoE+FI no Had, 1.20×)* | *N/A* | *N/A* |
| **RoPE + `H256` → NVFP4 `4/6` KV-Cache** — RTX 5090 | **5.78 µs** *(full H256)* | 11.75 µs *(Triton+FI no Had, 2.03×)* | 21.70 µs *(3.75×)* | 7.78 µs *(rowwise RTN, no Had, 1.35×)* |
| **RoPE + `H256` → NVFP4 `4/6` KV-Cache** — GB200 | **8.94 µs** *(full H256)* | 13.56 µs *(Triton+FI no Had, 1.52×)* | 29.95 µs *(3.35×)* | 13.96 µs *(rowwise RTN, no Had, 1.56×)* |
| **Res+RMSNorm + `H128` → FP8 (`1×128`)** — RTX 5090 | **11.61 µs** *(H128)* | — | 18.03 µs *(TE FP8 no Had)* · 24.60 µs *(+H128, 2.12×)* | — |
| **Res+RMSNorm + `H128` → FP8 (`1×128`)** — GB200 | **13.16 µs** *(H128)* | — | 14.37 µs *(TE FP8 no Had)* · 18.63 µs *(+H128, 1.42×)* | — |

> [!NOTE]
> **Benchmark apples-to-apples notes:**
> - In the **TE 2.21 RTN** column above, the raw JSON keys (`*_te_rht_rtn`) constructed `NVFP4Quantizer(rowwise=True, columnwise=False, with_rht=True, nvfp4_use_4over6=False)`. Per [NVIDIA TE 2.21 NVFP4 documentation](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html), TE applies RHT only to the **columnwise** output, so rowwise-only calls measure unrotated rowwise RTN (matching `with_rht=False` in the same JSONs: e.g., `8.91 µs` vs. `8.85 µs` on RTX 5090 `[4096×2048]`).
> - In the **MoE NVFP4** rows, `flash-hadamard` applies `router_weights`, `Block-H16`, and `4/6 MSE` in one pass. The exact work-matched unfused baseline in the same JSON is `compiled_moe_plus_fh` (`8.79 µs` = **1.50×** on RTX 5090; `11.71 µs` = **1.23×** on GB200). `FlashInfer silu_and_mul_nvfp4_quantize` (`c_gcat`) does not apply router weights or Hadamard rotation, and is shown alongside for reference only.

### Pure GPU CUDA-Graph end-to-end pre-quantized FP4 Linear

Every FP4 Linear below uses **offline pre-quantized FP4 weights** (`te.quantized_model_init` for TransformerEngine; `quantize_weight_*_swizzled` for `flash-hadamard`) captured inside a CUDA Graph so activation quant + Tensor Core GEMM are timed with zero Python overhead:

| End-to-End Pre-Quantized Linear (CUDA Graph) | `BF16` (`F.linear`) | `TE 2.21` NVFP4 `4/6` *(no RHT)* | `TE 2.21` NVFP4 `RTN` *(rowwise, no 4/6)* | `flash-hadamard` NVFP4 `H16+4/6` | `flash-hadamard` MXFP4 `H32` (`tcgen05`) |
|---|---:|---:|---:|---:|---:|
| **GB200** Qwen4 Hidden `[4096, 2048→2048]` | 22.42 µs | 62.76 µs *(0.36×)* | 26.35 µs *(0.85×)* | 25.39 µs *(0.88×; **2.47× vs TE 4/6**)* | **18.99 µs** *(**1.18× vs BF16**)* |
| **GB200** Dense 4K `[4096, 4096→4096]` | 83.22 µs | 122.38 µs *(0.68×)* | **46.78 µs** *(1.78×, rowwise RTN)* | 49.95 µs *(1.67×; **2.45× vs TE 4/6**)* | 48.62 µs *(1.71× vs BF16)* |
| **GB200** Dense 8K `[8192, 4096→4096]` | 189.31 µs | 219.96 µs *(0.86×)* | 87.87 µs *(2.15×)* | 94.15 µs *(2.01×; **2.34× vs TE 4/6**)* | **82.64 µs** *(**2.29× vs BF16**)* |
| **RTX 5090** Qwen4 Hidden `[4096, 2048→2048]` | 162.65 µs | 77.56 µs *(2.10×)* | 45.97 µs *(3.54×)* | **44.73 µs** *(**3.64× vs BF16**, **1.73× vs TE 4/6**)* | *N/A on `sm_120a` `scaled_mm`* |
| **RTX 5090** Dense 4K `[4096, 4096→4096]` | 624.39 µs | 212.80 µs *(2.93×)* | **166.68 µs** *(3.75×, rowwise RTN)* | 168.66 µs *(3.70×; **1.26× vs TE 4/6**)* | *N/A* |
| **RTX 5090** Dense 8K `[8192, 4096→4096]` | 1451.41 µs | 452.43 µs *(3.21×)* | 387.89 µs *(3.74×)* | **370.12 µs** *(**3.92× vs BF16**, **1.22× vs TE 4/6**)* | *N/A* |

![Zero-strawman Blackwell benchmarks comparing flash-hadamard vs NVIDIA TransformerEngine 2.21 and FlashInfer 0.7.6 CuTe-DSL](../_static/charts/blackwell_vs_rivals.svg)

### Cold-L2 128 MiB bandwidth proof & honest caveats

On a **256 MiB L2-flushed `[16384 × 4096]` BF16 tensor** (172 MB minimum DRAM traffic, zero L2 cache reuse):
- **RTX 5090 (`sm_120a`, 1.79 TB/s GDDR7):** `flash-hadamard` `H16 + 4/6 MSE → NVFP4` takes **112.64 µs** (85% of hardware GDDR7 peak) — matching unrotated `TorchAO` Triton (`113.66 µs`) and beating unrotated `FlashInfer 4/6` (`120.83 µs`), proving the online Hadamard rotation adds **zero extra DRAM traffic**. Adding `H16` in front of `FlashInfer 4/6` or `TorchAO` forces a second DRAM round-trip (`276–283 µs`, **2.45×–2.51× slower**).
- **GB200 (`sm_100a`, HBM3e):** `flash-hadamard` `H32 → MXFP4` hits **51.87 µs** vs `FlashInfer` unrotated MXFP4 (`65.57 µs`, `1.26×`) and `H32 + FlashInfer MXFP4` (`89.76 µs`, `1.73×`); `H16 + 4/6 → NVFP4` hits **80.51 µs** vs `FlashInfer 4/6` unrotated (`82.56 µs`), `H16 + FlashInfer 4/6` (`122.53 µs`, `1.52×`), and `TE 4/6` (`320.54 µs`, `3.98×`).

**Honest where-others-win disclosure (from the exact same JSON logs):**
- **Unrotated RTN without Hadamard:** if you want plain RTN NVFP4/MXFP4 with *no* Hadamard rotation and *no* Four Over Six, `FlashInfer` CuTe-DSL is faster in single-token CUDA-Graph decode (`1.02–1.58 µs` vs `flash-hadamard` `1.79–2.79 µs` *with* Hadamard; `~0.7 µs` marginal cost for online rotation) and on GB200 Cold-L2 unrotated RTN (`50.21 µs` vs `80.51 µs` for `H16 + 4/6`).
- **TE rowwise `RTN` (no Hadamard, no Four Over Six) in CUDA Graphs on GB200 Dense 4K/8K:** when Python dispatch overhead is removed via CUDA Graphs and both Hadamard rotation and Four Over Six are omitted, `TE`'s rowwise RTN kernel runs `4.9–6.3 µs` faster than `flash-hadamard`'s fused `H16 + 4/6 MSE` (`12.94–14.28` vs `19.20 µs` on `[4096×4096]`), giving `46.78–49.48 µs` vs `49.95 µs` on Dense 4K Linear (though TE crashes on `M < 16`, cannot combine `RHT + 4/6`, lacks MXFP4, and is `4.35×` slower on `4/6`).
- **`flash-hadamard` `scale_mode="fp32_exact"` on NVFP4:** currently dispatches to the portable scalar path on Blackwell; always use `scale_mode="four_over_six_mse"` or `"four_over_six_mae"` to hit the zero-smem Blackwell Tensor Core fast path.

---

## 2. Real 40-layer, 10,240-expert `Qwen/Qwen4-35B-A3B` evaluation

All 40 layers × 256 routed MoE experts (`gate_up_proj [1024, 2048]` and `down_proj [2048, 512]`, **10,240 experts total**) of `Qwen/Qwen4-35B-A3B` were quantized offline on GPU and evaluated on **WikiText-2 (`test` split, 16 chunks × 2048 tokens = 32,768 tokens)** across three hardware platforms:
- **NVIDIA GB200 (`sm_100a`, 184 GiB HBM3e):** entire 103.41 GiB model (including Layer 1's 38.15 GiB PLE N-gram table) resident in HBM3e, running **native `tcgen05` hardware MXFP4 & NVFP4 Tensor Core GEMM** (`native_hw_gemm = True`).
- **NVIDIA GeForce RTX 5090 (`sm_120a`, 31.36 GiB visible GDDR7):** single consumer GPU running **native `sm_120a` hardware NVFP4 Tensor Core GEMM** (`native_hw_gemm = True`) with Layer 1's PLE table in host RAM — reaching **23.56 GiB** PyTorch peak tensor memory during evaluation (`use_cache=False`, peak counter reset after quantization).
- **NVIDIA GH200 (`sm_90a`, 96 GiB HBM3):** native Hopper `W8A8` block-128 FP8 (`F.scaled_mm`) + FP4 bit-exact reference verification.

### Real activation outlier suppression across 40 layers (GH200 BF16 profile)

Measured on WikiText-2 test chunk 0 (`2048` tokens, `outliers_gh200.json`) using per-layer expert forward hooks (`_mod.gate_up_proj` and `_mod.act_fn`):

| Activation Tensor | Raw Peak / RMS (Median) | `+ Block-H16` | `+ Block-H32` | `+ Block-H128` | Worst-Layer Raw Peak → `Block-H128` |
|---|---:|---:|---:|---:|---:|
| MoE Input (`H = 2048`) | 11.87× | 5.89× | 5.61× | **5.48×** | 20.07× → **6.43×** |
| MoE SwiGLU (`K = 512`) | 35.05× | 10.70× | 8.62× | **6.93×** | **133.91×** (Layer 15) → **13.62×** |

### Native Blackwell hardware W4A4 ablation (32,768 WikiText-2 tokens)

Unrotated (`hadamard_block_size = 0`) and rotated runs use the exact same CUDA quantizer and native `F.scaled_mm` FP4 Tensor Core GEMM.

| Hardware & Configuration (All 10,240 Routed Experts) | Native HW GEMM | Peak VRAM | Quant Time | WikiText-2 PPL | Δ PPL vs. BF16 | Per-Token KL |
|---|:---:|---:|---:|---:|---:|---:|
| **GB200 `sm_100a` — BF16 Reference** *(all weights + PLE on GPU)* | BF16 | 104.83 GiB | — | **7.1448** | 0.0000 | 0.0000 |
| **GB200 `tcgen05`** — W4A4 MXFP4 (Unrotated) | `True` | 62.98 GiB | 0.95 s | 7.2466 | +0.1017 | 0.1619 |
| **GB200 `tcgen05`** — W4A4 MXFP4 + `Block-H32` | `True` | 62.98 GiB | 0.93 s | 7.1874 | +0.0426 *(-58%)* | **0.1332** |
| **GB200 `tcgen05` — W4A4 MXFP4 + `Block-H128`** *(decoupled > G=32)* | **`True`** | **62.98 GiB** | **0.94 s** | **7.1795** | **+0.0346 *(-66%!)*** | 0.1407 |
| **GB200 `tcgen05`** — W4A4 NVFP4 RTN (Unrotated) | `True` | 63.92 GiB | 1.63 s | 7.2608 | +0.1160 | 0.0966 |
| **GB200 `tcgen05`** — W4A4 NVFP4 `4/6 MSE` (Unrotated) | `True` | 63.92 GiB | 1.71 s | 7.3099 | +0.1651 | **0.0801** *(-17%)* |
| **GB200 `tcgen05`** — W4A4 NVFP4 RTN + `Block-H16` | `True` | 63.92 GiB | 2.02 s | 7.3105 | +0.1657 | 0.1171 |
| **GB200 `tcgen05`** — W4A4 NVFP4 `4/6 MSE` + `Block-H16` | `True` | 63.92 GiB | 2.12 s | 7.3130 | +0.1681 | 0.0973 |
| **RTX 5090 `sm_120a`** — W4A4 NVFP4 RTN (Unrotated, PLE in RAM) | `True` | **23.56 GiB** | 8.29 s | 7.2886 | +0.1438 | — |
| **RTX 5090 `sm_120a` — W4A4 NVFP4 `4/6 MSE` + `Block-H16`** | **`True`** | **23.56 GiB** | **8.47 s** | **7.2760** | **+0.1312 *(best NVFP4)*** | — |
| **GH200 `sm_90a`** — W8A8 Block-128 FP8 (Unrotated, PLE in RAM) | `True` | 38.90 GiB | 1.63 s | 7.1512 | +0.0050 | 0.0235 |

![Real Blackwell hardware Qwen4-35B-A3B WikiText-2 perplexity ablation and 40-layer SwiGLU outlier suppression](../_static/charts/qwen4_ppl_outliers.svg)

### Key scientific takeaways

1. **Decoupled `Block-H128 → MXFP4` wins W4A4 accuracy on real `tcgen05` silicon.** Because OCP MXFP4 uses coarse power-of-two `UE8M0` scales over 32-element groups, Qwen4's `50×–134×` SwiGLU spikes (peaking at `133.91×` in Layer 15 and `77.11×` in Layer 14) waste dynamic range across neighboring channels. On real GB200 `tcgen05` hardware, `Block-H32` cuts PPL degradation by **58%** (`+0.1017 → +0.0426`), and decoupling rotation size from group size (`Block-H128 → MXFP4`) cuts degradation by **66%** (`+0.0346`, `7.1795` vs `7.1448` BF16) while saving **41.85 GiB VRAM** and quantizing all 10,240 experts in **0.94 s**.
2. **A 35B MoE model runs natively in 4-bit on a single 32 GB RTX 5090.** Quantizing the 10,240 routed experts directly from CPU to swizzled `sm_120a` NVFP4 takes `6.4–8.5 s`, achieves **23.56 GiB** PyTorch peak tensor memory during evaluation (`use_cache=False`, counter reset after quantization, out of `31.36 GiB` visible VRAM), reaches `7.2760` PPL with `Block-H16 + Four Over Six MSE`, and generates clean, coherent code natively on `sm_120a` FP4 Tensor Cores.
3. **Hopper `sm_90a` (`GH200`) end-to-end FP8 fusion:** on exact Qwen4 prefill shapes (`[4096, 2048→2048]`, `gate_up`, `down`), unfused `RMSNorm + Dao FHT + FP8` is **1.91×–2.10× slower than BF16** (`296–318 µs` vs `141–166 µs`); single-pass `flash-hadamard` (`deepgemm_fp8_linear`) hits **79–89 µs** (**3.58×–3.73× faster than unfused**, **1.70×–1.88× faster than BF16**).

---

## 3. Non-power-of-two autograd verification (`20N`, `28N`, `40N`)

For dense models with non-power-of-two MLP widths (such as Llama-3 8B/70B at `14336 = 28×512` and `28672 = 28×1024`), the Kronecker factors `H_20`, `H_28` and `H_40` are asymmetric ($H_q^T \neq H_q$). `flash-hadamard` applies $H_q^T$ in `.backward()`, whereas Dao-AILab `fast-hadamard-transform` applies $H_q$.

Running `examples/07_non_pow2_autograd_verify.py` on `K = 14336` (`28N`) minimizes $\|H_{28N}(x) - y_{\text{target}}\|^2$ via 40 steps of SGD:
- **`flash-hadamard`:** exact gradient cosine `+1.000000`, loss converges from `2.28` to **`9.12e-15`**.
- **Dao-AILab `fast-hadamard-transform`:** gradient cosine **`-0.496370`**, loss diverges from `2.28` to **`5.30e+11`**.

![Non-power-of-two 12N..40N adjoint check and Llama-3 28N optimization divergence](../_static/charts/autograd_28n_proof.svg)

---

## 4. Honest ecosystem comparison (December 2026)

| Library | Standalone TC FWHT | Non-Pow2 + Exact $H_q^T$ Autograd | `RHT + 4/6` Combined (1 kernel) | Fused `RMSNorm` / `MoE SwiGLU` / `RoPE` + Hadamard | `Block-H128 → MXFP4` (`128×4`) | Small-Batch `M < 16` Decode | Multi-Arch Prebuilt Wheels (`sm_80..sm_121a`) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **NVIDIA `TransformerEngine 2.21`** | No | No | **No** *(crashes: `!with_rht`)* | No | No *(no MXFP4)* | **No** *(crashes `M<16`)* | NGC container / source |
| **`FlashInfer 0.7.6`** | No | No | No *(no Hadamard)* | `RMSNorm`/`SwiGLU → FP4` *(no Hadamard / gather)* | No *(no Hadamard)* | Yes *(fastest unrotated)* | Yes |
| **PyTorch `TorchAO 0.19`** | No | No | No | No | No | Yes | Yes |
| **MIT `fouroversix`** | Delegates to Dao FHT | No | Unfused (`Dao FHT + 4/6`) | No | No | Yes | Limited *(fails CUDA 13 / aarch64)* |
| **IST-DASLab `QuTLASS`** | Block-only (`16`/`32`/`64`/`128`) | No | No *(no 4/6)* | No | Yes *(rotation `128` since v0.1; `to_blocked` reorders the scales)* | Yes | Source / Blackwell-first |
| **Meta `HadaCore`** | Yes (`2^k` BF16/FP16) | No | No | No | No | Yes | Source only |
| **Dao-AILab `FHT`** | SIMT *(no TC)* | Bug on `20N/28N/40N` | No | No | No | Yes | Source only |
| **`flash-hadamard`** | **Yes (6.50 TB/s B200)** | **Yes (93 matrices, exact $H_q^T$)** | **Yes (single kernel, 14–19 µs)** | **Yes (all 3 + `128×4` swizzle)** | **Yes (`H16..H128`)** | **Yes (1.8–2.8 µs)** | **Yes (96 wheels + C++20 ABI)** |

---

## 5. Reproduce locally

```bash
pip install --no-build-isolation flash-hadamard

# 1. Zero-strawman Blackwell rival benchmarks (CUDA Graphs + Cold-L2 vs TE, FlashInfer, TorchAO, torch.compile)
python3 scripts/bench_blackwell_rivals.py --json-out benchmarks/qwen4_35b_a3b/rivals.json
python3 scripts/bench_blackwell_cg_e2e.py --json-out benchmarks/qwen4_35b_a3b/rivals_cg.json
python3 scripts/bench_blackwell_cg_trackc.py benchmarks/qwen4_35b_a3b/rivals_cg_trackc.json

# 2. Full 40-layer Qwen/Qwen4-35B-A3B native FP4 / FP8 WikiText-2 PPL & outlier ablation
#    (add --low-vram on a single 32 GB RTX 5090!)
pip install transformers==5.27.0 accelerate datasets tiktoken
python3 examples/06_qwen4_35b_a3b_hadamard_quant.py --mode full --num-chunks 16

# 3. Non-power-of-two 12N..40N autograd verification (~2s)
python3 examples/07_non_pow2_autograd_verify.py
```
