# Hopper Benchmarks

The Hopper backend is in `cpp/flash_hadamard/kernels/sm90a/`. It was measured on six GPUs: H200 SXM, H200 NVL, GH200, H100 NVL, H100 SXM5 and H100 PCIe. Between them they cover `x86_64` and `aarch64` hosts, 114 and 132 SMs, 50 and 60 MiB of L2, and HBM2e, HBM3 and HBM3e memory. In the tables, D2D is the throughput of `cudaMemcpyAsync` on the same GPU, and percentages are relative to it. On all six GPUs, the build has no register spills, the three `compute-sanitizer` tools report no errors, and the Python tests, C++ tests and examples pass.

## Results across six Hopper GPUs

| Workload (256 MiB L2-flushed unless noted) | H200 SXM (141G, 700W) | H200 NVL (141G, 600W) | GH200 (96G, aarch64) | H100 NVL (94G, 400W) | H100 SXM5 (80G, 700W) | H100 PCIe (80G, 114SM) |
|---|---:|---:|---:|---:|---:|---:|
| Spills / sanitizer hazards / pytest / C++ tests / examples | 0/0/98/18/5 | 0/0/98/18/5 | 0/0/98/18/5 | 0/0/98/18/5 | 0/0/98/18/5 | 0/0/98/18/5 |
| `cudaMemcpyAsync` (D2D) | 3,996.8 GB/s | 3,841.9 GB/s | 3,576.4 GB/s | 3,404.9 GB/s | 2,942.7 GB/s | 1,783.5 GB/s |
| `pow2 bf16` 128..16384 (C++/Py) | 3,992–4,174 (100–105%) | 3,862–4,044 (101–105%) | 3,467–3,577 (98–100%) | 3,408–3,509 (100–103%) | 2,950–3,000 (100–102%) | 1,781–1,817 (100–102%) |
| `pow2 bf16` 32768 / 65536 (C++) | 3,858 / 3,307 | 3,683 / 2,975 | 3,379 / 3,171 | 3,298 / 2,811 | 2,908 / 2,813 | 1,782 / 1,746 |
| L2 In-Place 2048×8192 (`bf16/fp16`) | 5,154 / 5,173 | 4,614 / 4,603 | 4,002 / 4,228 | 4,048 / 4,049 | 4,227 / 4,233 | 3,466 / 3,460 |
| C++ Decode `b=1` (4K/16K/32K) | 2.83 / 2.62 / 3.24 µs | 2.65 / 2.92 / 3.72 µs | 2.43 / 2.64 / 3.44 µs | 2.88 / 3.15 / 3.89 µs | 2.46 / 2.66 / 3.39 µs | 3.05 / 3.26 / 4.23 µs |
| All 10 Kronecker Catalogs | 3,389 – 3,719 | 3,143 – 3,573 | 3,124 – 3,321 | 2,629 – 3,087 | 2,664 – 2,928 | 1,654 – 1,804 |
| `ds_h128_fp8_mn (7168)` (C++ / Py) | 4,151 (104%) / 3,914 | 3,875 (101%) / 3,658 | 3,565 (100%) / 3,463 | 3,498 (103%) / 3,150 | 2,996 (102%) / 2,890 | 1,828 (103%) / 1,794 |
| `ds_rms_h128_fp8_mn (7168)` (C++) | 3,663 (16.2×) | 3,488 (16.0×) | 3,287 (16.3×) | 3,174 (16.2×) | 2,838 (16.1×) | 1,757 (16.1×) |
| `vllm_h32_mxfp4_ocp (7168)` (C++) | 3,623.0 (90.6%) | 3,280.5 (85.4%) | 3,414.2 (95.5%) | 2,999.3 (88.1%) | 3,002.6 (102.0%) | 1,800.3 (100.9%) |
| RoPE Interl. / NeoX BF16 | 4,039 / 3,986 | 3,904 / 3,788 | 3,512 / 3,484 | 3,402 / 3,338 | 2,922 / 2,921 | 1,801 / 1,802 |
| RoPE NeoX H128 → FP8 | 2,603 (18.4×) | 2,373 (17.6×) | 2,511 (19.2×) | 2,201 (17.8×) | 2,413 (20.7×) | 1,613 (21.6×) |
| MoE BF16 / FP8 (`d=2048`) | 4,213 / 3,121 (9.1×) | 3,890 / 2,798 (8.5×) | 4,161 / 3,149 (10.4×) | 3,537 / 2,240 (7.6×) | 3,587 / 3,014 (11.6×) | 2,429 / 2,157 (13.4×) |
| `RotatedDeepSeekBlock` FP8 | 0.482 ms (1.91×) | 0.517 ms (1.94×) | 0.474 ms (2.02×) | 0.655 ms (1.89×) | 0.500 ms (2.11×) | 0.757 ms (2.15×) |

## GH200 in detail

GH200 480GB: `aarch64`, 132 SMs, 96 GB HBM3e, 60 MB L2, CUDA 13.4, PyTorch 2.15. On a 256 MiB buffer, `cudaMemcpyAsync` reaches 3,576.4 GB/s (150.1 µs), and `torch.clone` with L2 flushed reaches 3,528.3 GB/s.

<BenchChart id="roofline-gh200" />

## Comparison with other libraries

| Workload (256 MiB L2-flushed unless noted) | `flash-hadamard` | Meta `HadaCore` | Dao-AILab `fast-hadamard-transform` | Speedup vs. HC / FHT |
|---|---:|---:|---:|---:|
| `pow2 bf16 128 / 256 / 512` | 3,545 / 3,542 / 3,522 GB/s | 3,294 / 3,297 / 3,276 | 846 / 1,681 / 3,282 | 1.07–1.08× / up to 4.19× |
| `pow2 bf16 4096 / 8192 / 16384` | 3,491 / 3,501 / 3,467 GB/s | 3,280 / 2,743 / 2,593 | 2,336 / 2,288 / 2,069 | 1.06–1.34× / 1.49–1.68× |
| `pow2 bf16 / fp16 32768` (TMA) | 3,362 / 3,359 GB/s | 1,846 / 1,928 | 1,414 / 1,286 | 1.82× / 2.61× |
| `pow2 bf16 / fp16 / fp32 65536` | 3,139 / 3,128 / 3,056 GB/s | *unsupported* | *unsupported* | 86–89% HBM3e peak |
| `pow2 fp32 128 / 4096 / 32768` | 3,490 / 3,503 / 3,184 GB/s | *unsupported* | 1,681 / 3,319 / 2,130 | — / 1.06–2.08× |
| L2 in-place 2048×8192 (`bf16` / `fp16`) | 4,002 / 4,228 GB/s | 2,208 / 2,305 | *no in-place* | 1.81× / 1.83× vs. HC |
| Eager Python decode `b=1` (4K / 16K / 32K) | 3.61 / 3.66 / 3.66 µs | 3.71 / 5.19 / 9.91 µs | 9.08 / 9.28 / 10.27 µs | 1.03–2.71× / 2.51–2.80× |
| CUDA Graph decode `b=1` (4K / 16K / 32K) | 1.60 / 1.80 / 2.51 µs | 1.81 / 4.43 / 8.73 µs | 2.00 / 5.27 / 9.92 µs | 1.12–3.58× / 1.25–3.95× |
| `dao:12 / 20 / 28 / 40` (`bf16`, 12K..40K) | 3,321 / 3,320 / 3,310 / 3,124 GB/s | *unsupported* | 1,884 / 1,602 / 1,174 / 638 | 1.76×–4.92× (+exact `H^T`) |
| `dao:12 / 20 / 28 / 40` (`fp32`, `DMMA`) | 3,281 / 2,566 / 3,128 / 2,078 GB/s | *unsupported* | 3,371 / 2,009 / 2,469 / 1,201 | up to 1.73× (+exact `H^T`) |
| `quarot:28` / `quarot:36 (18432)` | 3,316 / 3,267 GB/s | *unsupported* | *unsupported* | 93–94% HBM3e roofline |
| `ct:76` / `ct:224×64` / `quip:116` | 3,164 / 3,143 / 3,172 GB/s | *unsupported* | *unsupported* | 89–90% HBM3e roofline |
| Block 32 / 64 / 128 + `ct:32` | 3,365 – 3,462 GB/s | *unsupported* | *unsupported* | 95–98% HBM3e roofline |
| Fused `SwiGLU + Rad + H_4096` vs. PyTorch + `fast-hadamard-transform` | 234.8 µs (3,464 GB/s) | *unsupported* | 932.9 µs | 3.97× faster single-pass |

## Quantization producers

Measured with `flash_hadamard/bench/deepseek_producers.py`: prefill on 256 MiB of BF16 with L2 flushed, and eager Python decode at 1 and 16 rows.

| Producer Workload | Python L2-Flushed | Standalone C++ (`microbench`) | Unfused PyTorch | Speedup vs. Unfused |
|---|---:|---:|---:|---:|
| `ds_h128_fp8_mn_7168` (`H128 → DeepGEMM SM90 FP8`) | 3,463.3 GB/s (117.5 µs) | 3,564.8 GB/s (99.7% D2D) | — | — |
| `vllm_h32_mxfp4_ocp_7168` (`H32 → MXFP4 OCP v1.1`) | 3,209.3 GB/s (105.9 µs) | 3,414.2 GB/s (95.5% D2D) | — | — |
| `ds_rms_fp8_mn_7168` (`Res+RMSNorm → DeepGEMM SM90`) | 3,368.4 GB/s (280.2 µs) | — | — | — |
| `ds_rms_h128_fp8_mn_7168` (`Res+RMSNorm+H128 → SM90`) | 3,246.8 GB/s (290.7 µs) | 3,287.0 GB/s (91.9% D2D) | 4,725.5 µs | 16.26× faster |
| `ds_rms_h128_fp8_mn_5120` (`Res+RMSNorm+H128 → SM90`) | 3,237.5 GB/s (291.5 µs) | — | 4,727.8 µs | 16.22× faster |
| `ds_rms_h128_fp8_mn_18432` (`RMSNorm+H128 → SM90`) | 3,133.5 GB/s (129.8 µs) | 3,282.3 GB/s (91.8% D2D) | — | — |
| `ds_rms_h128_fp8_ue8m0_7168` (`SM100 packed UE8M0`) | 2,960.8 GB/s (317.7 µs) | 2,993.4 GB/s (83.7% D2D) | — | — |
| `nvfp4_h128_gscale_7168` (`H128 → NVFP4 global_scale`) | 2,811.3 GB/s (122.3 µs) | 2,940.1 GB/s (82.2% D2D) | — | — |
| `nvfp4_h16_4o6_mae_4096` (`H16 → NVFP4 Four Over Six`) | 1,603.9 GB/s (214.4 µs) | — | — | 75.2% SM SOL |
| `fused_fp8_g128_bf16_4096` (`Full H4096 → FP8 g=128`) | 3,271.7 GB/s (124.4 µs) | — | — | 81.7% DRAM SOL |
| `fused_mxfp4_bf16_4096` (`Full H4096 → MXFP4`) | 2,782.2 GB/s (122.1 µs) | — | — | 68.9% DRAM / 66.7% SM |
| `fused_nvfp4_bf16_4096` (`Full H4096 → NVFP4`) | 2,761.5 GB/s (124.5 µs) | — | — | 68.2% DRAM / 70.3% SM |
| Eager decode `M=1, K=7168` (`Res+RMSNorm+H128→FP8`) | 4.21 µs | — | 108.25 µs | 25.69× faster |
| Eager decode `M=16, K=7168` (`Res+RMSNorm+H128→FP8`) | 4.19 µs | — | 109.58 µs | 26.14× faster |

<BenchChart id="producers" />

## RoPE, MoE and the end-to-end block

RoPE loads `cos` and `sin` without shared memory or barriers, and the transform for head dimensions 64, 128 and 256 runs on Tensor Cores (`mma.sync.aligned.m16n8k16`). The output scale is folded into the last stage.

| Workload (L2-Flushed 256 MiB BF16 unless noted) | `flash-hadamard` (`sm_90a`) | Baseline / NCU SOL | Speedup |
|---|---:|---:|---:|
| `rope_hadamard_transform` Interleaved `H128` (`BF16`) | 3,511.6 GB/s (157.7 µs, 99.6% D2D) | Unfused 1,277.6 µs | 8.10× faster |
| `rope_hadamard_transform` NeoX `H128 / H256 / H64` (`BF16`) | 3,218 / 3,290 / 3,151 GB/s (91.3–93.3% D2D) | 80.6% DRAM / 46.0% SM / 0% BAR | 7.43× faster |
| `rope_hadamard_transform` NeoX `H128 → FP8` | 2,511.1 GB/s (168.7 µs, +21.6% vs SIMT) | Unfused 3,238.0 µs (62.0% DRAM) | 19.19× faster |
| `moe_swiglu_hadamard_quant` Gather+SwiGLU+H128 (`BF16`, 32K×2048) | 4,161.0 GB/s (96.8 µs) | L2 token reuse | 118.0% clone |
| `moe_swiglu_hadamard_quant` Gather+SwiGLU+H128 → DeepGEMM FP8 | 3,149.3 GB/s (107.3 µs, 89.3% D2D) | Unfused 1,111.3 µs (54.8% DRAM) | 10.36× faster |
| `RotatedDeepSeekBlock` (`M=4096, H=7168, I=2048`, `F.scaled_mm`) | 0.474–0.486 ms (`cos=0.9986`) | BF16 0.956–0.959 ms | 1.97–2.02× faster |

## C++ micro-benchmark

Binary: `./build-cpp/flash_hadamard_microbench`. It measures latency and throughput without Python, against a `cudaMemcpyAsync` rate of 3,576.4 GB/s.

| Benchmark | Throughput / Latency | % of `cudaMemcpyAsync` D2D |
|---|---:|---:|
| `bf16 dim=128` (1,048,576 × 128) | 3,576.9 GB/s (150.1 µs) | 100.0% |
| `bf16 dim=256` (524,288 × 256) | 3,576.4 GB/s (150.1 µs) | 100.0% |
| `bf16 dim=1024` (131,072 × 1024) | 3,558.7 GB/s (150.9 µs) | 99.5% |
| `bf16 dim=4096 / 8192` | 3,526.3 / 3,529.0 GB/s (152.2 µs) | 98.6% / 98.7% |
| `bf16 dim=16384` | 3,502.3 GB/s (153.3 µs) | 97.9% |
| `bf16 dim=32768 / 65536` | 3,379.0 / 3,171.0 GB/s (158.9 / 169.3 µs) | 94.5% / 88.7% |
| C++ decode `b=1` (4K / 16K / 32K) | 2.43 / 2.64 / 3.44 µs | — |
| C++ decode `b=16` (4K / 16K / 32K) | 2.59 / 2.93 / 3.71 µs | — |
| C++ decode `b=64` (4K / 16K / 32K) | 2.94 / 4.28 / 6.72 µs | — |

## Reproducing

```bash
# Full Sylvester / Kronecker / Decode roofline
python3 flash_hadamard/bench/roofline.py

# DeepGEMM / vLLM FP8, MXFP4 & NVFP4 producers vs. unfused PyTorch
python3 flash_hadamard/bench/deepseek_producers.py

# C++ micro-benchmark, without Python
cmake -S cpp -B build-cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build-cpp -j
./build-cpp/flash_hadamard_microbench

# Nsight Compute microarchitecture audit
python3 flash_hadamard/bench/ncu_audit.py --op rmsnorm_fp8 --rows 18724 --dim 7168
```
