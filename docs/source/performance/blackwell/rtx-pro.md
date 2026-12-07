# RTX PRO

## RTX PRO 6000

Three editions of the RTX PRO 6000 were measured: Workstation (500/600 W, 3090 MHz), Server (600 W, 2430 MHz) and Max-Q Workstation (300 W, 3090 MHz). Working sets are 512 MiB with a 256 MiB L2 flush, on CUDA 13.5 and PyTorch 2.15. In the tables, D2D is the throughput of `cudaMemcpyAsync` on the same GPU, and percentages are relative to it. On all three editions, the build has no register spills, the three `compute-sanitizer` tools report no errors, and the Python tests, C++ tests and examples pass.

The Workstation and Max-Q editions reach at least 98.0% of D2D in all 65 benchmark cases. Max-Q went from 55 to 65 cases when the small transforms and the fused 4096 kernel moved to Tensor Cores. The Server edition was measured before that change.

PyTorch 2.15 supports NVFP4 in `F.scaled_mm` on these cards, and the NVFP4 linear layer is 2.04× to 2.27× faster end to end than BF16. MXFP4 in `F.scaled_mm` needs a B200 or B300, and FP8 needs Hopper; on other GPUs those layers fall back to an exact reference path.

| Workload (512 MiB L2-flushed unless noted) | Workstation (500W / 3090 MHz) | Server (600W / 2430 MHz) | Max-Q (300W) |
|---|---:|---:|---:|
| `cudaMemcpyAsync` (D2D) | 1,465.4 GB/s | 1,470.0 GB/s | 1,467.0 GB/s |
| Cases at 98.0% of D2D or above (of 65) | 65 / 65 | 57 / 65 (before the Tensor Core change) | 65 / 65 (55 / 65 before) |
| `pow2 bf16` 128..65536 (C++ / Py) | 1,465 – 1,483 GB/s (99.8–101.1%) | 1,450 – 1,467 GB/s (98.7–99.8%) | 1,464 – 1,470 GB/s (99.7–100.2%) |
| `pow2 fp16` 128..65536 | 1,447 – 1,483 GB/s (98.6–101.1%) | 1,450 – 1,462 GB/s (98.7–99.6%) | 1,447 – 1,468 GB/s (98.6–100.1%) |
| `pow2 fp32` 128..65536 | 1,460 – 1,476 GB/s (99.6–100.5%) | 1,456 – 1,463 GB/s (99.1–99.6%) | 1,460 – 1,476 GB/s (99.5–100.6%) |
| 128 MiB L2 In-Place (2048×8192 BF16) | 6,923.6 GB/s (9.69 µs) | 5,654.7 GB/s (11.87 µs) | 5,449.0 GB/s (12.32 µs) |
| C++ Decode `b=1` (4K / 16K / 32K) | 3.22 / 3.21 / 3.34 µs | 2.32 / 2.33 / 4.10 µs | 2.41 / 2.38 / 4.09 µs (1.52 µs host-idle) |
| All 10 Kronecker Catalogs (`dao 12..40`, `quarot 28/36`, `ct 76/224`) | 1,458 – 1,492 GB/s (99.6–101.8%) | 1,433 – 1,463 GB/s (97.7–99.8%) | 1,434 – 1,490 GB/s (97.8–101.7%) |
| `ds_h128_fp8_mn (7168)` (C++) | 1,525.0 GB/s (104.1%) | 1,486.0 GB/s (101.1%) | 1,508.3 GB/s (102.8%) |
| `ds_rms_h128_fp8_mn (7168 / 18432)` (C++) | 1,486.8 / 1,520.2 GB/s (15.88×) | 1,466.9 / 1,467.5 GB/s | 1,488.2 / 1,520.2 GB/s (15.87×) |
| `vllm_h32_mxfp4_ocp` / `nvfp4_h128` (C++) | 1,570.4 / 1,565.6 GB/s (107.2% / 106.8%) | 1,488.0 / 1,488.1 GB/s (101.2%) | 1,553.9 / 1,552.1 GB/s (105.9% / 105.8%) |
| `fused_fp8 / mxfp4 / nvfp4 (4096)` | 1,494 / 1,495 / 1,486 GB/s (101–102%) | 1,470 / 1,317 / 1,323 GB/s | 1,505 / 1,522 / 1,499 GB/s (102.2–103.7%) |
| RoPE NeoX/Interl. BF16 (64/128/256) | 1,457 – 1,461 GB/s (100.1–100.3%) | 1,446 – 1,450 GB/s (99.3–99.5%) | 1,461.3 GB/s (100.3%) |
| RoPE NeoX H128 → FP8 / MXFP4 / NVFP4 | 1,504 / 1,527 / 1,532 GB/s (103–105%, 21.74×) | 1,462 / 1,376 / 1,376 GB/s (21.57×) | 1,499 / 1,520 / 1,525 GB/s (103–105%, 21.70×) |
| MoE FP8 / H32→MXFP4 / full2048 | 2,972 / 3,669 / 2,946 GB/s (21.55×) | 2,946 / 3,811 / 3,173 GB/s (21.55×) | 2,973 / 3,715 / 3,027 GB/s (21.56×) |
| `CC 12.0` `NVFP4(H128)` GEMM (8K×7K×4K) | 873 TFLOP/s (2.04× vs BF16 428 TF/s) | 784 TFLOP/s (2.08× vs BF16 376 TF/s) | 694 TFLOP/s (2.27× vs BF16 306 TF/s) |
| `CC 12.0` `NVFP4(4o6)` GEMM (8K×7K×4K, `cos=0.9924`) | 872 TFLOP/s (2.04×) | 787 TFLOP/s (2.09×) | 694 TFLOP/s (2.27×, `cos=0.9925`) |

## RTX PRO 5000, 4500 and 4000

The RTX PRO 5000 (110 SMs, 47.3 GiB of GDDR7 with ECC, 96 MiB L2, 300 W), RTX PRO 4500 (82 SMs, 31.4 GiB, 64 MiB L2, 200 W) and RTX PRO 4000 (70 SMs, 23.4 GiB, 48 MiB L2, 135–145 W) were measured on 256 MiB working sets with a 192 or 128 MiB L2 flush. All three reach at least 98.0% of D2D in all 65 cases. On all three, the build has no register spills, the three `compute-sanitizer` tools report no errors, and the Python tests, C++ tests and examples pass.

| Workload (256 MiB L2-flushed unless noted) | RTX PRO 5000 (110 SM / 96 MiB L2 / 300W) | RTX PRO 4500 (82 SM / 64 MiB L2 / 200W) | RTX PRO 4000 (70 SM / 48 MiB L2) |
|---|---:|---:|---:|
| `cudaMemcpyAsync` (D2D) | 1,101.0 GB/s (487.6 µs) | 737.3 GB/s (728.2 µs) | 551.8 GB/s (972.9 µs) |
| Cases at 98.0% of D2D or above (of 65) | 65 / 65 | 65 / 65 | 65 / 65 (61 / 65 before) |
| `pow2 bf16 / fp16 / fp32` 128..65536 | 1,093.9 – 1,110.7 GB/s (99.5–100.9%) | 732.8 – 742.0 GB/s (99.4–100.6%) | 544.9 – 553.8 GB/s (98.8–100.5%) |
| Tensor in L2, 2048×8192 BF16 (IP / OOP) | 5,046.5 / 5,040.4 GB/s (4.58× DRAM) | 3,315.5 / 3,102.6 GB/s (4.50× DRAM) | 1,923.7 / 684.1 GB/s (2.81× IP boost) |
| C++ Decode `b=1` (4K / 16K / 32K) | 1.23 / 1.67 / 4.10 µs (2.43 µs eager) | 1.34 / 1.59 / 4.09 µs (2.61 µs eager) | 2.21 / 2.17 / 4.09 µs (5.51–5.59 µs eager) |
| All 10 Kronecker Catalogs (`dao/quarot/ct`) | 1,084.1 – 1,119.9 GB/s (98.6–101.9%) | 734.0 – 748.0 GB/s (99.8–101.7%) | 547.7 – 559.7 GB/s (99.2–101.5%) |
| `vllm_h32_mxfp4` / `nvfp4_h128` / `ds_h128_fp8` (C++) | 1,198.6 / 1,187.1 / 1,146.1 GB/s (104–109%) | 786.4 / 785.6 / 765.1 GB/s (104–107%) | 587.3 / 586.3 / 568.5 GB/s (103–106%) |
| `fused_fp8 / mxfp4 / nvfp4 (4096)` | 1,118 / 1,111 / 1,112 GB/s (101–102%) | 747 / 748 / 747 GB/s (101%) | 558.0 / 570.1 / 569.2 GB/s (101–103.3%) |
| RoPE NeoX FP8 / MXFP4 / NVFP4 (128x4) | 1,118.1 / 1,123.1 / 1,136.3 GB/s (21.51×) | 752.2 / 763.5 / 762.5 GB/s (21.65×) | 565.1 / 574.5 / 573.7 GB/s (21.74×) |
| MoE FP8 / H32→MXFP4 / full2048 | 2,797 / 2,804 / 2,324 GB/s (26.80×) | 1,486 / 1,981 / 1,473 GB/s (21.46×) | 937 / 1,093 / 927 GB/s (18.27×) |
| `CC 12.0` `NVFP4(H128)` GEMM (4K / 8K) | 628 TF/s (3.06×) / 660 TF/s (2.87×) | 484 TF/s (3.23×) / 496 TF/s (2.99×) | 305 TF/s (2.98×) / 307 TF/s (2.84×) |
| `CC 12.0` `NVFP4(4o6)` GEMM (4K / 8K) | 626 TF/s (3.06×) / 648 TF/s (2.82×) | 480 TF/s (3.21×) / 475 TF/s (2.87×) | 305 TF/s (2.98×) / 304 TF/s (2.82×) |
