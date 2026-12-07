# Ada Lovelace Benchmarks

Ada Lovelace GPUs run the Ampere kernels in `cpp/flash_hadamard/kernels/sm80/`, compiled for `sm_89`. Built for this target, the FP8 conversions use Ada's hardware instructions instead of the software path that Ampere needs.

The results below were measured on a GeForce RTX 4090, an L40S and an L4, with CUDA 13.5 and PyTorch 2.15. In the tables, D2D is the throughput of `cudaMemcpyAsync` on the same GPU, and percentages are relative to it. On all three GPUs, the build has no register spills, the three `compute-sanitizer` tools report no errors, and the Python tests, C++ tests and examples pass.

## Design

- **Hardware FP8.** Compiling `sm80/` and `common/rope_moe_kernels.cuh` for `sm_89` turns on Ada's hardware FP8 conversion (`cvt.rn.satfinite.e4m3x2.f32`) in every FP8 and NVFP4 producer. Ampere keeps the software conversion, which produces the same bits.
- **Shared memory.** Ada allows 99 KiB of shared memory per block. The 64K transform and the RMSNorm kernels use variants that stay under 96 KiB, and RMSNorm supports widths up to 49,152.
- **ECC memory.** L40S and L4 have ECC GDDR6. The prefill kernels write whole 16-byte sectors (`STG.128`), which avoids a read-modify-write on every store.
- **L2 cache.** Ada's L2 is 48 MiB on L4, 72 MiB on RTX 4090 and 96 MiB on L40S, against 6 MiB on the Ampere workstation cards. On activations that fit in L2, `hadamard_transform(..., in_place=True)` is 3.50× to 5.92× faster than the out-of-place call.

## Results

Working sets are 256 MiB. Before each measurement, L2 is flushed with a buffer of twice its size (128 to 192 MiB).

| Workload (256 MiB L2-flushed unless noted) | GeForce RTX 4090 (128 SM, 72M L2, 370W) | NVIDIA L40S (142 SM, 96M L2, 350W ECC) | NVIDIA L4 (58 SM, 48M L2, 72W ECC) |
|---|---:|---:|---:|
| Spills / sanitizer hazards / pytest / C++ tests / examples | 0 / 0 / 98 / 18 / 5 | 0 / 0 / 98 / 18 / 5 | 0 / 0 / 98 / 18 / 5 |
| `cudaMemcpyAsync` (D2D) | 904.9 GB/s (593.3 µs) | 633.9 GB/s (846.9 µs) | 233.4 GB/s (2,300 µs) |
| Cases at 98.0% of D2D or above (of 65) | 57 / 65 (FP4 producers, see the note) | 58 / 65 (FP4 96.0–97.9%) | 64 / 65 (sole <98%: 97.56%) |
| `pow2 bf16` 128..65536 (C++ / Py) | 909.9 – 921.3 GB/s (100.5–101.8%) | 640.4 – 660.0 GB/s (101.1–104.3%) | 230.9 – 237.2 GB/s (99.0–101.7%) |
| `pow2 fp16` 128..65536 (Py) | 911.7 – 920.6 GB/s (100.4–101.5%) | 648.1 – 664.4 GB/s (102.4–104.9%) | 230.8 – 239.0 GB/s (98.9–102.3%) |
| `pow2 fp32` 128..65536 (Py) | 905.6 – 921.5 GB/s (99.7–101.5%) | 651.7 – 672.0 GB/s (102.9–106.2%) | 233.7 – 239.7 GB/s (100.2–102.8%) |
| Peak in place, tensor in L2 (`dim=8192`) | 3,832.5 GB/s (32 MiB, 4.24× DRAM) | 4,201.0 GB/s (32 MiB) / 4,071 GB/s (64 MiB, 5.92× OOP) | 1,496.3 GB/s (32 MiB, 6.41× DRAM) |
| C++ Decode `b=1` (4K / 16K / 32K) | 3.38 / 3.38 / 3.98 µs | 1.90 / 2.41 / 4.32 µs | 3.06 / 3.08 / 4.47 µs |
| All 10 Kronecker Catalogs (`dao/quarot/ct`) | 916 – 921 GB/s (`ct:224` 797) | 647.7 – 663.3 GB/s (102.4–104.8%) | 230.1 – 235.9 GB/s (98.5–101.3%) |
| `ds_h128_fp8_mn (7168)` (C++ / Py) | 914.9 / 884.9 GB/s (101.1% C++) | 647.5 / 628.6 GB/s (102.1% C++) | 240.3 / 230.3 GB/s (103.0% C++) |
| `ds_rms_h128_fp8_mn (7168)` (C++ / Decode) | 916.9 GB/s (101.3%, 15.8× / 29.7× dec) | 658.9 GB/s (103.9%, 15.8× / 26.2× dec) | 238.6 GB/s (102.2%, 15.7× / 28.5× dec) |
| `ds_rms_h128_fp8_mn (18432)` (C++ / Py) | 927.9 / 890.7 GB/s (102.5% C++) | 671.4 / 649.1 GB/s (105.9% C++) | 240.3 / 235.8 GB/s (103.0% C++) |
| `vllm_h32_mxfp4` / `nvfp4_h128` (C++) | 924.8 / 926.7 GB/s (102.2–102.4%) | 721.6 / 721.8 GB/s (113.8–113.9%) | 256.0 / 255.4 GB/s (109.7–109.4%) |
| `nvfp4_h16_4o6_mae (4096)` (Py) | 848.2 GB/s (405.5 µs, memory-bound) | 620.8 GB/s (97.93% D2D / 99.9% clone) | 236.2 GB/s (101.2% D2D) |
| RoPE BF16 / NeoX FP8 | 894–913 / 897 GB/s (20.97×) | 627–641 / 642 GB/s (21.23×) | 228–234 / 236 GB/s (21.38×) |
| MoE BF16 / FP8 / MXFP4 / full2048 | 1,613 / 2,091 (24.4×) / 2,138 / 2,102 GB/s | 1,348 / 1,823 (29.6×) / 1,835 / 1,844 GB/s | 351 / 439 (20.2×) / 573 / 437 GB/s |
| FP8 GEMM (`_scaled_mm`, `FA=True`) | 337.7 TF/s (2.13× vs BF16 158.7) (`RW: 317.8`) | 479.8 TF/s (1.99–2.05× vs BF16 240.9) (`RW: 441.7`) | 121.6 TF/s (1.89× vs BF16 64.2) (`RW: 113.2`) |

## L2 cache sweep

BF16, dimension 8192, with the tensor in L2. An in-place call needs one buffer instead of two, so it stays inside L2 for working sets up to twice as large. IP is in place, OOP is out of place.

| Working Set | RTX 4090 (72 MiB L2) IP / OOP | L40S (96 MiB L2) IP / OOP | L4 (48 MiB L2) IP / OOP |
|---|---:|---:|---:|
| 16 MiB | 3,078 / 3,055 GB/s (1.01×) | 3,261 / 3,228 GB/s (1.01×) | 1,257 / 1,339 GB/s (0.94×) |
| 24 MiB | 3,378 / 3,361 GB/s (1.01×) | 3,601 / 3,581 GB/s (1.01×) | 1,364 / 773 GB/s (1.76×, 5.85× DRAM) |
| 32 MiB | 3,509 / 3,482 GB/s (3.88× DRAM) | 3,930 / 3,913 GB/s (6.20× DRAM) | 1,173 / 242 GB/s (4.86× OOP) |
| 48 MiB | 3,350 / 956 GB/s (3.50× OOP) | 3,972 / 2,121 GB/s (1.87× OOP) | 500 / 232 GB/s (2.15× OOP) |
| 64 MiB | 1,914 / 918 GB/s (2.09× OOP) | 4,071 / 688 GB/s (5.92× OOP) | 232 / 232 GB/s (DRAM) |
| 96 MiB | 921 / 920 GB/s (DRAM) | 1,107 / 657 GB/s (1.69× OOP) | 232 / 232 GB/s (DRAM) |
| 128 MiB | 922 / 921 GB/s (DRAM) | 656 / 656 GB/s (DRAM) | 232 / 231 GB/s (DRAM) |

> [!NOTE]
> On RTX 4090 and L40S the FP4 producers reach 92.4% to 97.9% of D2D in the Python benchmark, which flushes L2, although the C++ micro-benchmark shows 102.2% to 113.9%. An FP4 producer reads about four times as much as it writes (256 MiB of BF16 in, 68 MiB of FP4 and scales out), and on GDDR6 and GDDR6X a read-heavy stream is slightly slower than the one-to-one copy that D2D measures. All five FP4 kernels on RTX 4090 take 404.5 to 408.6 µs (554.0 to 561.2 µs on L40S), including the two-pass Four Over Six kernel, so the limit is memory and not compute.
