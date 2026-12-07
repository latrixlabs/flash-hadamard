# DGX Spark GB10

Measured on an NVIDIA DGX Spark: GB10 with 20 Grace cores, 48 SMs, 24.0 MiB of L2 and 121.6 GiB of LPDDR5X shared by the CPU and the GPU. In the tables, D2D is the throughput of `cudaMemcpyAsync` on the same GPU, and percentages are relative to it. On this system, the build has no register spills, the three `compute-sanitizer` tools report no errors, and the Python tests, C++ tests and examples pass.

## Roofline, producers and NVFP4 GEMM

| Workload (256 MiB, 128 MiB L2 flush, unless noted) | DGX Spark GB10 (`sm_121a`) | % D2D / Notes |
|---|---:|---|
| `cudaMemcpyAsync` (D2D) | 224.4 GB/s (2,393 µs) | Unified LPDDR5X DRAM baseline |
| Cases at 98.0% of D2D or above (of 65) | 65 / 65 | 64 / 65 before `sm121a/pow2_gb10.cuh` |
| `pow2 bf16` 128..32768 / 65536 | 237.0 – 245.1 / 225.7 GB/s | 100.6% – 108.5% D2D (`rank_pow2_64k_512`, 106 regs) |
| `pow2 fp16` 128..32768 / 65536 | 235.4 – 244.9 / 227.2 GB/s | 101.2% – 109.1% D2D (`rank_pow2_64k_512`, 106 regs) |
| `pow2 fp32` 128..32768 / 65536 | 227.1 – 246.8 / 223.2 GB/s | 99.5% – 110.0% D2D (64K was 216.1 GB/s before the 512-thread kernel) |
| C++ / Eager Decode `b=1` (4K / 16K / 32K) | 1.86 / 1.85 / 4.10 µs (3.41–3.59 µs eager) | 3.79 µs (20.20×) eager DeepSeek `Res+RMS+H128→FP8` |
| All 10 Kronecker Catalogs (`dao/quarot/ct`) | 224.5 – 247.6 GB/s | 100.3% – 110.3% Roofline |
| `vllm_h32_mxfp4` / `nvfp4_h128` / `ds_h128_fp8` (C++) | 252.1 / 251.7 / 244.2 GB/s | 108.8% – 112.4% D2D (`nvfp4_h16_4o6`: 246.1 GB/s) |
| `ds_rms_h128_fp8_mn_7168` / `fused_mxfp4_4096` | 229.3 / 242.0 GB/s | 14.95× faster vs unfused PyTorch |
| RoPE NeoX H64..H256 / FP8 / MXFP4 / NVFP4 | 225.2 – 239.3 GB/s | 98.2% – 104.3%, 20.65× faster FP8 vs unfused |
| MoE BF16 / FP8 / H32→MXFP4 / full2048 | 282.9 / 327.5 / 393.8 / 336.8 GB/s | 123% – 172%, 14.94× faster vs unfused |
| `CC 12.1` `NVFP4(H128)` GEMM (4K / 8K) | 221 TF/s (2.82×) / 242 TF/s (2.67×) | vs BF16 78 / 90 TF/s (`SWIZZLE_32_4_4`) |
| `CC 12.1` `NVFP4(4o6)` GEMM (4K / 8K) | 219 TF/s (2.79×) / 242 TF/s (2.68×) | `cos = 0.9925` (Four-Over-Six) |

## L2 cache sweep

BF16, dimension 8192, in place against out of place.

GB10's L2 is about five times faster than its LPDDR5X memory. At 8 MiB the in-place transform is 3.04× faster than out of place (1,078.8 GB/s, 4.81× the memory rate). From 12 to 24 MiB, where only the in-place buffer still fits in L2, it is 1.51× to 1.65× faster. From 32 MiB on, both run at the memory rate of 237 to 240 GB/s.

| Tensor Size | Cold IP (GB/s) | Cold OOP (GB/s) | Hot L2 IP (GB/s) | Hot L2 OOP (GB/s) | Hot IP / Cold IP |
|---:|---:|---:|---:|---:|---:|
| 2 MiB | 154.0 | 151.7 | 562.5 | 500.3 | 3.65× |
| 4 MiB | 181.8 | 177.6 | 868.0 | 353.3 | 4.77× |
| 8 MiB | 230.4 | 215.4 | 1,078.8 (1.08 TB/s) | 354.5 | 4.68× (3.04× vs OOP) |
| 12 MiB | 212.3 | 210.0 | 403.7 | 236.0 | 1.90× |
| 16 MiB | 259.9 | 257.9 | 384.8 | 279.5 | 1.48× |
| 24 MiB | 221.3 | 217.6 | 356.2 | 236.3 | 1.61× |
| 32 MiB | 226.8 | 224.4 | 240.0 | 238.9 | 1.06× (DRAM cliff) |
| 256 MiB | 236.1 | 236.6 | 237.4 | 238.4 | 1.01× |

## Unified memory zero-copy

`fhad::launch_hadamard_pow2`, BF16, dimension 8192.

The CPU fills a buffer in the shared memory and the GPU transforms it in place, without a `cudaMemcpy`. Applying the transform twice returns the input to within 0.0078, one BF16 rounding step.

| Working Set | Device-Local (`cudaMalloc`) | Zero-Copy Managed (`cudaMallocManaged`) | Mapped Pinned (`cudaHostAllocMapped`) | Discrete (`H2D + Kernel + D2H`) | Zero-Copy Speedup |
|---:|---:|---:|---:|---:|---:|
| 16 MiB | 200.53 GB/s | 202.92 GB/s (101.2%) | 214.69 GB/s | 48.01 GB/s | 4.23× |
| 64 MiB | 226.78 GB/s | 221.80 GB/s (97.8%) | 213.43 GB/s | 47.57 GB/s | 4.66× |
| 256 MiB | 228.13 GB/s | 229.86 GB/s (100.8%) | 217.22 GB/s | 47.33 GB/s | 4.86× |
