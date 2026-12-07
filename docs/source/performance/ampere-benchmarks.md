# Ampere Benchmarks

Ampere has two targets: `sm_80` for the datacenter cards (A100, A30) and `sm_86` for the workstation and consumer cards (RTX A6000, A40, A10, RTX 3090). Both run the kernels in `cpp/flash_hadamard/kernels/sm80/`; `sm86/backend.cu` registers them for `sm_86`.

The results below were measured on an A100 SXM4 80GB, an RTX 3090 and an A40, with CUDA 13.5 and PyTorch 2.15. In the tables, D2D is the throughput of `cudaMemcpyAsync` on the same GPU, and percentages are relative to it. On all three GPUs, the build has no register spills, the three `compute-sanitizer` tools report no errors, and the Python tests, C++ tests and examples pass.

## Design

Ampere has the same warp-level Tensor Core instruction as the Blackwell RTX cards (`mma.sync.aligned.m16n8k16` for FP16 and BF16). Its kernels differ from the newer backends in four ways:

- **Instruction set.** No clusters, no TMA, and none of the packed BF16 or FP32 arithmetic that Hopper and Blackwell add. Hot loops avoid FP64, which runs at 1/64 of the FP32 rate on `sm_86`.
- **Shared memory.** `sm_80` allows 164 KiB per block and `sm_86` 99 KiB; the limit is read once per device. On A100, the 64K transform for BF16 and FP16, the 32K and 64K transforms for FP32, and RMSNorm up to width 81,920 use 128 KiB of shared memory. On `sm_86` the same kernels stay under 96 KiB and RMSNorm supports widths up to 49,152. The shared memory carveout is set to 100 there, which fits two 512-thread blocks per SM for `ds_rms_h128_fp8_mn (18432)`: 2.03× faster on RTX 3090 and 1.71× on A40.
- **ECC memory.** The kernels for dimensions 4K to 64K write whole 16-byte sectors (`STG.128`). Strided 4-byte stores cause a read-modify-write on memory with ECC. This raised BF16 on A40 at 4K, 16K and 32K from 79–90% to 101.2%–102.3% of D2D, and on A100 at 4K and 16K to 103.6% and 100.5%.
- **Software FP8.** Ampere has no hardware FP8 conversion; it arrives with `sm_89`. `common::f32_to_fp8_e4m3` in `common/blackwell_ptx.cuh` converts in ten instructions without branches, and matches the hardware conversion for all 4,294,967,296 FP32 bit patterns. Ada, Hopper and Blackwell keep the hardware instruction.

## Results

Working sets are 256 MiB, with a 128 MiB L2 flush before each measurement.

| Workload (256 MiB L2-flushed unless noted) | A100 SXM4 80GB (`sm_80`, 108 SM, 40M L2, 275W cap) | RTX 3090 (`sm_86`, 82 SM, 6M L2, 370W) | A40 (`sm_86`, 84 SM, 6M L2, 300W ECC) |
|---|---:|---:|---:|
| Spills / sanitizer hazards / pytest / C++ tests / examples | 0 / 0 / 98 / 18 / 5 | 0 / 0 / 98 / 18 / 5 | 0 / 0 / 98 / 18 / 5 |
| `cudaMemcpyAsync` (D2D) | 1,690.9 GB/s (317.5 µs) | 842.4 GB/s (637.3 µs) | 553.8 GB/s (969.5 µs) |
| Cases at 98.0% of D2D or above (of 65) | 34 / 65 (64 FP32 ALU/SM SW-FP4/8 ceiling) | 59 / 65 | 64 / 65 (only SW 4o6 <98%) |
| `pow2 bf16` 128..16384 (Py) | 1,700 – 1,752 GB/s (100.5–103.6%) | 839 – 844 GB/s (99.7–100.3%) | 555 – 563 GB/s (100.4–101.7%) |
| `pow2 bf16` 32768 / 65536 (C++) | 1,475 / 1,463 GB/s (87.2 / 86.5%) | 836.5 / 831.2 GB/s (99.3 / 98.7%) | 565.9 / 556.9 GB/s (102.2 / 100.6%) |
| `pow2 fp16` 128..32768 / 65536 | 1,670–1,749 / 1,520 GB/s (98.7–106.7%) | 838–844 / 828 GB/s (98.3–100.3%) | 555–567 / 562 GB/s (100.3–102.5%) |
| `pow2 fp32` 128..16384 / 32K–64K | 1,690–1,756 / 1,464–1,527 GB/s | 840–843 / 820–826 GB/s | 562–567 / 556–562 GB/s (100.5–102.4%) |
| C++ Decode `b=1` (4K / 16K / 32K) | 3.05 / 3.73 / 7.54 µs | 3.22 / 3.24 / 4.75 µs | 3.30 / 3.35 / 5.08 µs |
| Kronecker Catalogs (`dao 12..40`, `quarot 28/36`, `ct`) | 1,330 – 1,699 GB/s (`dao:28 28K = 101.4%`) | 796 – 840 GB/s (`ct:224` 438) | 547 – 570 GB/s (`ct:224` 491) |
| `ds_h128_fp8_mn (7168)` (C++ / Py) | 1,431 / 1,316 GB/s (84.6% SW-FP8) | 831.8 / 829.4 GB/s (98.7%) | 551.1 / 548.8 GB/s (99.5%) |
| `ds_rms_h128_fp8_mn (7168)` (C++ / Speedup) | 1,678.5 GB/s (99.3%, 30.58× decode) | 840.5 GB/s (99.8%, 15.88× / 29.6× dec) | 558.2 GB/s (100.8%, 15.90× / 30.1× dec) |
| `ds_rms_h128_fp8_mn (18432)` (C++ / Py) | 1,001.6 / 888.7 GB/s | 798.0 / 812.4 GB/s (96.4%, +2.03×) | 550.8 / 552.5 GB/s (99.8%, +1.71×) |
| `vllm_h32_mxfp4` / `nvfp4_h128` (C++) | 988.0 / 929.8 GB/s (SW-FP4 ALU ceiling) | 864.3 / 863.6 GB/s (102.6%) | 587.8 / 588.4 GB/s (106.1% / 106.2%) |
| `fused_fp8 / mxfp4 / nvfp4 (4096)` | 1,246 / 832 / 811 GB/s | 840.0 / 827.4 / 794.0 GB/s (94–100%) | 565.1 / 583.1 / 584.1 GB/s (102–105%) |
| RoPE Interl. / NeoX H64..256 BF16 | 1,540 – 1,706 GB/s (98.4–109.0%) | 837.0 – 839.6 GB/s (99.6–99.9%) | 555.1 – 559.1 GB/s (100.5–101.2%) |
| RoPE NeoX H128 → FP8 / MXFP4 / NVFP4 | 1,050 (15.3×) / 843 / 729 GB/s | 842.6 (21.5×) / 859.7 / 738.5 GB/s | 566.7 (21.6×) / 586.1 / 586.1 GB/s |
| MoE BF16 / FP8 / H32→MXFP4 / full2048 | 2,008 / 1,315 (8.9×) / 1,097 / 1,187 GB/s | 888 / 948 (12.6×) / 984 / 932 GB/s | 601 / 652 (13.1×) / 677 / 646 GB/s |

> [!NOTE]
> On A100 the producers that quantize in software stay below the 1,691 GB/s memory ceiling, while RTX 3090 and A40 reach 98% to 106% of theirs. A100 has 64 FP32 and INT32 units per SM at 1.41 GHz, about 9.75 T operations per second against 35.6 T on RTX 3090. At 988 GB/s, `vllm_h32_mxfp4` spends 24.6 cycles per element on the H32 transform and the software E2M1 and UE8M0 quantization, which uses all of the arithmetic A100 has.
