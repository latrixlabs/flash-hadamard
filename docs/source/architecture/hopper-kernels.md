# Hopper Kernels

The Hopper kernels are in `cpp/flash_hadamard/kernels/sm90a/`: 4 translation units and 38 headers. They use Hopper's Tensor Cores, TMA, warpgroup MMA (`wgmma`) and thread block clusters with distributed shared memory.

## Kernel families

### Power-of-two Sylvester

Source: `dispatcher.cu`.

| Dimension | Headers | Mechanism |
|---|---|---|
| 1..128 (`fp16/bf16/fp32`) | `simt_radix.cuh`, `walsh_stages.cuh`, `walsh_tiles.cuh` | Warp shuffles and butterflies in registers, without shared memory, with 128-bit loads and stores |
| 256..16384 (`fp16/bf16`) | `mma_warp.cuh`, `mma_slab.cuh`, `decode_slab.cuh` | Tensor Core packets of 4 `mma.sync.aligned.m16n8k16` per warp, without shared memory; split slabs for small-batch decode (1.6–2.6 µs) |
| 32768 (`fp16/bf16`) | `tma_matrix.cuh`, `mma_slab.cuh` | TMA (`cp.async.bulk`) with `ldmatrix.trans` and `stmatrix` into 64 KiB of swizzled shared memory |
| 65536 (`fp16/bf16`) | `mma_cluster.cuh` | A cluster of 2 blocks shares the 128 KiB row through distributed shared memory (`mapa.shared::cluster`) |
| 65536 (`fp32`) | `fp_carry.cuh`, `long_team.cuh` | One block with 224 KiB of shared memory and split TMA transfers, so the row passes through memory once (3,056 GB/s) |

### Kronecker catalogs

Source: `kron_launch.cu`.

| Target | Headers | Mechanism |
|---|---|---|
| `dao:12/20/28/40`, `quarot:28/36` (`fp16/bf16`) | `kron_regtile.cuh`, `kron_tile.cuh`, `kron_chain.cuh` | Outer factor $H_q$ on Tensor Cores with register tiles, fused with the inner transform $H_{2^r}$ (`quarot:36` at 18432 = 36×512: 3,267 GB/s) |
| Large outer factors (`quip:116`, `ct:76`, `ct:224`) | `kron_tma_batch.cuh`, `kron_tma_row.cuh`, `kron_wg.cuh` | TMA and warpgroup MMA (`wgmma`) for the outer factor in batches, then the inner stages (3,143–3,172 GB/s) |
| `fp32` Kronecker (`dao:12/20/28/40`) | `kron_double.cuh`, `kron_dvector.cuh` | FP64 Tensor Core MMA (`mma.sync.aligned.m8n8k4.f64`), which keeps `fp32` exact where TF32 would truncate (2,078–3,281 GB/s) |

### Block-diagonal and fused transforms

Source: `dispatcher.cu`, `fused.cu`.

| Target | Headers | Mechanism |
|---|---|---|
| Block Sylvester (2..65536; Tensor Core packets for 16..256) and dense blocks (`ct:32`, WUSH) | `block_sylvester.cuh`, `block_dense.cuh` | Tensor Core packets and dense matrix tiles per warp, without shared memory (3,365–3,462 GB/s) |
| Fused `SwiGLU + Rad + Permute + H_N` | `fused_packets.cuh`, `fused_quant.cuh`, `group_quant.cuh`, `fp8_quartet.cuh` | The prologue is evaluated in registers before the transform stages, in one pass (3,464 GB/s, 3.97× over the unfused sequence) |
| Fused full-row `H_4096 → FP8 (g=128) / MXFP4 / NVFP4` | `fused_wg64.cuh`, `fused_high128.cuh` | Double-buffered TMA feeds `wgmma` 64x64x16 with the normalized $H_{64}$ held in registers, followed by a warp-local transpose and the quantization step (3,272 / 2,782 / 2,762 GB/s) |

### Quantization producers

Source: `rmsnorm_quant.cu`.

Four designs bring the single-pass producers close to GH200's memory rate.

1. **Eight rows per Tensor Core instruction** (`octet_mma.cuh`, `octet_h128.cuh`, `nv_octet.cuh`). 8 input rows go into the 8 columns of the B operand of `mma.sync.aligned.m16n8k16`. The RMSNorm weights $\gamma$ go into the A operand, with the Walsh signs applied by flipping sign bits at compile time (`w ^ ((__popc(g & t) & 1) * 0x80008000u)`). One instruction then does the RMSNorm weighting and $H_{16}$ without TF32 rounding, and $H_8$ butterflies in registers complete the transform. `ds_h128_fp8_mn_7168` reaches 3,565 GB/s, 99.7% of D2D.
2. **Quantizing before the norm is known** (`octet_latescale.cuh`). With `deepgemm_mn_major` FP32 scales, the per-row RMSNorm factor $\alpha = 1/\text{RMS}(x)$ cancels inside the FP8 quantizer:

   $$\frac{\alpha \, y_i}{\max_j |\alpha y_j| / 448} = \frac{448 \, y_i}{\max_j |y_j|}$$

   `deepgemm::late` therefore writes the FP8 bytes while the RMS of the row is still being reduced, without dynamic shared memory, and writes the scale afterwards. Residual add, RMSNorm, H128 and FP8 run at 3,287 GB/s, 91.9% of D2D.
3. **MXFP4 in 26 registers** (`block_fp4.cuh`, `block_vectors.cuh`, `packed_e2m1.cuh`). `block_fp4::vector_flat` computes H32 and MXFP4, with OCP MX or cuDNN rounding, in 26 registers per thread and without dynamic shared memory. It reaches 3,414 GB/s, 95.5% of D2D.
4. **Lookup tables for Four Over Six** (`four_six_affine.cuh`). When `global_scale` is a power of two, every E2M1 level and midpoint of the two candidates $b_6$ and $b_4$ falls on an integer grid. A `constexpr` table then returns both E2M1 nibbles and the difference in absolute error, $A u + B$, in one lookup, without dequantizing. Other values of `global_scale` take an exact FP64 path. `nvfp4_h16_4o6_mae` runs at 1,604 GB/s.

## Nsight Compute audit

Measured on GH200 480GB with CUDA 13.4, on 256 MiB tensors. DRAM SOL and SM SOL are the memory and SM throughput that Nsight Compute reports, as a percentage of their peak. D2D is the throughput of `cudaMemcpyAsync`.

| Workload | Kernel | DRAM SOL | SM SOL | Active Warps | Regs/Thr | Dyn SMEM |
|---|---|---:|---:|---:|---:|---:|
| `ds_h128_fp8_mn_7168` | `deepgemm::plain<bf16>` | 89.29% | 48.24% | 52.02% | 48 | 0 B |
| `pow2_bf16_4096` | `packet_warp<bf16, 4096, 4>` | 86.07% | 22.21% | 16.35% | 148 | 0 B |
| `vllm_h32_mxfp4_ocp_7168` | `block_fp4::vector_flat<bf16, 32, 1, 4>` | 83.60% | 76.07% | 90.24% | 26 | 0 B |
| `pow2_bf16_32768` | `tma_h16<bf16, 2048, 8>` | 82.66% | 27.30% | 23.64% | 112 | 65.8 KB |
| `ds_rms_h128_fp8_mn_7168` | `deepgemm::late<bf16, 3, 56, 14>` | 81.79% | 31.99% | 43.03% | 72 | 0 B |
| `fused_fp8_g128_bf16_4096` | `wg64_rows<bf16, 1, 8>` | 81.67% | 58.33% | 29.78% | 82 | 0 B |
| `ds_rms_h128_fp8_mn_18432` | `deepgemm::late<bf16, 2, 144, 16>` | 80.51% | 53.83% | 47.29% | 64 | 0 B |
| `quarot36_bf16_18432` | `kron_reg_rows<bf16, 36, 512, 12, 1>` | 79.67% | 35.17% | 55.43% | 54 | 39.2 KB |
| `pow2_bf16_65536` | `slab_pair<bf16, 8>` (Cluster DSMEM) | 75.37% | 26.43% | 23.71% | 104 | 65.5 KB |
| `ds_rms_h128_fp8_ue8m0_7168` | `deepgemm::staged<bf16, 7, 56, 1, 16>` | 74.02% | 29.97% | 47.80% | 64 | 114.7 KB |
| `nvfp4_h128_gscale_7168` | `nv_octet::packets<bf16>` | 70.24% | 72.88% | 40.10% | 72 | 0 B |
| `fused_mxfp4_bf16_4096` | `wg64_rows<bf16, 2, 8>` | 68.90% | 66.65% | 35.09% | 79 | 0 B |
| `fused_nvfp4_bf16_4096` | `wg64_rows<bf16, 3, 8>` | 68.24% | 70.28% | 29.73% | 90 | 0 B |
| `nvfp4_h16_4o6_mae_4096` | `joint46::packets<bf16, 2, 8>` | 39.57% | 75.18% | 52.97% | 56 | 0 B |

> [!NOTE]
> `Dyn SMEM` is `launch__shared_mem_per_block_dynamic` from `ncu`. `wg64_rows` shows 0 B because its 32 KiB of TMA staging and transpose buffers are static `__shared__` arrays.

Next: [Hopper Benchmarks](../performance/gh200-benchmarks.md).
