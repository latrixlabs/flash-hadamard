# Blackwell Kernels

Blackwell comes in three hardware tiers that differ in shared memory, clusters, memory type and Tensor Core instructions: desktop and workstation GPUs with GDDR7 (`sm_120a`), the DGX Spark with unified memory (`sm_121a`), and datacenter GPUs with HBM3e (`sm_100a` for B200, `sm_103a` for B300). Each tier has its own backend.

## Hopper and Blackwell compared

| Feature | Hopper (`sm_90a`, GH200) | Blackwell RTX (`sm_120a`, RTX 5090 / PRO 4000–6000) | DGX Spark (`sm_121a`, GB10) | B200 (`sm_100a`) | B300 (`sm_103a`) |
|---|---|---|---|---|---|
| Compute Capability | 9.0 | 12.0 | 12.1 | 10.0 | 10.3 |
| SMs / Memory | 132 SMs / 96 GiB HBM3e | 70–188 SMs / 24–96 GiB GDDR7 | 48 SMs / 121.6 GiB unified LPDDR5X | 148 SMs / 180 GiB HBM3e | 148 SMs / 267.7 GiB HBM3e |
| L2 Cache | 60 MiB | 48–128 MiB | 24 MiB | 126.5 MiB | 126.5 MiB |
| Shared memory per block | 227 KiB | 99 KiB opt-in (48 KiB default) | 99 KiB opt-in (48 KiB default) | 228 KiB | 228 KiB |
| Clusters | Yes (2x..8x) | No | No | Yes (2x..16x, 2SM MMA) | Yes (2x..16x, 2SM MMA) |
| Tensor Core instructions | `wgmma` + `mma.sync` | `mma.sync` (`m16n8k16/k32/mxf4nvf4`) | `mma.sync` (`m16n8k16/k32/mxf4nvf4`) | `tcgen05` + TMEM + `mma.sync` | `tcgen05` (enhanced FP4) + TMEM |
| FP64 rate | 1:2 (`DMMA`) | 1:64 SIMT (avoid `double`) | 1:64 SIMT (avoid `double`) | 1:2 | Datacenter FP64 |
| Hardware FP4 and UE8M0 conversion | No (software E2M1) | Yes (`cvt.e2m1x2`, `cvt.ue8m0x2`) | Yes (`cvt.e2m1x2`, `cvt.ue8m0x2`) | Yes | Yes |

## Hardware quantization instructions

Source: `common/blackwell_ptx.cuh`.

On Blackwell the quantization kernels use hardware conversion instructions instead of bit manipulation. The code is guarded by `FHAD_HAS_BLACKWELL_FP4_PTX` (`__CUDA_ARCH__ >= 1000 && (__CUDA_ARCH_SPECIFIC__ || __CUDA_ARCH_FAMILY_SPECIFIC__)`).

- **FP4** (`pack_e2m1x2_f32`, `pack_e2m1x8_f32`). `cvt.rn.satfinite.e2m1x2.f32` packs 8 scaled `float` values into one 32-bit word in 4 instructions.
- **UE8M0 scales** (`ue8m0_rp_f32`, `ue8m0_rz_f32`). `cvt.rz.satfinite.ue8m0x2.f32` applied to `peak * 0.25f` gives the OCP MX scale, `floor(log2(peak)) - 2`. `cvt.rp.satfinite.ue8m0x2.f32` gives the cuDNN MXFP4 scale, `ceil(log2(peak / 6))`, and the DeepSeek FP8 scale, `ceil(log2(peak / 448))`. For `sc_u8 == 254` the reciprocal is the subnormal $2^{-127}$ (`0x00400000u`), which is handled as a special case.
- **FP8** (E4M3). `__nv_cvt_float2_to_fp8x2(..., __NV_SATFINITE, __NV_E4M3)` emits 4 `cvt.rn.satfinite.e4m3x2.f32` per 8 elements.

## The 128×4 scale layout

Source: `common/swizzle_128x4.cuh`.

The block-scaled GEMMs on Blackwell (`tcgen05` on `sm_100a` and `sm_103a`, `mma.sync.aligned.kind::mxf4nvf4` on `sm_120a`) read their scales in the layout of CUTLASS `Sm1xxBlockScaledConfig::SfKMajorAtom`: 512-byte tiles that cover 128 rows × 4 scale groups. With `scale_layout="blackwell_swizzled_128x4"`, a producer writes its scales in this layout directly, so no extra kernel has to reorder them.

- The buffer has shape `[round_up(M, 128), round_up(K / group_size, 4)]`, padded with zeros.
- The byte offset of the scale for row `m` and group `k`, with `k_tiles = ceil(num_groups / 4)`, is:

$$\text{offset}(m, k) = \left(\left(\lfloor m / 128 \rfloor \cdot k_{\text{tiles}} + \lfloor k / 4 \rfloor\right) \ll 9\right) \;\big|\; ((m \bmod 32) \ll 4) \;\big|\; (\lfloor (m \bmod 128) / 32 \rfloor \ll 2) \;\big|\; (k \bmod 4)$$

## Desktop and workstation kernels

Source: `cpp/flash_hadamard/kernels/sm120a/`.

The `sm_120a` kernels use no clusters and at most 96 KiB of shared memory, and keep FP64 out of hot loops. Small and medium transforms and the quantization producers run on warp-level Tensor Cores (`mma.sync.aligned.m16n8k16`), which keeps the power-limited cards memory-bound: the 300W Max-Q and the 135–145W RTX PRO 4000.

| File | Contents |
|---|---|
| `mma_primitives.cuh` | Warp-level `mma.sync.aligned.m16n8k16` helpers: `sylvester_mma_ps<T, N, First>` for `N ∈ {16..256}`, `mma_hN_from_raw`, `pack_ab_scaled`, 128-bit loads and stores, and `fwht8` in registers |
| `dispatcher.cu` | Tensor Core kernels without shared memory for small rows (`sm120_warp_mma_small_kernel`, 16..256) and medium rows (`sm120_warp_mma_row_kernel`, 512..2048), and dispatch to the larger transforms and the block kernels |
| `pow2_packets.cuh` | `bf16/fp16` 4096..65536: blocks exchange Tensor Core packets by column slices, within 96 KiB of shared memory |
| `pow2_carry64k.cuh` | 65536 `bf16` in one pass within 99 KiB of shared memory (100.1% D2D) |
| `pow2_rank8192.cuh` / `pow2_sector.cuh` | Transforms that finish in registers, for tensors that fit in the 48–128 MiB L2 (5,449–6,924 GB/s in place at 8192) |
| `pow2_decode_grid.cuh` | Small-batch decode split across blocks (1.23–4.09 µs C++, 2.43–3.53 µs eager, `b=1..16`, 4K..32K) |
| `pow2_float.cuh` | FP32: warp kernels without shared memory (128..1024), register slabs (2048..32768) and 65536 in one pass (99.5%–101.7% D2D) |
| `kron_launch.cu` / `kron_native.cuh` / `kron_float.cuh` | Kronecker transforms on Tensor Cores in one block (`dao 12/20/28/28(28672)/40`, `quarot 28/36`, `ct 76/224`, `quip 116`) and an FP32 path (97.8%–101.9% D2D) |
| `block_dense.cuh` | Dense 32×32 block kernel on Tensor Cores (`ct:32`, 1,524 GB/s = 100.1% D2D) |
| `fused.cu` | `sm120_fused_rank4096_kernel` (128 threads, 8 KiB of shared memory) and `sm120_fused_pow2_kernel` (up to dimension 8192, 33.3 KiB), with hardware conversion and the 128x4 layout (101.9%–105.2% D2D, also on the 300W Max-Q and the 145W RTX PRO 4000) |
| `rmsnorm_quant.cu` | Tensor Core producers without shared memory (`H32->MXFP4`, `H128->FP8`, `H128->NVFP4`, `H16->NVFP4 Four Over Six`), and `Residual+RMSNorm+H128->FP8` with the row cached in shared memory (<= 96 KiB, `K <= 49152`) for all 4 scale layouts (100.3%–108.9% D2D) |

## DGX Spark GB10

Source: `cpp/flash_hadamard/kernels/sm121a/`.

DGX Spark pairs 20 Grace cores with a 48-SM GPU of compute capability 12.1. The two share 121.6 GiB of LPDDR5X, and the GPU has 24 MiB of L2. The `sm120a/` sources are compiled again for `sm_121a`, and `sm121a/` adds its own 64K transforms in `pow2_gb10.cuh`:

- The 64K kernels inherited from `sm120a/` use 256 threads and about 250 registers per thread, which leaves memory under-used on 48 SMs. `fp32_65536` reached 216.1 GB/s, 96.4% of D2D, the only one of 65 benchmark cases below 98%.
- `float_full64k_512` uses 512 threads, 96 KiB of shared memory and 128 registers per thread. It reads with 64-bit loads (`ld.global.v2.f32`) and writes with streaming stores (`st.global.cs.v4.f32`), so that 256 KiB output rows do not evict incoming data from L2. `fp32_65536` reaches 223.2 GB/s, 99.5% of D2D.
- `rank_pow2_64k_512<bf16/fp16>` does the same for the 16-bit types in one pass, with 106 registers per thread: 227.2 GB/s for `fp16_65536` (101.2% of D2D) and 225.7 GB/s for `bf16_65536` (100.6%).

Next: [Blackwell Benchmarks](../performance/blackwell-benchmarks.md).
