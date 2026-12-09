# Results

In the tables, FH is `flash-hadamard`, HC is Meta `HadaCore` and FHT is Dao-AILab `fast-hadamard-transform`. Ratios are the speedup of `flash-hadamard`; values above 1 mean it is faster.

## HBM datacenter GPUs

| Metric (geometric mean over shared shapes unless noted) | A100 SXM4 80GB (`sm_80`, `x86_64`) | H100 SXM5 80GB (`sm_90a`, `x86_64`) | GH200 480GB (`sm_90a`, `aarch64`) | B200 192GB (`sm_100a`, `x86_64`) |
|---|---:|---:|---:|---:|
| `-gencode` added to HC / FHT | *None (both stock)* | *None (both stock)* | *None (both stock)* | *HadaCore `+sm_100`* |
| Prefill Size / Per-Iter L2 Flush | 256 / 256 MiB | 256 / 256 MiB | 256 / 256 MiB | 512 / 379 MiB |
| `torch.clone` Hardware Ceiling (BF16) | 1,618 GB/s | 2,805 GB/s | 3,359 GB/s | 6,291 GB/s |
| Cold OOP (all 24, 16..32K) vs. HC / FHT | 1.069× / 2.320× | 1.048× / 2.668× | 1.125× / 3.123× | 1.750× / 5.136× |
| Cold OOP (`dim ≥ 512`, 14) vs. HC / FHT | 1.080× / 1.346× | 1.094× / 1.376× | 1.178× / 1.596× | 1.799× / 2.635× |
| BF16 `dim=32768` (FH / HC / FHT GB/s) | 1,365 / 1,145 / 830 (1.19× / 1.65×) | 2,789 / 1,779 / 1,336 (1.57× / 2.09×) | 3,222 / 1,795 / 1,381 (1.79× / 2.33×) | 6,499 / 2,058 / 1,607 (3.16× / 4.05×) |
| FP16 `dim=32768` (FH / HC / FHT GB/s) | 1,623 / 1,176 / 840 (1.38× / 1.93×) | 2,787 / 1,861 / 1,209 (1.50× / 2.30×) | 3,236 / 1,875 / 1,262 (1.73× / 2.56×) | 6,478 / 2,121 / 1,623 (3.05× / 3.99×) |
| Cold in-place (all 24) vs. HC | 1.024× (32K: 1.34×) | 1.051× (32K: 1.61×) | 1.125× (32K: 1.81×) | 1.761× (32K: 3.16×) |
| Decode, Pure CUDA Graph (40) vs. HC / FHT | 1.543× / 1.963× | 1.615× / 1.784× | 1.608× / 1.762× | 1.615× / 1.850× |
| Decode, Raw C++ Eager (40) vs. HC / FHT | 1.362× / 1.510× | 1.383× / 1.472× | 1.449× / 1.538× | 1.322× / 1.378× |
| Decode, Public Python API (40) vs. HC / FHT | 1.214× / 1.764× | 1.238× / 1.609× | 1.304× / 2.413× | 1.194× / 1.499× |
| Hot L2 (4..64 MiB, 20) OOP vs. HC / FHT | 1.163× / 1.613× | 1.178× / 1.509× | 1.303× / 1.860× | 1.542× / 2.181× |
| Hot L2 (4..64 MiB, 20) In-Place vs. HC | 1.250× (max 1.82×) | 1.265× (max 1.80×) | 1.409× (max 2.03×) | 1.753× (max 2.49×) |
| FP32 (128..32K, 8) vs. FHT | 1.066× (max 1.29×) | 1.134× (max 1.74×) | 1.194× (max 2.06×) | 1.581× (max 3.14×) |
| Kronecker (12N..40N, 12) vs. FHT | 2.301×† (10 verified; max 3.53×) | 1.981× (max 4.06×) | 2.201× (max 4.54×) | 3.260× (max 7.16×) |

![Cold prefill throughput on the datacenter GPUs](../../_static/charts/3way_prefill_roofline.svg)

## GDDR consumer and workstation GPUs

| Metric (geometric mean over shared shapes unless noted) | RTX 3090 (`sm_86`, 82 SMs) | RTX 4090 (`sm_89`, 128 SMs) | RTX PRO 6000 WS (`sm_120a`, 188 SMs) | RTX 5090 (`sm_120a`, 170 SMs) |
|---|---:|---:|---:|---:|
| `-gencode` added to HC / FHT | *HC & FHT `+sm_86`* | *FHT `+sm_89`* | *HadaCore `+sm_120`* | *HadaCore `+sm_120`* |
| Prefill Size / Per-Iter L2 Flush | 256 / 256 MiB | 256 / 256 MiB | 512 / 384 MiB | 256 / 288 MiB |
| `torch.clone` Hardware Ceiling (BF16) | 828 GB/s | 877 GB/s | 1,430 GB/s | 1,456 GB/s |
| Cold OOP (all 24, 16..32K) vs. HC / FHT | 1.002× / 1.497× | 0.996× / 1.359× | 0.996× / 1.538× | 0.997× / 1.577× |
| Cold OOP (`dim ≥ 512`, 14) vs. HC / FHT | 1.005× / 1.068× | 0.996× / 1.008× | 0.994× / 1.000× | 0.996× / 1.004× |
| BF16 `dim=16` (FH / HC / FHT GB/s) | 828 / 831 / 104 (7.94× FHT) | 898 / 902 / 136 (6.58× FHT) | 1,446 / 1,451 / 142 (10.22× FHT) | 1,504 / 1,506 / 138 (10.92× FHT) |
| BF16 `dim=32768` (FH / HC / FHT GB/s) | 808 / 792 / 572 (1.41× FHT) | 897 / 890 / 881 (1.01×) | 1,431 / 1,458 / 1,436 (0.98×) | 1,497 / 1,511 / 1,488 (0.99×) |
| Cold in-place (all 24) vs. HC | 1.002× (32K: 1.03×) | 0.997× (32K: 1.01×) | 0.994× (32K: 0.98×) | 0.996× (32K: 0.99×) |
| Decode, Pure CUDA Graph (40) vs. HC / FHT | 1.365× / 1.862× | 1.367× / 1.853× | 1.415× / 1.916× | 1.432× / 1.890× |
| Decode, Raw C++ Eager (40) vs. HC / FHT | 1.411× / 1.620× | 1.312× / 1.386× | 1.263× / 1.293× | 1.304× / 1.539× |
| Decode, Public Python API (40) vs. HC / FHT | 1.242× / 1.880× | 1.089× / 1.778× | 1.117× / 1.586× | 1.168× / 1.689× |
| Hot L2 (4..64 MiB, 20) OOP vs. HC / FHT | 1.016× / 1.187× | 1.044× / 1.624× | 1.077× / 1.631× | 1.098× / 1.685× |
| Hot L2 (4..64 MiB, 20) In-Place vs. HC | 1.009× | 1.079× | 1.153× (max 1.74×) | 1.154× (20/20 wins, max 1.41×) |
| Kronecker (12N..40N, 12) vs. FHT | 1.577×† (11 verified; max 3.96×) | 1.029×† (11 verified; 40N: 1.28×) | 1.002× | 1.037× (40N: 1.23×) |

![Cold prefill throughput on the GDDR GPUs](../../_static/charts/3way_prefill_gddr.svg)

## Why the gap grows with memory bandwidth

The results follow the memory bandwidth of each GPU.

**On GDDR cards, memory is the limit.** With 82–188 SMs in front of 830–1,515 GB/s of memory, cold prefill at dimension 256 and above is bound by memory. flash-hadamard and HadaCore both reach 100–103% of `torch.clone` and stay within 0.994×–1.005× of each other. fast-hadamard-transform is slow at dimensions up to 128, by 6.6×–11.0× at dimension 16.

**On HBM cards, the kernel is the limit.** As bandwidth grows from 1.63 TB/s (A100) to 2.81 TB/s (H100), 3.36 TB/s (GH200) and 6.29 TB/s (B200), register use, shared memory conflicts and the number of passes start to matter:

- HadaCore slows down above dimension 4096 on Hopper. At 32K on H100 SXM5 it reaches 1,779 GB/s against 2,789 GB/s for flash-hadamard (1.57×), and on GH200 the gap is 1.79×. On B200 it is slower at every dimension: 3,843 GB/s at dimensions 16 to 512 and 2,058 GB/s at 32K, against 6,426–6,620 GB/s for flash-hadamard (1.75× in the geometric mean, 3.16× at 32K).
- fast-hadamard-transform does not use Tensor Cores and stays far below the memory rate: 1,209–1,622 GB/s at 32K, which is 2.09×–4.05× behind flash-hadamard.

**Small-batch decode.** Even where prefill is bound by memory, CUDA Graph decode at 1, 4, 16 and 64 rows is 1.36×–1.62× faster than HadaCore and 1.76×–1.96× faster than fast-hadamard-transform on all 8 GPUs. A small batch is split across blocks, so a single row still uses every SM.

![Decode latency and non-power-of-two sizes](../../_static/charts/3way_decode_and_kron.svg)

## Where the other libraries tie or win

These are the cases where HadaCore or fast-hadamard-transform ties with flash-hadamard (0.98×–1.02×) or is faster (below 0.98×):

- **Cold prefill on GDDR cards, dimension 128 and above.** Memory is saturated, and flash-hadamard and HadaCore tie on RTX 3090, RTX 4090, RTX PRO 6000 WS and RTX 5090. On RTX PRO 6000 WS at 32K, HadaCore is about 1.8–2.2% faster (1,458 against 1,431 GB/s).
- **H100 SXM5 at dimensions 16, 32 and 64.** flash-hadamard reaches 2,767–2,867 GB/s, above `torch.clone` (2,722–2,792 GB/s), and HadaCore is about 1.8–2.8% faster (0.972×–0.982×). From dimension 128 to 4096 the two tie at the memory rate (0.99×–1.00×).
- **CUDA Graph decode at dimension 1024 with 16 and 64 rows.** This was a loss on the backends other than Hopper until small batches were changed to launch one warp per block. Since then A100 SXM4 wins all 40 decode shapes (at least 1.049× against HadaCore and 1.131× against fast-hadamard-transform) and RTX 5090 loses none (at least 0.986× and 1.029×). RTX 3090, RTX 4090, RTX PRO 6000 WS and B200 have not been measured again, so their rows above still show the earlier dispatch.
- **Dimension 4096 with the tensor in L2 on `sm_120a`, 8–64 MiB.** This was a loss until the kernel was changed to write whole sectors. On RTX 5090 the in-place transform went from 2,866–3,535 GB/s (0.65×–0.69×) to 4,315–5,417 GB/s (1.02×–1.09×). The out-of-place case at 64 MiB, where the two buffers no longer fit in L2, is still about 4.6–5.0% slower than both other libraries. The RTX PRO 6000 WS row above was measured before the change.
- **Kronecker `12N` in FP32, dimension 12288.** fast-hadamard-transform has a dedicated kernel for this case, which is 5–16% faster on A100 (0.945×), H100 (0.928×), GH200 (0.944×) and B200 (0.837×). In BF16 and FP16 on verified Hopper/Blackwell GPUs, flash-hadamard is faster across `12N..40N` (1.47×–7.16×); † see [Autograd and Accuracy](./accuracy.md#non-power-of-two-sizes-and-autograd) for the flagged `12N` FP16/BF16 parity discrepancy on A100/RTX 3090/RTX 4090 (excluded from the verified Kronecker geomeans above pending `sm_80`/`sm_86`/`sm_89` FP64-oracle re-verification).
