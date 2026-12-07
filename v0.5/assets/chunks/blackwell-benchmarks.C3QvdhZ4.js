const e=`# Blackwell Benchmarks

<PageCards parent="/performance/blackwell-benchmarks" />

## Summary

The Blackwell results come from twelve GPUs, measured with CUDA 13.5 and PyTorch 2.15:

- Datacenter, HBM3e: GB300, B300, GB200 and B200.
- Workstation and desktop, GDDR7: RTX PRO 6000 (Workstation, Server and Max-Q editions), RTX PRO 5000, RTX PRO 4500, RTX PRO 4000 and RTX 5090.
- Unified memory, LPDDR5X: DGX Spark GB10.

In the tables, D2D is the throughput of \`cudaMemcpyAsync\` on the same GPU, and percentages are relative to it. On all twelve GPUs, the build has no register spills, the three \`compute-sanitizer\` tools report no errors, and the Python tests, C++ tests and examples pass.

The table compares the four datacenter GPUs on 512 MiB working sets. The pages linked above have the full results for each GPU.

| Workload (512 MiB L2-flushed unless noted) | NVIDIA GB300 (\`sm_103a\`, \`aarch64\`, 152 SM, 250G) | NVIDIA B300 SXM6 (\`sm_103a\`, \`x86_64\`, 148 SM, 268G) | NVIDIA GB200 (\`sm_100a\`, \`aarch64\`, 152 SM, 184G) | NVIDIA B200 (\`sm_100a\`, \`x86_64\`, 148 SM, 180G) |
|---|---:|---:|---:|---:|
| \`cudaMemcpyAsync\` (D2D) | 6,233.2 GB/s | 6,763.8 GB/s | 6,889.8 GB/s | 6,688.1 GB/s |
| \`pow2 bf16\` 128..32,768 (C++ / Py) | 6,281–6,361 GB/s (101–102%) | 6,817–6,952 GB/s (101–103%) | 7,044–7,171 GB/s (102–104%) | 6,831–7,030 GB/s (102–105%) |
| \`pow2 bf16\` 65536 (C++) | 5,411.3 GB/s (86.8%) | 5,241.5 GB/s (77.5%) | 5,431.4 GB/s (78.8%) | 5,124.5 GB/s (76.6%) |
| Tensor in L2, 2048×8192 (\`bf16/fp16\`) | 7,430.6 GB/s (9.03 µs) | 7,239.9 GB/s (9.27 µs) | 7,401.7 GB/s (9.07 µs) | 6,992.1 GB/s (9.60 µs) |
| C++ Decode \`b=1\` (4K / 16K) | 1.68 / 2.13 µs | 1.73 / 2.20 µs | 1.97 / 2.18 µs | 2.38 / 2.38 µs |
| \`ds_h128_fp8_mn\` / \`ds_rms_h128_fp8_mn\` (C++) | 5,624 / 5,437 GB/s (16.6×) | 5,688 / 5,440 GB/s (16.1×) | 5,849 / 5,611 GB/s | 5,644 / 5,368 GB/s (16.1×) |
| \`vllm_h32_mxfp4\` / \`nvfp4_h128\` (C++) | 4,600 / 4,839 GB/s | 4,482 / 4,751 GB/s | 4,666 / 4,935 GB/s | 4,440 / 4,720 GB/s |
| Interl. BF16 / NeoX FP8 | 6,086 (100.3%) / 3,410 GB/s (17.7×) | 6,285 / 3,283 GB/s (16.8×) | 6,461 (10.8×) / 3,399 GB/s (17.1×) | 6,008 / 2,477 GB/s |
| \`blackwell_mxfp4_linear\` (4K / 8K) | 3,675 (2.24×) / 3,768 TF/s (2.08×) | 3,348 (2.11×) / 3,759 TF/s (2.11×) | 3,688 (2.32×) / 3,658 TF/s (2.18×) | 3,218 TF/s (2.04×, 4K) |
| \`blackwell_nvfp4_linear\` (\`H128 / 4o6\`, 8K) | 2,562 / 2,493 TF/s (1.42× / 1.38×) | 3,111 / 2,581 TF/s (1.75× / 1.45×) | 2,355 / 2,188 TF/s (1.33× / 1.24×) | 2,007 / 1,909 TF/s (4K) |
| Unified memory in place, \`cudaMallocManaged\` (512M) | 6,300.5 GB/s (100.6% dev, 18.4× vs disc.) | (x86_64 PCIe) | 7,126.0 GB/s (99.7% dev, 58.1× vs disc.) | (x86_64 PCIe) |

Six of the GPUs reach at least 98.0% of D2D in all 65 benchmark cases: RTX PRO 6000 Workstation, RTX PRO 6000 Max-Q, RTX PRO 5000, RTX PRO 4500, RTX PRO 4000 and DGX Spark GB10.

A build with all eight architectures has 9,598 compiled kernel entries in the PyTorch extension and 4,786 in the CMake library, with no register spills. The sanitizers report no errors on any of the 24 GPUs tested across the four generations.

## Charts

<BenchChart id="roofline-b300" />

<BenchChart id="roofline-rtx5090" />

<BenchChart id="producers" />

<RankChart id="speedup-b300" />

<BenchChart id="decode-latency" />

<BenchChart id="decode-producer" />

## Multi-architecture regression check

A build with five architectures (\`FLASH_HADAMARD_ARCHS="90a;120a;121a;100a;103a"\`) was run on GH200 with CUDA 13.4 to check that adding backends leaves Hopper unchanged. It gives 3,576.1 GB/s for BF16 at dimension 128 (99.9% of D2D), 3,564.4 GB/s for \`ds_h128_fp8_mn_7168\` (99.6%) and 3,415.2 GB/s for \`vllm_h32_mxfp4\`, the same as a Hopper-only build, and all tests pass.

## Running the B200 and B300 suite

\`sm100a/\` holds the datacenter Blackwell kernels, and \`sm103a/\` reuses them. They use up to 228 KiB of shared memory per block; \`scripts/audit_sm100_resources.py\` checks every compiled kernel for register spills and shared memory use.

To reproduce the verification and benchmarks on a B200 or B300 node:

\`\`\`bash
# 1. Build for the local Blackwell GPU and audit register spills / shared memory
pip install --no-build-isolation --no-deps -e . -v 2>&1 | tee build.log
python3 scripts/audit_sm100_resources.py --log build.log --so $(ls flash_hadamard/_C*.so | head -n1)

# 2. Run the Python test suite and L2-flushed benchmarks
pytest -q tests/
python3 flash_hadamard/bench/roofline.py
python3 flash_hadamard/bench/deepseek_producers.py
\`\`\`
`;export{e as default};
