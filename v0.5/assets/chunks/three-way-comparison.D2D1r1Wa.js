const a=`# Comparison with HadaCore and fast-hadamard-transform

This page compares the throughput, decode latency and numerical accuracy of three GPU Hadamard transform libraries:

- flash-hadamard \`v0.5.0\`.
- Meta HadaCore (\`faster_hadamard_transform\`, from \`meta-pytorch/applied-ai\`): a Tensor Core kernel for FP16 and BF16 at power-of-two dimensions up to 32768, without autograd.
- Dao-AILab fast-hadamard-transform (\`v1.1.0.post2\`, commit \`e7706fa\`): out of place only, for FP16, BF16 and FP32, with Kronecker variants \`12N\`, \`20N\`, \`28N\` and \`40N\`.

All three were measured on eight NVIDIA GPUs from four generations:

- Datacenter GPUs with HBM: A100 SXM4 80GB, H100 SXM5 80GB, GH200 480GB and B200 192GB.
- Consumer and workstation GPUs with GDDR6X or GDDR7: RTX 3090, RTX 4090, RTX PRO 6000 Blackwell Workstation and RTX 5090.

The raw results are in [\`benchmarks/fair_3way\`](https://github.com/latrixlabs/flash-hadamard/tree/main/benchmarks/fair_3way).

<PageCards parent="/performance/three-way-comparison" />

## Reproducing

\`\`\`bash
# Install flash-hadamard, Meta HadaCore (with native host -gencode) and Dao-AILab fast-hadamard-transform (FORCE_BUILD=TRUE)
# Run the benchmark
python3 -m flash_hadamard.bench.fair_3way --require-all-libs --trials 15 --json-out results_3way.json

# Regenerate the charts from one or more result files
python3 scripts/plot_3way_comparison.py --inputs results_3way.json --out-dir docs/source/_static/charts
\`\`\`
`;export{a as default};
