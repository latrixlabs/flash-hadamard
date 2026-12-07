# Library comparison results

Raw output of `flash_hadamard/bench/fair_3way.py`, one file per GPU, comparing flash-hadamard 0.5.0 with Meta HadaCore and Dao-AILab fast-hadamard-transform. Each file records the hardware, the library builds, and per-shape timings (p10, p50, p90) for every track. The [methodology](https://docs.latrixlabs.com/flash-hadamard/performance/comparison/methodology) describes how they were measured.

To reproduce a file on your own GPU, with all three libraries installed:

```bash
python3 -m flash_hadamard.bench.fair_3way --require-all-libs --trials 15 --json-out benchmarks/fair_3way/<gpu>.json
```

`scripts/plot_3way_comparison.py` draws the charts on the documentation's comparison pages from these files.
