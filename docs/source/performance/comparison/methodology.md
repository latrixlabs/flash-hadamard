# Methodology

The benchmark harness is [`flash_hadamard/bench/fair_3way.py`](https://github.com/latrixlabs/flash-hadamard/blob/main/flash_hadamard/bench/fair_3way.py). It controls for the following.

**Native builds.** All three libraries are compiled from source on the same host, with the same CUDA toolkit (13.4 or 13.5) and PyTorch (2.15). Upstream HadaCore builds only for `sm_80`, `sm_89` and `sm_90`, and upstream fast-hadamard-transform leaves out `sm_86` and `sm_89`. When the host's architecture is missing, the runner adds `-gencode arch=compute_XX,code=sm_XX` to that library's `setup.py`, so that no library runs through the PTX JIT. The kernels are not modified. Before timing, `fair_3way.py` checks with `cuobjdump --list-elf` that every loaded library contains native code for the GPU.

**Out of place and in place.** fast-hadamard-transform always allocates a new output buffer. The cold out-of-place results compare all three libraries. The in-place results compare flash-hadamard with `in_place=True` and HadaCore with `inplace=True`.

**Host overhead on decode.** Wrapping an operator in `torch.autograd.Function` adds about 4–6 µs per call, which dominates a single-row launch. Decode is measured on 40 shapes (`b ∈ {1, 4, 16, 64} × dim ∈ {1024..32768}`, FP16 and BF16) in three modes: the public Python API under `torch.no_grad()`, the raw C++ extension entry point of each library, and CUDA Graph replay, which leaves only GPU kernel time.

**Cache state.** The cold prefill runs use a 256 MiB tensor, or 512 MiB when L2 is 112 MiB or larger. Before every timed call a buffer of `max(256 MiB, 3 × L2)` is zero-filled to flush L2, and `cudaEvent`s bracket the single kernel call.

**Trial order and variance.** Each shape and dtype runs 15 trials after 10 warm-ups. Within a trial the libraries run one after another, in an order that changes from trial to trial (`[A,B,C]`, `[B,C,A]`, `[C,A,B]`). The tables report the median; the interquartile range is typically under 1.0% of it.

**Correctness and scaling.** All three libraries compute the orthonormal transform, scaled by $1/\sqrt{N}$: HadaCore always, fast-hadamard-transform with `scale=1/sqrt(N)`, flash-hadamard by default. The [accuracy page](accuracy.md) records the maximum absolute error and the RMSE against an FP64 reference for every dimension and dtype.

**Geometric means.** The three-way means cover only what all three libraries support: FP16 and BF16 at power-of-two dimensions from 16 to 32768. FP32 and the Kronecker sizes `12N/20N/28N/40N` are reported separately, as a comparison of flash-hadamard and fast-hadamard-transform.

**Ties and losses.** The harness flags every case where another library is faster (speedup below 0.98×) or within noise (0.98×–1.02×). They are listed on the [results page](results.md#where-the-other-libraries-tie-or-win).
