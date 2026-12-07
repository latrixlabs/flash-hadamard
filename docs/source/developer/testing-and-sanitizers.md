# Testing and Sanitizers

A change to a kernel is checked in four ways: the register spill audit, the Python tests, the C++ tests and the sanitizers. Nsight Compute shows how much of the memory and the SMs a kernel uses.

## Register spill check

`setup.py` and `cpp/CMakeLists.txt` compile every `.cu` file with `--ptxas-options=-v`, which reports register spills per kernel. A spilled register lives in local memory. A kernel with spills still passes every test and only runs slower, so the build log is the place to check:

```bash
pip install --no-build-isolation --no-deps -e . -v 2>&1 | tee build.log
! grep -E "([1-9][0-9]* bytes spill)" build.log
```

## Python test suite

```bash
pytest -v tests/
```

The tests cover:

- Power-of-two transforms from 8 to 65536 in `fp16`, `bf16` and `fp32`: in place, 1D to 3D inputs, row-strided slices, non-contiguous views, rejection of unsupported sizes under `allow_pad=False`, `torch.compile(fullgraph=True)` and CUDA Graph capture.
- Kronecker transforms, forward and backward with the exact transpose: `dao` (`12N/20N/28N/40N` in `fp16/bf16/fp32`), `quarot` (28, 36), `quip` (116) and `compressed_tensors` (76, 224).
- Block transforms (16, 32, 64, 128 and `ct:32`) and the `nn.Module` layers, including the invariance `(x H)(W H)^T == x W^T`.
- The fused operator: permutation, SwiGLU, random signs, FP8, MXFP4 and NVFP4.
- The producers: both DeepGEMM scale layouts, the residual output bit for bit, OCP MX against cuDNN rounding (`a=7 → 127` and `a=7 → 128`), and NVFP4 with `global_scale` and Four Over Six.

## C++ test suite

```bash
cmake -S cpp -B build-cpp
cmake --build build-cpp -j
./build-cpp/flash_hadamard_cpp_tests
./build-cpp/flash_hadamard_microbench
```

## CUDA Compute Sanitizer

Run the three tools on code that exercises the kernels you changed. The commands below use an example that covers the producers; CI runs the same tools on the C++ test binary:

```bash
compute-sanitizer --tool memcheck --error-exitcode=1 python3 examples/04_deepseek_v3_deepgemm_and_fp4.py
compute-sanitizer --tool synccheck --error-exitcode=1 python3 examples/04_deepseek_v3_deepgemm_and_fp4.py
compute-sanitizer --tool racecheck --racecheck-report=hazard --error-exitcode=1 python3 examples/04_deepseek_v3_deepgemm_and_fp4.py
```

All three should report 0 errors, 0 warnings and 0 hazards.

## Nsight Compute audit

To read memory and SM utilization and the registers per thread for each kernel of the micro-benchmark:

```bash
ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,launch__registers_per_thread \
    --target-processes all ./build-cpp/flash_hadamard_microbench
```

## Documentation build

Requires Node.js 20+. `make` installs the pinned npm dependencies on first use and writes the static site to `docs/build/html`:

```bash
make -C docs html      # production build (fails on dead links)
make -C docs dev       # live-reload server at http://localhost:5173/flash-hadamard/
make -C docs preview   # serve the production build locally
```
