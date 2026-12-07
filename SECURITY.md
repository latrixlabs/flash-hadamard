# Security Policy

## Scope

flash-hadamard compiles C++20 / CUDA extensions and loads its Hadamard matrices from package data (`catalog_data.json`).

## Reporting an Issue

If you find a memory-safety issue, such as an out-of-bounds access to global or shared memory, a stride overflow past `2^31` elements, a read of uninitialized shared memory or a race:

1. Reproduce with `compute-sanitizer --tool memcheck` / `synccheck` / `racecheck`.
2. Include tensor shapes, strides, dtypes, GPU architecture, CUDA toolkit version, and PyTorch version.
3. Open a private security advisory on GitHub, or contact the maintainers, before disclosing it publicly.
