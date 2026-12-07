# Coding Guidelines

## Public contract and kernel code

- **Public contract.** `cpp/include/flash_hadamard/api.h`, the op schemas in `cpp/flash_hadamard/thop/hadamardOp.cpp` and the functions exported by `flash_hadamard/` define the C++ ABI, the PyTorch custom ops, the catalog registry and the autograd rules. Existing descriptor fields keep their layout and meaning, and exported signatures stay compatible.
- **Kernel code.** Everything under `cpp/flash_hadamard/kernels/` is organised by architecture. Files there can be added, split, rewritten or replaced freely, as long as the results and the contract stay the same.

## CUDA rules

1. Use `int64_t` for tensor offsets, strides and row indices. 32-bit arithmetic overflows past `2^31` elements.
2. Never assume `H_q == H_q^T`. Honour `desc.transpose` in every Kronecker and dense block kernel.
3. Synchronize before reading another lane's data. After `cp.async.wait_group`, call `__syncwarp()` before reading shared memory that another lane wrote. With TMA (`cp.async.bulk.tensor`), use `mbarrier` arrive and wait phases and `fence.proxy.async`.
4. Do not enable `--use_fast_math` globally. The FP32 paths rely on IEEE exactness. Pre-scale the stages of large FP16 transforms so that they do not overflow.
5. Every kernel compiles with 0 bytes of register spill. Check register use with `--ptxas-options=-v`, and inspect the generated code with `cuobjdump --dump-sass`.
6. A launcher does not allocate memory, does not synchronize the device, and uses only the stream it is given, so that every operator can be captured in a CUDA Graph.
