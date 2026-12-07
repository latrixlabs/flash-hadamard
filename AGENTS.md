# AGENTS.md

flash-hadamard: CUDA library of Hadamard transforms for LLM inference. Each operator fuses the work around the transform (residual add, RMSNorm, SwiGLU, RoPE, MoE gather, FP8 / MXFP4 / NVFP4 quantization) into the same kernel.
C++20 / CUDA kernels behind a descriptor ABI, shipped as a PyTorch extension and as a standalone CMake library.

> If a `CLAUDE.local.md` file exists alongside this file, read and respect it — it contains developer-specific overrides that supplement this shared guidance.

## Rules (Read First)

**CRITICAL (YOU MUST):**
- Read and follow `CODING_GUIDELINES.md` for all C++ / CUDA changes, and the Code Style section of `CONTRIBUTING.md` for Python.
- Do not change the public contract unless the user asked for that change. The contract is the descriptor structs, enums and `launch_*` signatures in `cpp/include/flash_hadamard/api.h`, the `TORCH_LIBRARY` schemas in `cpp/flash_hadamard/thop/hadamardOp.cpp`, and the signatures exported by `flash_hadamard/__init__.py`. If a task seems to need such a change, stop and confirm first.
- Every kernel must compile with 0 bytes of register spill. Build with `-v`, keep the log, and run `scripts/audit_sm100_resources.py` on it (see Common Commands).
- Never assume `H_q == H_q^T`. Most catalog matrices are not symmetric: honour `desc.transpose` in every Kronecker and dense block kernel, and keep the backward pass on the exact transpose.
- Use `int64_t` for tensor offsets, strides and row counts in kernels and launchers.
- A launcher takes caller-owned pointers and a `cudaStream_t`. It must not allocate, synchronize the device, or touch another stream, so every operator stays capturable in a CUDA Graph.
- A GPU runs only its own backend. Say which GPU you ran on, and never report a change to another backend as tested. `FLASH_HADAMARD_ARCHS=auto` (the default) does not even compile the other backends; pass the full list to check that they still build.
- Performance figures in `README.md`, `docs/source/` and `CHANGELOG.md` must come from a measurement you can point to: a file under `benchmarks/`, or a run with its GPU and command. Do not estimate, extrapolate or round in the library's favour.
- Never hand-edit `flash_hadamard/catalog_data.json`, `flash_hadamard/catalog_manifest.json` or `cpp/include/flash_hadamard/catalog_tables.h`. `scripts/generate_catalog.py` writes all three, and CI checks that they hold 93 matrices.
- Never hand-edit the SVGs under `docs/source/_static/brand/` and `docs/source/_static/readme/`. Change `scripts/generate_banner.py` or `scripts/generate_readme_assets.py` and regenerate.
- The package version is recorded in `pyproject.toml`, `setup.py`, `flash_hadamard/__init__.py`, `cpp/CMakeLists.txt`, `CITATION.cff` and the BibTeX block in `README.md`. Change all of them together, and only when asked to prepare a release.
- Add user-visible changes to the `[Unreleased]` section of `CHANGELOG.md`: one plain sentence per change, under the heading for its area, without benchmark figures.
- Commit titles follow `type(scope): description`, with the backend directory or area as the scope (for example `perf(sm90a): ...`, `feat(abi): ...`, `docs(site): ...`).
- Commit with the configured git identity. Do not add co-authors or tool attribution to a commit unless the user asks for it.
- Put a change's rationale and history in the commit message, not in code comments. Code comments explain the code as it stands.

## Common Commands

| Task | Command |
|------|---------|
| Editable build for the local GPU | `pip install --no-build-isolation --no-deps -e .` |
| Build every architecture, keeping the log | `FLASH_HADAMARD_ARCHS="80;86;89;90a;120a;121a;100a;103a" pip install --no-build-isolation --no-deps -e . -v 2>&1 \| tee build.log` |
| Register spill and shared memory audit | `python3 scripts/audit_sm100_resources.py --log build.log --so $(ls flash_hadamard/_C*.so \| head -n1)` |
| Which backend is active | `python3 -c "import flash_hadamard as fh; print(fh.active_backend(), fh.compiled_archs())"` |
| Python tests | `pytest tests/` |
| Pattern match | `pytest tests/integration/test_full_suite.py -k rope` |
| Examples | `python3 examples/01_quickstart_and_compile.py` (five scripts, `01` to `05`) |
| C++ build | `cmake -S cpp -B build-cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build-cpp -j` |
| C++ tests | `./build-cpp/flash_hadamard_cpp_tests` |
| C++ micro-benchmark | `./build-cpp/flash_hadamard_microbench` |
| Sanitizers | `compute-sanitizer --tool memcheck --error-exitcode=1 ./build-cpp/flash_hadamard_cpp_tests` (also `synccheck`, and `racecheck --racecheck-report=hazard`) |
| Library comparison | `python3 -m flash_hadamard.bench.fair_3way --require-all-libs --trials 15 --json-out benchmarks/fair_3way/<gpu>.json` |
| Documentation build | `make -C docs html` (Node.js 20+, fails on dead links) |
| Documentation dev server | `make -C docs dev` |
| Versioned documentation tree | `make -C docs publish` and `make -C docs publish CHANNEL=dev` |
| Workflow lint | `docker run --rm -v "$PWD":/repo:ro -w /repo rhysd/actionlint:1.7.12` and `docker run --rm -v "$PWD":/repo:ro ghcr.io/zizmorcore/zizmor:1.33.1 --offline /repo/.github/workflows` |
| README buttons and chart | `python3 scripts/generate_readme_assets.py --fonts <geist-font dir>` |
| README banner | `python3 scripts/generate_banner.py --fonts <geist-font dir> --wordmark <latrixlabs-wordmark.svg>` |

The Python tests need a CUDA GPU and a built extension, the C++ tests a CUDA GPU. Both builds accept the same architecture list: `FLASH_HADAMARD_ARCHS` for `pip`, `-DFLASH_HADAMARD_CUDA_ARCHS` for CMake.
See [Build & Installation](docs/source/installation/build-from-source.md) for requirements and the remaining build variables.

## Architecture

### Request Flow

```text
Python:  flash_hadamard.<operator>(x, ...)
             plain CUDA tensor, no grad, not compiling  → eager entry (pybind / METH_FASTCALL)
             torch.compile, autograd, Tensor subclass   → torch.ops.flash_hadamard.*
C++:     application code
    → fhad::launch_*(desc, stream)    cpp/include/flash_hadamard/api.h
    → dispatch.cu                     ArchBackend for the device's compute capability
    → kernels/<arch>/                 kernels/common/ if the backend returns cudaErrorNotSupported
```

### Backends

| Directory | GPUs | Notes |
|-----------|------|-------|
| `kernels/sm80/` | A100, A30 | Also compiled for `sm_86` and `sm_89`; holds the kernels those two run |
| `kernels/sm86/` | RTX 3090, A40, A6000, A10 | Registration only, delegates to `sm80/` |
| `kernels/sm89/` | RTX 4090, L40S, L40, L4 | Registration only, delegates to `sm80/` |
| `kernels/sm90a/` | H100, H200, GH200 | |
| `kernels/sm100a/` | B200, GB200 | Also compiled for `sm_103a` |
| `kernels/sm103a/` | B300, GB300 | Registration only, delegates to `sm100a/` |
| `kernels/sm120a/` | RTX 5090, RTX PRO 4000 to 6000 | Also compiled for `sm_121a` |
| `kernels/sm121a/` | DGX Spark GB10 | Own 64K transform, otherwise delegates to `sm120a/` |
| `kernels/common/` | Any CUDA GPU | Portable fallback, RoPE and MoE kernels, quantization and scale-layout headers shared by all backends |

All paths are under `cpp/flash_hadamard/`. Each translation unit is compiled only for its own architecture: `setup.py` (`MultiArchBuildExtension`) and `cpp/CMakeLists.txt` set `-gencode` per directory, because instructions such as `wgmma` or the Blackwell FP4 conversions do not assemble for other targets.

## Key Files

| File | Role |
|------|------|
| `cpp/include/flash_hadamard/api.h` | Public C++ ABI: descriptor structs, enums and the seven `launch_*` entry points |
| `cpp/flash_hadamard/kernels/backend_registry.h` | `ArchBackend` table of launchers, one per architecture |
| `cpp/flash_hadamard/kernels/dispatch.cu` | Picks the backend from the device's compute capability (cached per device) and falls back to `common/` |
| `cpp/flash_hadamard/kernels/<arch>/dispatcher.cu` | Routing from a descriptor to a kernel in the four full backends (`sm80`, `sm90a`, `sm100a`, `sm120a`); the other four have a `backend.cu` that delegates |
| `cpp/flash_hadamard/thop/hadamardOp.cpp` | PyTorch bindings: `TORCH_LIBRARY` schemas, and the eager entry points |
| `flash_hadamard/__init__.py` | Public Python operators, argument validation, choice between the eager and the custom-op path |
| `flash_hadamard/_torch/custom_ops.py` | Extension loading, `register_fake` and `register_autograd` for every op |
| `flash_hadamard/catalog.py` | Catalog registry and factor resolution |
| `flash_hadamard/compat.py` | The interface of Dao-AILab fast-hadamard-transform |
| `flash_hadamard/integrations/` | `F.scaled_mm` bridges, the rotated DeepSeek-V3 block, vLLM and SGLang wrappers |
| `flash_hadamard/quantization/` | `nn.Module` layers and offline rotation of weights and checkpoints |
| `flash_hadamard/bench/` | Roofline, producer and library comparison harnesses |
| `setup.py`, `cpp/CMakeLists.txt` | The two builds; a new source directory or compile flag goes into both |
| `tests/integration/test_full_suite.py` | Operator tests against a float64 reference (`tests/unittest/oracle_ref.py`) |
| `cpp/tests/test_hadamard_cpp.cu` | Standalone C++ tests, also the target of the sanitizer runs |
| `CODING_GUIDELINES.md` | CUDA rules and the boundary between the public contract and kernel code (must read before contributing) |

## Design Patterns

| Pattern | Key Points |
|---------|------------|
| **Descriptor ABI** | One struct per operator carries pointers, shapes, strides and options. Kernel code behind `launch_*` can be rewritten freely; the structs cannot |
| **Two Python paths** | Plain inference calls go straight to the C++ entry points to keep single-token latency low; everything else goes through `torch.ops.flash_hadamard.*`. Both must return the same result |
| **Fake and autograd registration** | Every op has a `register_fake` so `torch.compile(fullgraph=True)` does not break the graph, and a `register_autograd` where a gradient is defined |
| **Fallback** | A backend returns `cudaErrorNotSupported` for a shape it has no kernel for, and `dispatch.cu` retries on `common/`. Launchers report errors through their `cudaError_t` return value |
| **Mirrored enums** | `QUANT_MODES`, `SCALE_MODES` and `SCALE_LAYOUTS` in `flash_hadamard/__init__.py` hold the integer values of the enums in `api.h`; change both together |
| **Catalogs** | Non-power-of-two sizes are `q · 2^r` with the `q × q` factor from a named catalog. A catalog name always selects the same matrix; one catalog is never substituted for another |

### Adding or changing an operator

An operator crosses every layer. Work through them in this order:

1. `api.h`: descriptor and `launch_*` declaration.
2. `backend_registry.h` and `dispatch.cu`: table entry and public launcher with the `common/` retry.
3. `kernels/common/`: a portable implementation, so every GPU has one.
4. Each `kernels/<arch>/`: a native kernel, a delegation to the backend it shares sources with, or `cudaErrorNotSupported`.
5. `hadamardOp.cpp`: schema, CUDA implementation and eager entry point.
6. `custom_ops.py`: `register_fake`, and `register_autograd` if differentiable.
7. `flash_hadamard/__init__.py`: public function and `__all__`.
8. Tests in `tests/integration/test_full_suite.py` and `cpp/tests/test_hadamard_cpp.cu`.
9. `docs/source/reference/python/operators.md`, `docs/source/reference/cpp-abi.md` and `CHANGELOG.md`.

## Documentation Site

VitePress site in `docs/`, published at `docs.latrixlabs.com/flash-hadamard`. Pages are Markdown in `docs/source/`; the theme is in `docs/.vitepress/theme/`.

- `docs/.vitepress/sections.ts` is the only place that lists pages. The sidebar, the section index on the home page and the cards on parent pages are generated from it, so a new page is added there and nowhere else.
- Charts are the `BenchChart` and `RankChart` components fed from `docs/.vitepress/theme/data/benchmarks.ts`. Their numbers must equal the tables on the same page.
- A component used inside a Markdown page needs a text form in `docs/.vitepress/theme/markdown.ts`, which the "Copy page" button uses.
- Versions: the site root is the latest release, `vX.Y/` a copy per release line, `dev/` the main branch. See "Documentation Versions" in `CONTRIBUTING.md` before changing `config.mts`, `versions.ts`, `docs/scripts/publish.mjs` or `docs/scripts/push-gh-pages.sh`.
- Repository links point to `github.com/latrixlabs/flash-hadamard`.

Writing:
- Headings carry no numbering and no parenthetical detail (GPU lists, `sm_xx` targets, file paths, versions).
- Name the organisation with a compared library: Meta HadaCore, Dao-AILab fast-hadamard-transform.
- Describe how something was measured under "Methodology". Do not make claims about fairness or honesty.
- Plain sentences. No taglines, exclamation marks or runs of bold figures.

Design:
- Geist for text, Geist Mono for code only. No letter-spaced uppercase labels.
- Dark mode background is `#000`. Border radius is 8px, 4px for small nested elements.
- Icons are monochrome and in one style (Lucide, same stroke weight); logos of other projects are shown monochrome.
- Each documentation section has one accent colour, set in `sections.ts` and used on small details only. Performance uses NVIDIA green.

## Anti-Patterns / Gotchas

- **`auto` hides build breaks** — a default build compiles the local GPU's backend and `common/`. A header change in `common/` can break a backend you never compiled.
- **Shared sources** — an edit in `sm80/` changes `sm_86` and `sm_89`, `sm100a/` changes `sm_103a`, `sm120a/` changes `sm_121a`, and `common/` changes everything. Keep a change inside the backend it targets, and say which other targets it reaches.
- **Two builds** — `setup.py` and `cpp/CMakeLists.txt` do not share a source list or flags. A file added to one build only passes one of the two test suites.
- **Stale extension** — Python loads `flash_hadamard/_C*.so`. After editing C++ or CUDA, rebuild before running `pytest`, or the tests exercise the old kernels.
- **Spills are silent** — a kernel with register spills still passes every test and only loses throughput. The audit is the only check.
- **Shared memory limits differ** — about 99 KiB per block on `sm_86`, `sm_89`, `sm_120a` and `sm_121a`, 164 KiB on `sm_80`, 228 KiB on `sm_100a` and `sm_103a`. A kernel shared between targets has to fit the smallest of them.
- **No hardware FP8 conversion on Ampere** — `sm_80` and `sm_86` use the software conversion in `common/blackwell_ptx.cuh`, which must stay bit-identical to the hardware one.
- **Cross-lane reads** — after `cp.async.wait_group`, call `__syncwarp()` before reading another lane's shared memory; with TMA, use `mbarrier` phases. `racecheck` reports the omission.
- **In place and autograd** — `in_place=True` is rejected for tensors that require grad. Do not work around it.
- **Padding** — `allow_pad=False` is the default and rejects sizes that are not supported. Zero-padding breaks orthogonality, so never pad silently.
- **Benchmarks need a cold cache** — a transform on a tensor that fits in L2 measures the cache, not memory. The harnesses in `flash_hadamard/bench/` flush L2 before each timed call; use them instead of an ad hoc loop.
- **One concern per commit** — keep kernel work, binding changes and documentation in separate commits where they can be separated.

## Development Workflow

1. Build for the local GPU with `-v` and keep the log.
2. Make the change, following `CODING_GUIDELINES.md`.
3. Rebuild, then run the spill audit, `pytest tests/` and the C++ tests.
4. For kernel changes, run the three sanitizers on the C++ tests and the micro-benchmark before and after.
5. If other backends could be affected, build once with the full architecture list.
6. Update the documentation and `CHANGELOG.md`, and run `make -C docs html` if anything under `docs/` changed.
7. Report what was run and on which GPU, and what could not be checked locally.

## CI / Testing

| Layer | Location | Notes |
|-------|----------|-------|
| Contract tests | `tests/unittest/` | Catalog invariants, build and `torch.compile` smoke tests |
| Operator tests | `tests/integration/` | Every operator against a float64 reference, autograd, CUDA Graphs |
| C++ tests | `cpp/tests/` | The ABI without Python; run under the sanitizers |
| Examples | `examples/` | Run in CI as end-to-end checks |
| Comparison results | `benchmarks/fair_3way/` | Raw `fair_3way.py` output per GPU; source of the README chart |

`.github/workflows/ci.yml` has two jobs. The first runs on a hosted runner for every pull request: it builds the documentation and checks the catalog. The second runs on a self-hosted runner per architecture: it builds all eight architectures, audits spills, runs `pytest`, the examples, the C++ tests and the three sanitizers, and builds the wheel.
The GPU job runs on pushes to `main`, on pull requests from branches of this repository and on manual runs, never on pull requests from forks. A fork's pull request gets the hosted checks only; after reviewing it, a maintainer runs the GPU tests with "Run workflow" on `main` and the reviewed head commit as `sha`.
Two repository variables control it: pushes and pull requests reach it only while `ENABLE_SELF_HOSTED_GPU_CI` is `true` (manual runs always), and it runs only on the runner labels listed in `GPU_RUNNERS`, a JSON array such as `["ampere-sm86"]`; with the switch off or no listed label, no GPU job is queued.
`.github/workflows/docs.yml` publishes the documentation and only runs in `latrixlabs/flash-hadamard`: `dev/` on pushes to `main` that change `docs/` or `pyproject.toml`, a release on a tag `vX.Y.Z`. A manual run publishes `dev/` unless `channel: release` is chosen with a release tag as the selected ref.
Actions are pinned by commit SHA with the version in a comment. Changes to `.github/` must pass `actionlint` and `zizmor` (see Common Commands).

CI runs `pytest` with `TORCHINDUCTOR_COMPILE_THREADS=1`.

## Key Documentation

| Topic | Path |
|-------|------|
| Coding guidelines | `CODING_GUIDELINES.md` |
| Contribution workflow, documentation versions | `CONTRIBUTING.md` |
| Build variables and CMake options | `docs/source/installation/build-from-source.md` |
| Layers, eager and compiled paths, memory contract | `docs/source/architecture/overview.md` |
| Per-architecture compilation and runtime dispatch | `docs/source/architecture/multi-arch-dispatch.md` |
| Hopper kernels | `docs/source/architecture/hopper-kernels.md` |
| Blackwell kernels | `docs/source/architecture/blackwell-kernels.md` |
| Catalogs and autograd | `docs/source/features/catalogs-and-autograd.md` |
| Quantization formats, rounding and scale layouts | `docs/source/features/quantization-producers.md` |
| RoPE, MoE and integrations | `docs/source/features/rope-moe-and-integrations.md` |
| Python API | `docs/source/reference/python/operators.md` |
| C++ ABI | `docs/source/reference/cpp-abi.md` |
| Tests and sanitizers | `docs/source/developer/testing-and-sanitizers.md` |
| Comparison methodology | `docs/source/performance/comparison/methodology.md` |
| Security reports | `SECURITY.md` |
