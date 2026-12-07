# Contributing

Kernel improvements, catalog additions, documentation fixes and integrations are welcome.

## Repository Boundaries

- **Public ABI** (`cpp/include/flash_hadamard/api.h`). Descriptor structs use 64-bit (`int64_t`) counts and strides, and launchers run asynchronously on the `cudaStream_t` the caller passes. Do not change the layout of an existing struct or the `allow_pad=False` default.
- **Kernel backends** (`cpp/flash_hadamard/kernels/`). Open for new and rewritten kernels. Every kernel must:
  - compile with 0 bytes of register spill (`--ptxas-options=-v`);
  - run without errors or hazards under `compute-sanitizer` (`memcheck`, `synccheck`, `racecheck`);
  - match the float64 reference, including the backward pass with `H_q^T` for non-symmetric matrices.

`CODING_GUIDELINES.md` has the CUDA rules, and `AGENTS.md` describes the layout of the repository and its common pitfalls.

## Local Development Workflow

```bash
# 1. Editable build; -v prints register use per kernel
pip install --no-build-isolation --no-deps -e . -v

# 2. Python tests
pytest -v tests/

# 3. C++ tests and micro-benchmark
cmake -S cpp -B build-cpp && cmake --build build-cpp -j
./build-cpp/flash_hadamard_cpp_tests
./build-cpp/flash_hadamard_microbench

# 4. Sanitizers
compute-sanitizer --tool memcheck --error-exitcode=1 pytest -q tests/
compute-sanitizer --tool synccheck --error-exitcode=1 pytest -q tests/
compute-sanitizer --tool racecheck --racecheck-report=hazard --error-exitcode=1 pytest -q tests/

# 5. Documentation (Node.js 20+; the build fails on dead links)
make -C docs html
```

## Continuous Integration

- Every pull request runs the hosted checks: the documentation build and the catalog check.
- The GPU tests (all eight architectures, `pytest`, examples, C++ tests, sanitizers, wheel) run on self-hosted runners, only on those whose label is listed in the `GPU_RUNNERS` repository variable (a JSON array such as `["ampere-sm86"]`), and for pushes and pull requests only while the `ENABLE_SELF_HOSTED_GPU_CI` variable is `true`. They start on pushes to `main` and on pull requests from branches of this repository, but not on pull requests from forks. For a fork's pull request, a maintainer reviews the change and then runs the GPU tests manually on the reviewed commit (*flash-hadamard CI* → *Run workflow* on `main`, with `sha` set to the pull request's head commit).
- Actions in `.github/workflows/` are pinned by full commit SHA with the version in a comment. Run `actionlint` and `zizmor` on workflow changes (commands in `AGENTS.md`).

## Documentation Versions

The published site keeps one copy of the documentation per release line, plus the main branch:

| URL | Content | Updated by |
|---|---|---|
| `docs.latrixlabs.com/flash-hadamard/` | Latest release | Release tag of the newest line |
| `docs.latrixlabs.com/flash-hadamard/v0.5/` | Release line 0.5 (patch releases replace it) | Release tag `v0.5.*` |
| `docs.latrixlabs.com/flash-hadamard/dev/` | Main branch | Every push to `main` that changes `docs/` or `pyproject.toml` |

- `.github/workflows/docs.yml` builds the right copy and commits it to the `gh-pages` branch. Tagging `vX.Y.Z` (matching `version` in `pyproject.toml`) is all a release needs.
- The build runs in a job without write access (`publish.mjs <channel> --out <dir>`). A second job places the result on `gh-pages` (`push-gh-pages.sh`, which runs `publish.mjs <channel> --site <dir> --from <dir>`) and pushes. If another publish pushed first, it places the copy again on the new tip, so concurrent publishes keep each other's changes.
- A manual run publishes the selected ref to `dev/` by default. `channel: release` is only accepted when the selected ref is a release tag `vX.Y.Z`, and publishes that tag as the release; a run from a branch cannot replace the published release. To correct the documentation of a published release, release a patch version that holds the fix.
- The version menu and the notice on older copies read `versions.json` from the site root at run time, so earlier copies list later releases without being rebuilt.
- To try the versioned tree locally: `make -C docs publish` and `make -C docs publish CHANNEL=dev` write to `docs/build/site/flash-hadamard`; serve `docs/build/site` with a static server that resolves clean URLs (`npx serve docs/build/site`).

## Code Style

- C++20 / CUDA follows `.clang-format` (4-space indent, 100-column soft target, `#pragma once`).
- Python targets Python 3.10+ with `from __future__ import annotations` and full type annotations.
- Every new operator registers a `torch.library.register_fake`, so that `torch.compile(fullgraph=True)` keeps working.
