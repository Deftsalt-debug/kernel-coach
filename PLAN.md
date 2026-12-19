# Plan

Five CUDA kernels, each taken from naive to optimised one change at a time. The `.cu` files are the
source of truth. Everything else runs, measures, simulates or explains them from a Mac that has no
NVIDIA GPU.

## Layout

| Path | What it is |
|---|---|
| `kernels/<name>/v*.cu` | CUDA C++, one optimisation per file |
| `kernels/common/`, `kernels/<name>/host.h` | Shared harness: input, CPU reference, tolerance check, CUDA-event timing |
| `kcoach/` | CLI, backends, numba-cuda ports of every version, report generation |
| `warplens/` | Warp Lens, the analyzer |
| `sim/` | GPGPU-Sim image and in-container scripts |
| `metal/` | Swift + Metal host and shaders |
| `tests/cpp/` | C++ runner that executes the real `.cu` files on the CPU |
| `tests/python/` | pytest: port correctness, Warp Lens hand-computed cases, honesty checks |
| `cloud/kaggle_t4.ipynb` | The T4 run |
| `results/` | JSON only, one tag per number |

## Phases and the check that closes each one

| # | Phase | Check |
|---|---|---|
| 0 | Toolchain survey | Docker, numba-cuda's simulator and Metal each run a trivial job |
| 1 | GPGPU-Sim image | A reduction kernel simulates and its answer matches the CPU |
| 2 | CUDA ladders and harness | Every `.cu` compiles with nvcc for sm_75 and passes the C++ runner |
| 3 | numba-cuda ports | Every version matches the CPU reference under `NUMBA_ENABLE_CUDASIM=1` |
| 4 | Warp Lens | Hand-computed unit tests pass |
| 5 | Simulate and validate | Stats for every version; agreement table with a cause for each disagreement |
| 6 | Metal | Naive and best of every kernel correct, median of at least 20 GPU-timestamped runs |
| 7 | CLI, dashboard, notebook | Dashboard opens from `file://`; notebook logic exercised as far as possible without a GPU |
| 8 | Docs, CI, final report | Docs quote only numbers found in `results/`; CI green |

## Risks

| Risk | Likelihood | Plan |
|---|---|---|
| GPGPU-Sim won't build or run under amd64 emulation | Medium | Three different approaches (CUDA 11.8 image and CMake; the project's own prebuilt image; native arm64 build), then document the failure and carry on |
| The simulator is too slow | High | Problem sizes of 128² or 64 Ki elements, one launch per run, versions run in parallel containers |
| PTX features GPGPU-Sim can't parse (shuffles, shared atomics) | Medium | Check `opcodes.def` first; rewrite the kernel only if the CUDA stays idiomatic |
| Compiled code differs from the Python ports (unrolling, if-conversion) | Certain | Compare *per-instruction rates* as well as totals, and explain the differences |
| numba-cuda dropped macOS | Certain | Pin 0.20.1, the last release that installs here; its simulator is pure Python |
| numba's simulator has no `__shfl_*` | Certain | Emulate shuffles in the ports, with a barrier around each one |
| No NVIDIA GPU to test the notebook on | Certain | Same build and parse scripts as the local container; fall back when profiling is denied |
| MLX has no GPU timestamps | Certain | Use Swift and `MTLCommandBuffer.gpuStartTime` directly |

## Rules for numbers

- **MEASURED**: timed on real hardware, always with the device name.
- **SIMULATED**: came out of GPGPU-Sim, always with the config name (`SM75_RTX2060`).
- **MODELED**: computed by Warp Lens, or derived from published specifications.

Register and shared-memory sizes come from `ptxas` at compile time. They are inputs to MODELED
occupancy, not performance results. Anything that was not run is written as "not run".
