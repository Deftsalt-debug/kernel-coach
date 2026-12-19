# Progress

Newest first. PLAN.md has the phases and their checks.

## Status

| Part | State |
|---|---|
| Five CUDA ladders (20 versions) | Done. nvcc compiles all of them for sm_75; all pass on the CPU shim and in GPGPU-Sim |
| GPGPU-Sim on this Mac | Done. Worked on the first approach; stats exist for every version |
| Warp Lens and its validation | Done. 20 of 20 versions compared, every disagreement has a stated cause |
| Metal | Done. Naive and best of every kernel, 30 runs each on a quiet machine |
| Dashboard, CLI, write-ups, interview questions | Done |
| Kaggle notebook | Ready and rehearsed against GPGPU-Sim. **Not run on a T4** |
| CI | Written, and every job's commands pass locally in clean containers. **Not run on GitHub**: the repo hasn't been pushed |

**Blocked:** T4 measurements need the notebook to be run by hand on Kaggle, which needs the repo on GitHub.

**Next:** push, check that CI is green, run the notebook, add `results/t4.json`, run `make report`.

## Log

**Metal timings.** The first attempts varied by up to 10%, because a macOS malware scan was using memory
bandwidth. `kcoach` now waits for a quiet machine and records what was busy. With that, two repeats
stayed within 2.0%. The first read-bandwidth benchmark came out *below* what the reduction achieves, so
it wasn't a ceiling; it now uses the faster access pattern.

**Validation.** Access counts match exactly in all 70 comparisons. Two explanations changed along the way.
Warp Lens's occupancy for small grids rounded up and now averages. The remaining occupancy gap was first
put down to the start and end of runs, but reduction v1 runs for a million cycles and still shows 83%. The
simulator's source shows the real cause: slots of finished warps stay empty until their block completes.

**Simulation sizes.** The first full set used sizes that launched only 16 blocks on 30 SMs for several
kernels, which made better versions look slower. Everything except SGEMM was rerun at 8 to 16 times the
work. SGEMM v1 would take about an hour at n = 512, so SGEMM stayed at 256 and is also reported as cycles
× busy SMs.

**Tests.** Deleting each barrier in turn showed that a broken row max in softmax v1 went unnoticed, because
the constant cancels. The check now covers the max itself.

**GPGPU-Sim.** Approach 1 (CUDA 11.8 on Ubuntu 22.04, linux/amd64 under emulation, built with CMake) worked.
Ubuntu 20.04 would not have: it ships CMake 3.16 and GPGPU-Sim asks for 3.17. Compiling with `-lineinfo`
crashes the PTX parser on `.loc … inlined_at`, so kernels are compiled without it.

**numba-cuda.** It needs `NUMBA_CUDA_USE_NVIDIA_BINDING=0` to import on a Mac. Its simulator has no
shuffles, so `warplens/trace.py` adds them. Switching threads more often made it about 8 times faster.
