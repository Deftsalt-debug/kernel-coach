# Kernel Coach audit

## Scope at 4eabd8a

This is a study of five CUDA kernels and 20 implementations. The C++ shim and the numba-cuda ports check answers without a CUDA device. Warp Lens models traffic and occupancy. GPGPU-Sim runs the PTX on a simulated RTX 2060. A Swift harness times the first and last ports on a Mac. A separate notebook collects optional T4 runs. The dashboard and the lessons must keep each kind of evidence distinguishable.

I inventoried all 130 tracked files. I checked the host contracts, traces, ports, stored results, docs, build scripts, cloud path and dashboard. Baseline lint, formatting, all 98 Python cases and 118 C++ checks passed. The Python wheel built. I tested it outside the source tree and inspected the dashboard from disk at 320, 375, 810 and 1440 px.

## What needs work

- The installed wheel lacks the results directory. `compare transpose` reported no data and returned success. `report` crashed while trying to write under site-packages. CI only runs on main pushes and PRs. It does not typecheck Python or Swift or check an installed wheel.
- The README calls the last variant “best” even for transpose, where the first median was 1.459 ms and the last was 1.482 ms. Rounding this to 1.0× hides the difference. No T4 hardware result is present. The modeled T4 line uses architecture assumptions. [NVIDIA’s comparison](https://developer.nvidia.com/blog/accelerating-ai-inference-workloads-with-nvidia-a30-gpu/) lists 320 GB/s, while an [earlier datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf#page=1) lists 300. Label the chosen assumption and keep it separate from measurements.
- The T4 reader accepts an empty record claiming a device named `T40`. A rehearsal or a partial, failed collection can replace a good output file. A status tag cannot authenticate hardware. Results and generated pages are overwritten in place. Validation skips absent inputs and carries the last source label across kernels. The freshness test rewrites tracked files while running.
- The simulator parser read `1.2e+05` as 1.2. It assumes complete warp counters. Zero jobs caused a traceback. Nonpositive sizes can select a default run. The C++ harness accepts missing arguments and zero repetitions, potentially leaving the median without samples.
- The notebook removes a pre-existing checkout, uses shell strings and fetches the default branch. The simulator removes its previous output folder. Preserve unrelated files and prevent test runs from changing published data. The dashboard needs no web service, but at 375 px its widest table required another 798 px of sideways scrolling. Key information depended on hovering.
- No repository licence is present. Confirm rights to the source and lessons before redistribution. The simulator and CUDA base image also have their own terms. No licence grant is added here.

## Plan

1. Keep all five ladders, tools, measurement evidence, exercises, the notebook and the CLI. Separate installed read-only comparisons from source-only rebuilds. Protect stored data, surface input errors and check tag, source, size, device and completeness before generating reports.
2. Validate host arguments, keep simulation output isolated and improve missing-counter errors. Protect cloud output and notebook workspaces. Keep real T4 and Nsight results explicitly pending.
3. Build reports in memory, compare without modifying files and make the dashboard useful from a phone, keyboard or desktop offline. Keep exact values available. Consolidate duplicate planning notes and retain historical links.
4. Exercise the C++ shim, Python package, CUDA compilation, Swift host, result validation and rendered dashboard. Add lint, type checks, wheel and browser coverage to branch CI. Use synthetic inputs for unavailable hardware. Do not trigger a paid run, upload results or replace the author's measurements during verification.

## Documentation changes

The [original plan](https://github.com/Deftsalt-debug/kernel-coach/blob/4eabd8afe9bae3a80c71a4b8cabfe2267bfc85dc/PLAN.md) and [progress diary](https://github.com/Deftsalt-debug/kernel-coach/blob/4eabd8afe9bae3a80c71a4b8cabfe2267bfc85dc/PROGRESS.md) describe earlier milestones. Their useful setup instructions and open hardware questions are now in [reproduction](docs/REPRODUCE.md) and [T4 collection](docs/T4.md). The [results](docs/RESULTS.md) replace the duplicate final report and preserve its caveats. No kernel, lesson, exercise or backend was removed.

## Verification on this branch

- Rebuilt the source distribution and installed its wheel in a new environment. All five comparisons, validation, report checks and a one-byte histogram trace worked there. The test also checks that a stored run is refused in an installed copy.
- The C++ runner passed 118 checks across 20 implementations. All 195 Python cases passed, including barrier mutations and invalid inputs. The isolated Warp Lens import suite passed separately. All 21 CUDA translation units compiled for sm_75, and the compiler resource counts matched.
- Replayed all 20 GPGPU-Sim runs at the recorded sizes. Their answers and parsed counters matched. Wall time was excluded. All 20 Warp Lens traces matched after accounting for a two-line shift in the Python ports. Only source locations and shared-memory allocation references changed in the records.
- Built the Swift host with warnings as errors. The ten small correctness runs and ceiling checks passed on an Apple M4. These were smoke tests. The original hardware measurements remain unchanged.
- The T4 collector rehearsal completed all 20 checks under GPGPU-Sim. Emulated event durations could be zero, so the rehearsal records no hardware rates. Live T4 collection and successful Nsight profiling remain unverified.
- The 18 Chromium cases covered the lesson reader, links, keyboard and touch navigation, filters, chart selection and accessibility. The seven views fit widths from 320 to 1440 CSS pixels in the tested layouts. Mobile checks used browser emulation.
