# Kernel Coach

Five CUDA kernels, each taken from naive to optimised one change at a time. Every step is checked
against a CPU reference, simulated on a model of an NVIDIA GPU, analysed by a tool written for this repo,
and explained. All of it runs on a Mac.

<!-- headline:begin -->
| | Mac: Apple M4 (10-core GPU, macOS 27.3)<br>MEASURED, naive → best | T4: not run yet<br>MEASURED, naive → best |
|---|---|---|
| **Reduction**, 16,777,216 floats | 0.843 → 0.636 ms (1.3×) | not run |
| **Matrix transpose**, 4096 × 4096 floats | 1.459 → 1.482 ms (1.0×) | not run |
| **SGEMM**, 1024 × 1024 matrices | 11.213 → 1.916 ms (5.9×) | not run |
| **Softmax**, 16384 rows × 512 | 1.335 → 0.734 ms (1.8×) | not run |
| **Histogram**, 16,777,216 bytes, 256 bins | 2.893 → 0.217 ms (13.3×) | not run |
<!-- headline:end -->

The T4 column fills in after the [Kaggle notebook](cloud/README.md) has been run. Until then, nothing in
this repo has been measured on an NVIDIA GPU.

## What's here

- **[`kernels/`](kernels)**: 20 versions in plain CUDA C++, one optimisation per file.
- **Warp Lens** ([`warplens/`](warplens)): predicts coalescing, bank conflicts, divergence and occupancy
  from a kernel's memory trace. It was [checked against GPGPU-Sim](docs/VALIDATION.md) on all 20 versions.
- **[Dashboard](dashboard/index.html)**: every ladder, the validation and a roofline. Open the file in a
  browser; it needs no server.
- **Write-ups**: one per step, each with an exercise. Start with
  [reduction](docs/reduction/v1_naive_atomic.md), [transpose](docs/transpose/v1_naive.md),
  [SGEMM](docs/sgemm/v1_naive.md), [softmax](docs/softmax/v1_three_pass.md) or
  [histogram](docs/histogram/v1_global_atomics.md).
- [CUDA to Metal](docs/METAL.md), and [25 interview questions](docs/INTERVIEW.md).

## Where the numbers come from

| Tag | Meaning |
|---|---|
| MEASURED | Timed on real hardware, with the device named |
| SIMULATED | GPGPU-Sim with its `SM75_RTX2060` config (Turing, like the T4, but a smaller chip) |
| MODELED | Computed by Warp Lens, or from published specifications |

## Reproduce

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), and Docker for the simulator.

```bash
make setup
```

```bash
make all
```

`make all` takes over an hour, nearly all of it simulation. [docs/REPRODUCE.md](docs/REPRODUCE.md)
explains each step. To look at results without running anything:

```bash
uv run kcoach compare transpose
```
