# Kernel Coach

Why does adding a shared-memory tile barely change transpose time on a Mac, while a new histogram layout cuts the median from 2.89 to 0.22 ms? Follow 20 CUDA implementations through five exercises in GPU performance. Each step includes a code diff, a prediction and a check against a CPU reference.

Open [dashboard/index.html](dashboard/index.html) from a local checkout. Pick a step to see its counters. **Read the lesson** opens the exercise and code diff offline. Or use [uv](https://docs.astral.sh/uv/) to inspect the recorded results without a GPU.

```sh
uv sync --locked
uv run --locked kcoach compare transpose
uv run --locked kcoach report --check
```

Use **Compare with** to pick a reference within a kernel. Each change compares the same input, metric and backend. Rates show percentage points (pp). A zero reference shows an absolute change and missing measurements stay blank in the comparison. The address keeps the chosen step, reference and metric so you can reopen the view offline. For example, [compare reduction steps 1 and 5](dashboard/index.html#reduction?step=5&from=1).

## First and last versions

<!-- headline:begin -->
Median time on Apple M4 (10-core GPU, macOS 27.3), from the first version to the last. The ratio is first divided by last.

| Kernel | Mac input | Measured on Mac |
|---|---|---|
| **Reduction** | 16,777,216 floats | 0.843 → 0.636 ms (1.33×, 24.6% less time) |
| **Matrix transpose** | 4096 × 4096 floats | 1.459 → 1.482 ms (0.98×, 1.6% more time) |
| **SGEMM** | 1024 × 1024 matrices | 11.213 → 1.916 ms (5.85×, 82.9% less time) |
| **Softmax** | 16384 rows × 512 | 1.335 → 0.734 ms (1.82×, 45.1% less time) |
| **Histogram** | 16,777,216 bytes, 256 bins | 2.893 → 0.217 ms (13.33×, 92.5% less time) |

No T4 hardware run is recorded. The dashed T4 roofline uses published specifications.
<!-- headline:end -->

Only the endpoints have Metal ports. Input sizes differ by backend. The [results](docs/RESULTS.md) include simulated cycles and the [validation](docs/VALIDATION.md) explains disagreements with the Warp Lens model. Neither predicts elapsed time on a T4.

## Start a lesson

[Reduction](docs/reduction/v1_naive_atomic.md) · [Transpose](docs/transpose/v1_naive.md) · [SGEMM](docs/sgemm/v1_naive.md) · [Softmax](docs/softmax/v1_three_pass.md) · [Histogram](docs/histogram/v1_global_atomics.md)

The [CUDA sources](kernels) share a test harness. [Warp Lens](warplens) groups accesses from Python ports by warp. The [Metal guide](docs/METAL.md) maps the same operations to Apple GPUs. Try the [25 interview questions](docs/INTERVIEW.md) after the exercises.

## Verify a checkout

With uv, a C++17 compiler, Make and Node 22 or later, run the following commands. The browser suite uses local files.

```sh
npm ci
npx playwright install chromium
make verify
```

[Reproduction instructions](docs/REPRODUCE.md) cover optional Docker, CUDA and Mac checks and a [T4 notebook](docs/T4.md). `make all` replaces the local results. To try a small unsaved run, use `uv run --locked kcoach run histogram --backend lens --size 64`.
