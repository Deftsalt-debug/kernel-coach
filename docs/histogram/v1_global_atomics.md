# Histogram, step 1: Global atomics

Source: [`v1_global_atomics.cu`](../../kernels/histogram/v1_global_atomics.cu) · [Shared private copy →](v2_shared_private.md)

## Where we start

This is the starting point: one global atomic for every byte of input.

## The idea

Each thread walks through 16 bytes and increments `hist[x[i]]` directly. Two lanes with the same byte value hit the same word, so atomics are required.

## Predict before you run

The input is the average of two random bytes, so middle bins are more common. Would a uniform input cause more or fewer requests per atomic?

<details><summary>Answer</summary>

It cuts both ways. A uniform input spreads lanes over more sectors, which adds requests, but causes fewer repeated bins, which removes some. You can settle it by changing the generator in `kcoach/problems.py` and running Warp Lens; it takes seconds.

</details>

## The diff

<!-- diff:begin -->
This is the starting point. The whole file:

```cpp
// v1: one global atomic per input element.
#include "host.h"

constexpr int kBlock = 256;
constexpr int kPerThread = 16;

__global__ void histogram(const unsigned char* x, unsigned int* hist, int n) {
    const int first = blockIdx.x * kBlock * kPerThread + threadIdx.x;
    for (int k = 0; k < kPerThread; ++k) {
        const int i = first + k * kBlock;
        if (i < n) atomicAdd(&hist[x[i]], 1u);
    }
}

static void launch(HistogramProblem& p) {
    const int chunk = kBlock * kPerThread;
    histogram<<<kc::round_up(p.size, chunk) / chunk, kBlock>>>(p.d_x, p.d_hist, p.size);
}

KC_MAIN(HistogramProblem, "v1_global_atomics", launch)
```
<!-- diff:end -->

## What to expect

Loading is cheap: 32 bytes per warp is a single sector. Each atomic, though, scatters over the bins. 32 lanes over 256 bins (32 sectors) should cause around 20 requests, some for distinct sectors and some for repeated bins.

## What happened

Both tools count 20.6 requests per atomic, and they match exactly even though the pattern depends on the input. Every one goes to the L2, 709,296 in total, and the run takes 154,217 cycles.

<!-- results:begin -->
| | Tag | `v1_global_atomics` |
|---|---|---|
| Global requests (32 B) | MODELED | 709,296 |
| Bank-conflict passes | MODELED | 0 |
| SIMD efficiency | MODELED | 100.0% |
| Theoretical occupancy | MODELED | 100.0% |
| Cycles | SIMULATED | 154,217 |
| Cycles × busy SMs | SIMULATED | 4,626,510 (30 SMs) |
| IPC | SIMULATED | 45.5 |
| Achieved occupancy | SIMULATED | 97.0% |
| Requests past the L1 | SIMULATED | 709,296 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 100.0% |
| Bank-conflict cycles | SIMULATED | 0 |
| Median time, Apple GPU | MEASURED | 2.893 ms |
| Median time, T4 | MEASURED | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1,048,576 bytes, 256 bins. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16,777,216 bytes, 256 bins; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 17 regs, 0 B.
<!-- results:end -->
