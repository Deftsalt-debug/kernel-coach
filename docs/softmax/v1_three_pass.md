# Softmax, step 1: Three passes

Source: [`v1_three_pass.cu`](../../kernels/softmax/v1_three_pass.cu) · [Fused online →](v2_online_fused.md)

## Where we start

This is the starting point. Softmax needs the row's maximum, then the sum of `exp(x - max)`, then the division. Each step gets its own kernel.

## The idea

Subtracting the maximum keeps `exp` from overflowing without changing the result. One block handles one row. The first two kernels reduce inside the block with the shared-memory tree from reduction v3.

## Predict before you run

What happens to the final result if `row_max` returns a value that's slightly too small?

<details><summary>Answer</summary>

Almost nothing: the constant cancels between numerator and denominator. That's why the final check alone couldn't catch a missing barrier in `row_max`. The mutation test exposed the gap, and the check now compares the maximum itself as well.

</details>

## The diff

<!-- diff:begin -->
This is the starting point. The whole file:

```cpp
// v1: three kernels, one per mathematical step. Each one reads the whole input again.
#include "host.h"

constexpr int kBlock = 256;  // one block per row

__global__ void row_max(const float* x, float* maxes) {
    __shared__ float s[kBlock];
    const int t = threadIdx.x;
    const float* row = x + blockIdx.x * kCols;
    float m = row[t];
    for (int c = t + kBlock; c < kCols; c += kBlock) m = fmaxf(m, row[c]);
    s[t] = m;
    for (int half = kBlock / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) s[t] = fmaxf(s[t], s[t + half]);
    }
    if (t == 0) maxes[blockIdx.x] = s[0];
}

__global__ void row_sum(const float* x, const float* maxes, float* sums) {
    __shared__ float s[kBlock];
    const int t = threadIdx.x;
    const float* row = x + blockIdx.x * kCols;
    const float m = maxes[blockIdx.x];
    float sum = 0.0f;
    for (int c = t; c < kCols; c += kBlock) sum += expf(row[c] - m);
    s[t] = sum;
    for (int half = kBlock / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) s[t] += s[t + half];
    }
    if (t == 0) sums[blockIdx.x] = s[0];
}

__global__ void row_scale(const float* x, const float* maxes, const float* sums, float* y) {
    const int t = threadIdx.x;
    const float* row = x + blockIdx.x * kCols;
    const float m = maxes[blockIdx.x];
    const float inv = 1.0f / sums[blockIdx.x];
    for (int c = t; c < kCols; c += kBlock) y[blockIdx.x * kCols + c] = expf(row[c] - m) * inv;
}

static void launch(SoftmaxProblem& p) {
    p.writes_row_max = true;
    row_max<<<p.size, kBlock>>>(p.d_x, p.d_max);
    row_sum<<<p.size, kBlock>>>(p.d_x, p.d_max, p.d_sum);
    row_scale<<<p.size, kBlock>>>(p.d_x, p.d_max, p.d_sum, p.d_y);
}

KC_MAIN(SoftmaxProblem, "v1_three_pass", launch)
```
<!-- diff:end -->

## What to expect

The input is read three times, once per kernel. The L1 is flushed between kernels, so each pass fetches the row again from the L2 or beyond.

## What happened

GPGPU-Sim runs the three kernels in 17,903, 23,038 and 23,075 cycles, 64,016 in total. 266,573 requests go past the L1, twice what one read and one write of the matrix need. Each launch also pays a fixed 5,000 cycles in this config.

<!-- results:begin -->
| | Tag | `v1_three_pass` |
|---|---|---|
| Global requests (32 B) | MODELED | 288,768 |
| Bank-conflict passes | MODELED | 0 |
| SIMD efficiency | MODELED | 98.8% |
| Theoretical occupancy | MODELED | 100.0% |
| Cycles | SIMULATED | 64,016 |
| Cycles × busy SMs | SIMULATED | 1,920,480 (30 SMs) |
| IPC | SIMULATED | 1118.0 |
| Achieved occupancy | SIMULATED | 85.6% |
| Requests past the L1 | SIMULATED | 266,573 |
| L1 / L2 hit rate | SIMULATED | 7.8% / 64.8% |
| Bank-conflict cycles | SIMULATED | 0 |
| Median time, Apple GPU | MEASURED | 1.335 ms |
| Median time, T4 | MEASURED | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1024 rows × 512. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16384 rows × 512; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 20 regs, 0 B, 22 regs, 1,024 B, 38 regs, 1,024 B.
<!-- results:end -->
