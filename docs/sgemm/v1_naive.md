# SGEMM, step 1: Naive

Source: [`v1_naive.cu`](../../kernels/sgemm/v1_naive.cu) · [Coalesced →](v2_coalesced.md)

## Where we start

This is the starting point: one thread per element of C, each running the textbook dot product.

## The idea

Thread x picks the row and thread y the column. Inside a warp x varies fastest, so a warp covers 16 rows and 2 columns. All lanes step through k together.

## Predict before you run

The L1 hit rate is 97%. Why isn't this kernel fast?

<details><summary>Answer</summary>

A hit still has to be looked up, and this kernel asks for 16 separate sectors per load of A. A hit rate says how often data was nearby, not how many requests it took to fetch it. Always read it next to the number of accesses.

</details>

## The diff

<!-- diff:begin -->
This is the starting point. The whole file:

```cpp
// v1: one thread per output element, with threadIdx.x running down the rows.
#include "host.h"

constexpr int kT = 16;

__global__ void sgemm(const float* A, const float* B, float* C, int n) {
    const int i = blockIdx.x * kT + threadIdx.x;  // row: varies fastest inside a warp
    const int j = blockIdx.y * kT + threadIdx.y;
    float c = 0.0f;
    for (int k = 0; k < n; ++k) c += A[i * n + k] * B[k * n + j];
    C[i * n + j] = c;
}

static void launch(SgemmProblem& p) {
    sgemm<<<dim3(p.size / kT, p.size / kT), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
}

KC_MAIN(SgemmProblem, "v1_naive", launch)
```
<!-- diff:end -->

## What to expect

`A[i*n + k]`: 16 different rows, so 16 sectors. `B[k*n + j]`: 2 neighbouring columns, so 1 sector. That averages 8.5 requests per load, where a well-arranged warp would need 4 at most.

## What happened

Warp Lens predicts 8.9 million requests, and GPGPU-Sim confirms the rate of 8.5 exactly. Only 267 thousand of those requests go past the L1, though: consecutive values of k sit in the same sector, so 97% hit. The kernel is slow because the L1 has to serve all those separate requests. The load/store unit stalls 7.9 million times waiting for it.

<!-- results:begin -->
| | Tag | `v1_naive` |
|---|---|---|
| Global requests (32 B) | MODELED | 8,945,664 |
| Bank-conflict passes | MODELED | 0 |
| SIMD efficiency | MODELED | 100.0% |
| Theoretical occupancy | MODELED | 100.0% |
| Cycles | SIMULATED | 390,794 |
| Cycles × busy SMs | SIMULATED | 11,723,820 (30 SMs) |
| IPC | SIMULATED | 231.4 |
| Achieved occupancy | SIMULATED | 96.3% |
| Requests past the L1 | SIMULATED | 266,624 |
| L1 / L2 hit rate | SIMULATED | 97.3% / 96.9% |
| Bank-conflict cycles | SIMULATED | 0 |
| Median time, Apple GPU | MEASURED | 11.213 ms |
| Median time, T4 | MEASURED | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 256 × 256 matrices. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 1024 × 1024 matrices; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 52 regs, 0 B.
<!-- results:end -->
