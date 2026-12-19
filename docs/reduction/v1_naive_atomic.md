# Reduction, step 1: Naive atomics

Source: [`v1_naive_atomic.cu`](../../kernels/reduction/v1_naive_atomic.cu) · [Shared-memory tree →](v2_shared_tree.md)

## Where we start

Nothing has been optimised yet. This version is correct and simple, and it shows what goes wrong when every thread talks to one address.

## The idea

Each thread reads one element and calls `atomicAdd` on the same global float. Atomics make the sum correct, but they also make it serial: the 32 lanes of a warp all target one word, so they can't share a request.

## Predict before you run

A warp runs `atomicAdd(out, x[i])`. How many 32-byte requests leave the warp for the load, and how many for the atomic? What would change if each lane updated its own element of an array instead?

<details><summary>Answer</summary>

4 for the load. 32 for the atomic, because every lane needs its own read-modify-write of the same word. With one array element per lane, the 32 words would be distinct and the atomics would coalesce into 4 requests, like a store.

</details>

## The diff

<!-- diff:begin -->
This is the starting point. The whole file:

```cpp
// v1: every thread adds its element straight into one global counter.
#include "host.h"

constexpr int kBlock = 256;

__global__ void reduce(const float* x, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

static void launch(ReductionProblem& p) {
    const int blocks = kc::round_up(p.size, kBlock) / kBlock;
    reduce<<<blocks, kBlock>>>(p.d_x, p.d_out, p.size);
}

KC_MAIN(ReductionProblem, "v1_naive_atomic", launch)
```
<!-- diff:end -->

## What to expect

Loads should be perfect: 32 neighbouring floats are 128 bytes, or 4 sectors. Atomics should be as bad as possible, with 32 requests per warp. That is 36 requests per warp, and 32 of them queue at one L2 slice.

## What happened

Both tools count exactly 4 requests per load and 32 per atomic. The simulated run takes 1,066,299 cycles for 1,048,576 atomics, almost exactly one per cycle. The whole GPU is waiting on one address, and adding more SMs wouldn't help.

<!-- results:begin -->
| | Tag | `v1_naive_atomic` |
|---|---|---|
| Global requests (32 B) | MODELED | 1,179,648 |
| Bank-conflict passes | MODELED | 0 |
| SIMD efficiency | MODELED | 100.0% |
| Theoretical occupancy | MODELED | 100.0% |
| Cycles | SIMULATED | 1,066,299 |
| Cycles × busy SMs | SIMULATED | 31,988,970 (30 SMs) |
| IPC | SIMULATED | 14.8 |
| Achieved occupancy | SIMULATED | 83.4% |
| Requests past the L1 | SIMULATED | 1,179,648 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 88.9% |
| Bank-conflict cycles | SIMULATED | 0 |
| Median time, Apple GPU | MEASURED | 0.843 ms |
| Median time, T4 | MEASURED | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1,048,576 floats. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16,777,216 floats; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 6 regs, 0 B.
<!-- results:end -->
