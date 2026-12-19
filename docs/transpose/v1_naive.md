# Matrix transpose, step 1: Naive

Source: [`v1_naive.cu`](../../kernels/transpose/v1_naive.cu) · [Shared tile →](v2_shared_tile.md)

## Where we start

This is the starting point: each thread copies one element straight to its destination.

## The idea

`out[x * n + y] = in[y * n + x]`. The thread's x index varies fastest inside a warp, so reads walk along a row. Writes walk down a column.

## Predict before you run

Could you fix the writes by swapping the roles of x and y in the thread mapping?

<details><summary>Answer</summary>

No, that only moves the problem. Writes would become coalesced and reads would take 32 requests. In a transpose one side always runs against the memory layout, so you need somewhere to stage the data.

</details>

## The diff

<!-- diff:begin -->
This is the starting point. The whole file:

```cpp
// v1: copy each element straight to its destination. Reads are coalesced, writes are not.
#include "host.h"

constexpr int kTile = 32;

__global__ void transpose(const float* in, float* out, int n) {
    const int x = blockIdx.x * kTile + threadIdx.x;
    const int y = blockIdx.y * kTile + threadIdx.y;
    out[x * n + y] = in[y * n + x];
}

static void launch(TransposeProblem& p) {
    const int tiles = p.size / kTile;
    transpose<<<dim3(tiles, tiles), dim3(kTile, kTile)>>>(p.d_in, p.d_out, p.size);
}

KC_MAIN(TransposeProblem, "v1_naive", launch)
```
<!-- diff:end -->

## What to expect

Reads: 4 requests per warp. Writes: neighbouring lanes are n floats apart, so each needs its own sector, 32 requests per warp. Writes should dominate.

## What happened

Both tools count 4 requests per load and 32 per store. Of the 1,179,648 requests that go past the L1, 1,048,576 are writes. GPGPU-Sim reports a 78% L1 hit rate, which looks healthy but doesn't help: writes go through to the L2 whether they hit or not.

<!-- results:begin -->
| | Tag | `v1_naive` |
|---|---|---|
| Global requests (32 B) | MODELED | 1,179,648 |
| Bank-conflict passes | MODELED | 0 |
| SIMD efficiency | MODELED | 100.0% |
| Theoretical occupancy | MODELED | 100.0% |
| Cycles | SIMULATED | 215,874 |
| Cycles × busy SMs | SIMULATED | 6,476,220 (30 SMs) |
| IPC | SIMULATED | 106.9 |
| Achieved occupancy | SIMULATED | 64.6% |
| Requests past the L1 | SIMULATED | 1,179,648 |
| L1 / L2 hit rate | SIMULATED | 77.8% / 77.8% |
| Bank-conflict cycles | SIMULATED | 0 |
| Median time, Apple GPU | MEASURED | 1.459 ms |
| Median time, T4 | MEASURED | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1024 × 1024 floats. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 4096 × 4096 floats; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 8 regs, 0 B.
<!-- results:end -->
