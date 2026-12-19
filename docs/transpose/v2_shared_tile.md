# Matrix transpose, step 2: Shared tile

Source: [`v2_shared_tile.cu`](../../kernels/transpose/v2_shared_tile.cu) · [← Naive](v1_naive.md) · [Padded tile →](v3_padded_tile.md)

## The bottleneck before this change

Each warp's writes are spread over 32 sectors, and each request carries 4 useful bytes out of 32.

## The idea

Stage a 32×32 tile in shared memory. Threads read their tile along rows, wait at a barrier, then write along rows of the output. The transpose itself happens inside shared memory, where there are no sectors to waste.

## Predict before you run

Warp w reads `tile[k][w]` for k = 0..31. Work out the bank for each lane.

<details><summary>Answer</summary>

The word index is 32k + w, and (32k + w) mod 32 = w. All 32 lanes hit bank w, so the read takes 32 passes instead of 1. `test_transpose_column_walk_conflicts_32_ways` checks exactly this.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v1_naive.cu
+++ v2_shared_tile.cu
@@ -1,3 +1,3 @@
-// v1: copy each element straight to its destination. Reads are coalesced, writes are not.
+// v2: stage a 32x32 tile in shared memory, so both global accesses run along rows.
 #include "host.h"
 
@@ -5,7 +5,11 @@
 
 __global__ void transpose(const float* in, float* out, int n) {
-    const int x = blockIdx.x * kTile + threadIdx.x;
-    const int y = blockIdx.y * kTile + threadIdx.y;
-    out[x * n + y] = in[y * n + x];
+    __shared__ float tile[kTile][kTile];
+    const int tx = threadIdx.x, ty = threadIdx.y;
+
+    tile[ty][tx] = in[(blockIdx.y * kTile + ty) * n + blockIdx.x * kTile + tx];
+    __syncthreads();
+    // The transpose happens here: a warp walks down a column of the tile.
+    out[(blockIdx.x * kTile + ty) * n + blockIdx.y * kTile + tx] = tile[tx][ty];
 }
 
@@ -15,3 +19,3 @@
 }
 
-KC_MAIN(TransposeProblem, "v1_naive", launch)
+KC_MAIN(TransposeProblem, "v2_shared_tile", launch)
```
<!-- diff:end -->

## What to expect

Writes should drop from 32 requests to 4, an 8× reduction. The catch is that each warp now reads a *column* of the tile: words 32 apart in memory with 32 banks, so every lane hits the same bank.

## What happened

Requests past the L1 fall 4.5×, from 1,179,648 to 262,144, and cycles fall 2.5×, from 215,874 to 87,353. The predicted conflict is there too: each column read takes exactly 32 passes, which adds up to 1,015,808 extra passes in both tools.

<!-- results:begin -->
| | Tag | `v1_naive` | `v2_shared_tile` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 1,179,648 | 262,144 |
| Bank-conflict passes | MODELED | 0 | 1,015,808 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 215,874 | 87,353 |
| Cycles × busy SMs | SIMULATED | 6,476,220 (30 SMs) | 2,620,590 (30 SMs) |
| IPC | SIMULATED | 106.9 | 432.1 |
| Achieved occupancy | SIMULATED | 64.6% | 95.0% |
| Requests past the L1 | SIMULATED | 1,179,648 | 262,144 |
| L1 / L2 hit rate | SIMULATED | 77.8% / 77.8% | 0.0% / 0.0% |
| Bank-conflict cycles | SIMULATED | 0 | 1,015,808 |
| Median time, Apple GPU | MEASURED | 1.459 ms | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1024 × 1024 floats. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 4096 × 4096 floats; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 8 regs, 0 B → 13 regs, 4,096 B.
<!-- results:end -->
