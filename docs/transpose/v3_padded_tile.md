# Matrix transpose, step 3: Padded tile

Source: [`v3_padded_tile.cu`](../../kernels/transpose/v3_padded_tile.cu) · [← Shared tile](v2_shared_tile.md)

## The bottleneck before this change

Reading a column of the 32×32 tile sends all 32 lanes to one bank, so a one-pass read takes 32.

## The idea

Make each row 33 words long. The extra word is never used. It shifts every row by one bank, so a column walk touches banks w, w+1, w+2, … and each lane gets its own.

## Predict before you run

With 33-word rows, is a *row* access still free of conflicts? What about 34-word rows and a column access?

<details><summary>Answer</summary>

Rows are still fine: 32 consecutive words use 32 different banks wherever they start. With 34-word rows a column walk hits banks 2k + w mod 32, which only takes 16 values, so it conflicts 2 ways. Any odd row length works, because odd numbers share no factor with 32.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v2_shared_tile.cu
+++ v3_padded_tile.cu
@@ -1,3 +1,3 @@
-// v2: stage a 32x32 tile in shared memory, so both global accesses run along rows.
+// v3: one padding column makes a column walk touch 32 different banks.
 #include "host.h"
 
@@ -5,10 +5,10 @@
 
 __global__ void transpose(const float* in, float* out, int n) {
-    __shared__ float tile[kTile][kTile];
+    __shared__ float tile[kTile][kTile + 1];
     const int tx = threadIdx.x, ty = threadIdx.y;
 
     tile[ty][tx] = in[(blockIdx.y * kTile + ty) * n + blockIdx.x * kTile + tx];
     __syncthreads();
-    // The transpose happens here: a warp walks down a column of the tile.
+    // Row stride is 33 words, so consecutive rows land in consecutive banks.
     out[(blockIdx.x * kTile + ty) * n + blockIdx.y * kTile + tx] = tile[tx][ty];
 }
@@ -19,3 +19,3 @@
 }
 
-KC_MAIN(TransposeProblem, "v2_shared_tile", launch)
+KC_MAIN(TransposeProblem, "v3_padded_tile", launch)
```
<!-- diff:end -->

## What to expect

Conflicts should disappear completely, for 128 extra bytes of shared memory per block. Global traffic shouldn't change.

## What happened

Conflicts drop from 1,015,808 to 0, and cycles fall by 31%, from 87,353 to 60,358. This is the cheapest optimisation in the repo: one `+ 1` in an array size.

On the Apple GPU the tiled version is no faster than the naive one. [docs/METAL.md](../METAL.md) has the numbers.

<!-- results:begin -->
| | Tag | `v2_shared_tile` | `v3_padded_tile` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 262,144 | 262,144 |
| Bank-conflict passes | MODELED | 1,015,808 | 0 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 87,353 | 60,358 |
| Cycles × busy SMs | SIMULATED | 2,620,590 (30 SMs) | 1,810,740 (30 SMs) |
| IPC | SIMULATED | 432.1 | 590.7 |
| Achieved occupancy | SIMULATED | 95.0% | 92.3% |
| Requests past the L1 | SIMULATED | 262,144 | 262,144 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 0.0% | 0.0% / 0.0% |
| Bank-conflict cycles | SIMULATED | 1,015,808 | 0 |
| Median time, Apple GPU | MEASURED | not run | 1.482 ms |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1024 × 1024 floats. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 4096 × 4096 floats; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 13 regs, 4,096 B → 13 regs, 4,224 B.
<!-- results:end -->
