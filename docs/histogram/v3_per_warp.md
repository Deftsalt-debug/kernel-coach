# Histogram, step 3: Per-warp copies

Source: [`v3_per_warp.cu`](../../kernels/histogram/v3_per_warp.cu) · [← Shared private copy](v2_shared_private.md)

## The bottleneck before this change

In v2 all 8 warps of a block update the same 256 counters, so popular bins are contended across warps as well as within them.

## The idea

Give each warp its own copy: 8 × 256 bins in shared memory. A lane now competes only with the 31 others in its warp. Each bin is summed across the 8 copies before the single global atomic.

## Predict before you run

What stops you from using 64 copies to remove even more contention?

<details><summary>Answer</summary>

Shared memory. Each copy is 1 KB, so 8 copies use 8 KB per block, and 4 blocks fit comfortably in 64 KB. At 64 KB per block, only one block fits per SM, above the usual 48 KB limit anyway, and occupancy collapses. Clearing and summing would also cost more than the counting.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v2_shared_private.cu
+++ v3_per_warp.cu
@@ -1,12 +1,15 @@
-// v2: each block counts into a private histogram in shared memory, then merges it once.
+// v3: one sub-histogram per warp, so threads only contend with the 31 others in their warp.
 #include "host.h"
 
 constexpr int kBlock = 256;
+constexpr int kWarp = 32;
+constexpr int kWarpsPerBlock = kBlock / kWarp;
 constexpr int kPerThread = 16;
 
 __global__ void histogram(const unsigned char* x, unsigned int* hist, int n) {
-    __shared__ unsigned int local[kBins];
+    __shared__ unsigned int sub[kWarpsPerBlock][kBins];
     const int t = threadIdx.x;
-    local[t] = 0;  // kBlock == kBins, so each thread clears one bin
+    const int w = t / kWarp;
+    for (int b = t % kWarp; b < kBins; b += kWarp) sub[w][b] = 0;
     __syncthreads();
 
@@ -14,8 +17,11 @@
     for (int k = 0; k < kPerThread; ++k) {
         const int i = first + k * kBlock;
-        if (i < n) atomicAdd(&local[x[i]], 1u);
+        if (i < n) atomicAdd(&sub[w][x[i]], 1u);
     }
     __syncthreads();
-    atomicAdd(&hist[t], local[t]);
+
+    unsigned int total = 0;
+    for (int v = 0; v < kWarpsPerBlock; ++v) total += sub[v][t];
+    atomicAdd(&hist[t], total);
 }
 
@@ -25,3 +31,3 @@
 }
 
-KC_MAIN(HistogramProblem, "v2_shared_private", launch)
+KC_MAIN(HistogramProblem, "v3_per_warp", launch)
```
<!-- diff:end -->

## What to expect

If contention between warps was costly, this should help. If it wasn't, the extra clearing and summing (8 times as many counters) will make it slower.

## What happened

In GPGPU-Sim this version is **slower**: 23,123 cycles against 21,276, about 9% more. Passes per atomic don't change at all, because conflicts are counted within one warp's instruction, and splitting the bins by warp doesn't alter those. What does change is the extra work, with 53% more warp instructions.

GPGPU-Sim has no cost for two warps updating the same shared word at nearly the same time, which is the very thing this version avoids. So the simulator can't show the benefit, only the price. Only a run on real hardware can settle whether the idea pays off. The Metal port uses this version, but v2 wasn't ported, so the Mac timings don't answer it either.

<!-- results:begin -->
| | Tag | `v2_shared_private` | `v3_per_warp` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 40,960 | 40,960 |
| Bank-conflict passes | MODELED | 82,804 | 82,804 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 21,276 | 23,123 |
| Cycles × busy SMs | SIMULATED | 638,280 (30 SMs) | 693,690 (30 SMs) |
| IPC | SIMULATED | 363.5 | 532.8 |
| Achieved occupancy | SIMULATED | 85.6% | 85.2% |
| Requests past the L1 | SIMULATED | 40,960 | 40,960 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 99.9% | 0.0% / 99.9% |
| Bank-conflict cycles | SIMULATED | 66,926 | 66,926 |
| Median time, Apple GPU | MEASURED | not run | 0.217 ms |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1,048,576 bytes, 256 bins. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16,777,216 bytes, 256 bins; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 17 regs, 1,024 B → 19 regs, 8,192 B.
<!-- results:end -->
