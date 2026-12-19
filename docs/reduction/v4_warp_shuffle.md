# Reduction, step 4: Warp shuffle

Source: [`v4_warp_shuffle.cu`](../../kernels/reduction/v4_warp_shuffle.cu) · [← Sequential addressing](v3_sequential_addressing.md) · [Many elements per thread →](v5_multi_element.md)

## The bottleneck before this change

v3 still writes 256 values to shared memory and needs 8 block-wide barriers. Within a warp that's wasteful, because lanes already run in lockstep and can read each other's registers.

## The idea

`__shfl_down_sync` hands a register from lane l+d to lane l. Five shuffles (16, 8, 4, 2, 1) reduce a warp with no memory and no barrier. Shared memory then only carries 8 warp totals per block, and one barrier replaces eight.

## Predict before you run

Every lane takes part in each shuffle, but only lane 0 ends up with the full sum. What do the other lanes compute, and why is that harmless?

<details><summary>Answer</summary>

They compute partial sums. Lanes near the top have no partner at l+d, and `__shfl_down_sync` gives them back their own value, so their totals are meaningless. Lane 0 only ever adds lanes 16, 8, 4, 2 and 1, whose inputs are all in range, so its result is right.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v3_sequential_addressing.cu
+++ v4_warp_shuffle.cu
@@ -1,19 +1,28 @@
-// v3: same tree, but partial sums are always packed into the front of the array.
+// v4: reduce inside each warp with register-to-register shuffles; shared memory only joins warps.
 #include "host.h"
 
 constexpr int kBlock = 256;
+constexpr int kWarp = 32;
+constexpr int kWarpsPerBlock = kBlock / kWarp;
+
+__device__ inline float warp_sum(float v) {
+    for (int d = kWarp / 2; d > 0; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
+    return v;  // complete only in lane 0
+}
 
 __global__ void reduce(const float* x, float* out, int n) {
-    __shared__ float s[kBlock];
+    __shared__ float s[kWarpsPerBlock];
     const int t = threadIdx.x;
+    const int lane = t % kWarp;
     const int i = blockIdx.x * kBlock + t;
-    s[t] = i < n ? x[i] : 0.0f;
 
-    // Sequential addressing: live values occupy s[0..half), so a warp touches consecutive words.
-    for (int half = kBlock / 2; half > 0; half /= 2) {
-        __syncthreads();
-        if (t < half) s[t] += s[t + half];
+    const float warp_total = warp_sum(i < n ? x[i] : 0.0f);
+    if (lane == 0) s[t / kWarp] = warp_total;
+    __syncthreads();
+
+    if (t < kWarp) {  // the first warp joins the per-warp totals
+        const float total = warp_sum(t < kWarpsPerBlock ? s[t] : 0.0f);
+        if (t == 0) atomicAdd(out, total);
     }
-    if (t == 0) atomicAdd(out, s[0]);
 }
 
@@ -23,3 +32,3 @@
 }
 
-KC_MAIN(ReductionProblem, "v3_sequential_addressing", launch)
+KC_MAIN(ReductionProblem, "v4_warp_shuffle", launch)
```
<!-- diff:end -->

## What to expect

Shared-memory traffic should nearly vanish and barriers should drop from 8 to 1. Global traffic stays the same, so the improvement should be small.

## What happened

Shared accesses fall from 184,320 to 36,864 warp instructions. Cycles only fall by about 5%, from 48,167 to 45,560, and the number of warp instructions goes *up*, from 1.68 to 1.99 million, because the simulator runs PTX, where each shuffle brings along several register moves.

SIMD efficiency also drops, to 86%. The cause is `if (lane == 0) s[...] = ...`: one line of source, but eight PTX instructions issued with a single active lane. Warp Lens counts lines rather than instructions, so it reports 96%.

<!-- results:begin -->
| | Tag | `v3_sequential_addressing` | `v4_warp_shuffle` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 135,168 | 135,168 |
| Bank-conflict passes | MODELED | 0 | 0 |
| SIMD efficiency | MODELED | 98.5% | 96.3% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 48,167 | 45,560 |
| Cycles × busy SMs | SIMULATED | 1,445,010 (30 SMs) | 1,366,800 (30 SMs) |
| IPC | SIMULATED | 1023.1 | 1178.2 |
| Achieved occupancy | SIMULATED | 78.9% | 67.4% |
| Requests past the L1 | SIMULATED | 135,168 | 135,168 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 3.0% | 0.0% / 3.0% |
| Bank-conflict cycles | SIMULATED | 0 | 0 |
| Median time, Apple GPU | MEASURED | not run | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1,048,576 floats. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16,777,216 floats; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 10 regs, 1,024 B → 14 regs, 32 B.
<!-- results:end -->
