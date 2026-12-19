# Reduction, step 5: Many elements per thread

Source: [`v5_multi_element.cu`](../../kernels/reduction/v5_multi_element.cu) · [← Warp shuffle](v4_warp_shuffle.md)

## The bottleneck before this change

In v4 each thread loads one value and then takes part in the whole combining step. Communication costs as much as the useful work.

## The idea

Let each thread add 16 elements before it talks to anyone. The shuffles, barrier and atomic now serve 4,096 elements instead of 256. Threads step through memory by the block size, so neighbouring lanes still read neighbouring floats and loads stay coalesced.

This is Brent's theorem in practice: match the parallelism to the hardware, then run serially inside each thread.

## Predict before you run

IPC falls by more than 4× between v4 and v5, yet v5 is faster. Why is IPC a poor score here?

<details><summary>Answer</summary>

IPC measures how busy the pipelines are, not how much useful work gets done. v4 issues about 7 times as many instructions for the same sum. Time is instructions ÷ IPC, and v5 cuts the numerator by more than it loses in the denominator.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v4_warp_shuffle.cu
+++ v5_multi_element.cu
@@ -1,3 +1,3 @@
-// v4: reduce inside each warp with register-to-register shuffles; shared memory only joins warps.
+// v5: each thread sums many elements before any communication, so the tree cost is amortised.
 #include "host.h"
 
@@ -5,4 +5,5 @@
 constexpr int kWarp = 32;
 constexpr int kWarpsPerBlock = kBlock / kWarp;
+constexpr int kPerThread = 16;
 
 __device__ inline float warp_sum(float v) {
@@ -15,11 +16,18 @@
     const int t = threadIdx.x;
     const int lane = t % kWarp;
-    const int i = blockIdx.x * kBlock + t;
+    const int first = blockIdx.x * kBlock * kPerThread;
 
-    const float warp_total = warp_sum(i < n ? x[i] : 0.0f);
+    // Stepping by the block size keeps neighbouring threads on neighbouring addresses.
+    float sum = 0.0f;
+    for (int k = 0; k < kPerThread; ++k) {
+        const int i = first + k * kBlock + t;
+        if (i < n) sum += x[i];
+    }
+
+    const float warp_total = warp_sum(sum);
     if (lane == 0) s[t / kWarp] = warp_total;
     __syncthreads();
 
-    if (t < kWarp) {  // the first warp joins the per-warp totals
+    if (t < kWarp) {
         const float total = warp_sum(t < kWarpsPerBlock ? s[t] : 0.0f);
         if (t == 0) atomicAdd(out, total);
@@ -28,7 +36,8 @@
 
 static void launch(ReductionProblem& p) {
-    const int blocks = kc::round_up(p.size, kBlock) / kBlock;
+    const int chunk = kBlock * kPerThread;
+    const int blocks = kc::round_up(p.size, chunk) / chunk;
     reduce<<<blocks, kBlock>>>(p.d_x, p.d_out, p.size);
 }
 
-KC_MAIN(ReductionProblem, "v4_warp_shuffle", launch)
+KC_MAIN(ReductionProblem, "v5_multi_element", launch)
```
<!-- diff:end -->

## What to expect

Global loads don't change, since every element is still read once. Everything else should shrink by about 16×: warps launched, barriers, shuffles and atomics. The kernel should become limited by memory bandwidth, which is as good as a reduction gets.

## What happened

Cycles fall from 45,560 to 27,564 (1.65×) and warp instructions from 1.99 million to 280 thousand (7×). IPC drops from 1,178 to 262, and that's a good sign: the kernel now spends its time waiting for data, not issuing bookkeeping.

On the Apple GPU the gap between naive and best is much smaller than the simulator suggests. [docs/METAL.md](../METAL.md) discusses why.

<!-- results:begin -->
| | Tag | `v4_warp_shuffle` | `v5_multi_element` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 135,168 | 131,328 |
| Bank-conflict passes | MODELED | 0 | 0 |
| SIMD efficiency | MODELED | 96.3% | 98.9% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 45,560 | 27,564 |
| Cycles × busy SMs | SIMULATED | 1,366,800 (30 SMs) | 826,920 (30 SMs) |
| IPC | SIMULATED | 1178.2 | 262.1 |
| Achieved occupancy | SIMULATED | 67.4% | 83.5% |
| Requests past the L1 | SIMULATED | 135,168 | 131,328 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 3.0% | 0.0% / 14.2% |
| Bank-conflict cycles | SIMULATED | 0 | 0 |
| Median time, Apple GPU | MEASURED | not run | 0.636 ms |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1,048,576 floats. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16,777,216 floats; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 14 regs, 32 B → 22 regs, 32 B.
<!-- results:end -->
