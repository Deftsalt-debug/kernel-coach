# Softmax, step 3: Warp per row

Source: [`v3_warp_per_row.cu`](../../kernels/softmax/v3_warp_per_row.cu) · [← Fused online](v2_online_fused.md)

## The bottleneck before this change

v2 spends a 256-thread block on each 512-element row. Each thread handles 2 elements, then goes through 8 rounds of barriers and shared memory to combine them.

## The idea

A warp is enough for a row this short. Each lane takes 16 elements, and 5 butterfly shuffles (`__shfl_xor_sync`) combine the pairs. After those, *every* lane has the final max and sum, so nothing has to be broadcast. There's no shared memory and no barrier.

## Predict before you run

The butterfly does 5 steps with `lane ^ 1, 2, 4, 8, 16`. Why does every lane end up with the full result, when the reduction's `shfl_down` only completes lane 0?

<details><summary>Answer</summary>

With XOR, partners swap values, so both hold the merged pair afterwards. After step k each lane covers a group of 2ᵏ⁺¹ lanes, and after 5 steps that's all 32. With `shfl_down`, values only move towards lane 0.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v2_online_fused.cu
+++ v3_warp_per_row.cu
@@ -1,9 +1,9 @@
-// v2: online softmax. Max and sum are found together in one pass, so three kernels become one.
+// v3: one warp owns one row. Shuffles replace shared memory, and no block-wide barrier is needed.
 #include "host.h"
 
-constexpr int kBlock = 256;  // one block per row
+constexpr int kBlock = 256;
+constexpr int kWarp = 32;
+constexpr int kRowsPerBlock = kBlock / kWarp;
 
-// A running (max, sum) pair, where sum = sum(exp(v - max)) over the values seen so far. When the
-// max grows, the old sum is rescaled instead of being recomputed.
 __device__ inline void merge(float& m, float& s, float m2, float s2) {
     const float top = fmaxf(m, m2);
@@ -13,31 +13,23 @@
 
 __global__ void softmax(const float* x, float* y) {
-    __shared__ float ms[kBlock];
-    __shared__ float ss[kBlock];
-    const int t = threadIdx.x;
-    const float* row = x + blockIdx.x * kCols;
+    const int lane = threadIdx.x % kWarp;
+    const int r = blockIdx.x * kRowsPerBlock + threadIdx.x / kWarp;
+    const float* row = x + r * kCols;
 
-    float m = row[t], s = 1.0f;
-    for (int c = t + kBlock; c < kCols; c += kBlock) merge(m, s, row[c], 1.0f);
+    float m = row[lane], s = 1.0f;
+    for (int c = lane + kWarp; c < kCols; c += kWarp) merge(m, s, row[c], 1.0f);
 
-    ms[t] = m;
-    ss[t] = s;
-    for (int half = kBlock / 2; half > 0; half /= 2) {
-        __syncthreads();
-        if (t < half) {
-            m = ms[t];
-            s = ss[t];
-            merge(m, s, ms[t + half], ss[t + half]);
-            ms[t] = m;
-            ss[t] = s;
-        }
+    // Butterfly exchange: after log2(32) steps every lane holds the row's max and sum.
+    for (int d = 1; d < kWarp; d *= 2) {
+        const float m2 = __shfl_xor_sync(0xffffffffu, m, d);
+        const float s2 = __shfl_xor_sync(0xffffffffu, s, d);
+        merge(m, s, m2, s2);
     }
-    __syncthreads();
-    m = ms[0];
-    const float inv = 1.0f / ss[0];
-    for (int c = t; c < kCols; c += kBlock) y[blockIdx.x * kCols + c] = expf(row[c] - m) * inv;
+
+    const float inv = 1.0f / s;
+    for (int c = lane; c < kCols; c += kWarp) y[r * kCols + c] = expf(row[c] - m) * inv;
 }
 
-static void launch(SoftmaxProblem& p) { softmax<<<p.size, kBlock>>>(p.d_x, p.d_y); }
+static void launch(SoftmaxProblem& p) { softmax<<<p.size / kRowsPerBlock, kBlock>>>(p.d_x, p.d_y); }
 
-KC_MAIN(SoftmaxProblem, "v2_online_fused", launch)
+KC_MAIN(SoftmaxProblem, "v3_warp_per_row", launch)
```
<!-- diff:end -->

## What to expect

Far fewer instructions per row, and no divergence, since all lanes always do the same thing. Global traffic should be the same as v2.

## What happened

Warp instructions drop by 39% and SIMD efficiency reaches 100%. Cycles fall by 10%, from 47,782 to 42,956. That's less than the instruction count suggests, because traffic past the L1 goes *up*, from 131,072 to 189,436, and the L1 hit rate falls from 33% to 4%. An SM now works on 32 rows at once instead of 4. At 2 KB each they fill the 64 KB L1, and a row has often been evicted by the time it's read again. Warp Lens has no cache model and can't see this.

<!-- results:begin -->
| | Tag | `v2_online_fused` | `v3_warp_per_row` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 196,608 | 196,608 |
| Bank-conflict passes | MODELED | 0 | 0 |
| SIMD efficiency | MODELED | 94.9% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 47,782 | 42,956 |
| Cycles × busy SMs | SIMULATED | 1,433,460 (30 SMs) | 1,288,680 (30 SMs) |
| IPC | SIMULATED | 1261.0 | 949.7 |
| Achieved occupancy | SIMULATED | 94.6% | 92.1% |
| Requests past the L1 | SIMULATED | 131,072 | 189,436 |
| L1 / L2 hit rate | SIMULATED | 33.3% / 29.9% | 3.6% / 56.7% |
| Bank-conflict cycles | SIMULATED | 0 | 0 |
| Median time, Apple GPU | MEASURED | not run | 0.734 ms |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1024 rows × 512. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16384 rows × 512; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 29 regs, 2,048 B → 36 regs, 0 B.
<!-- results:end -->
