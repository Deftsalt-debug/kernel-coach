# Softmax, step 2: Fused online

Source: [`v2_online_fused.cu`](../../kernels/softmax/v2_online_fused.cu) · [← Three passes](v1_three_pass.md) · [Warp per row →](v3_warp_per_row.md)

## The bottleneck before this change

Three kernels mean three launches and three trips through the input. The max and the sum are separate only because the sum seems to need the final max.

## The idea

It doesn't. Keep a running pair (m, s) with s = Σ exp(x − m). When a larger value arrives, rescale s by `exp(m_old − m_new)` and carry on. Two pairs merge the same way, so the block's tree can combine them. This is the online softmax that FlashAttention builds on.

## Predict before you run

Merging two pairs uses `s * exp(m - top) + s2 * exp(m2 - top)`. Why can't this overflow?

<details><summary>Answer</summary>

`top` is the larger of the two maxima, so both exponents are ≤ 0 and both factors are ≤ 1. The result is at most s + s2, which never exceeds the number of elements in the row.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v1_three_pass.cu
+++ v2_online_fused.cu
@@ -1,50 +1,43 @@
-// v1: three kernels, one per mathematical step. Each one reads the whole input again.
+// v2: online softmax. Max and sum are found together in one pass, so three kernels become one.
 #include "host.h"
 
 constexpr int kBlock = 256;  // one block per row
 
-__global__ void row_max(const float* x, float* maxes) {
-    __shared__ float s[kBlock];
+// A running (max, sum) pair, where sum = sum(exp(v - max)) over the values seen so far. When the
+// max grows, the old sum is rescaled instead of being recomputed.
+__device__ inline void merge(float& m, float& s, float m2, float s2) {
+    const float top = fmaxf(m, m2);
+    s = s * expf(m - top) + s2 * expf(m2 - top);
+    m = top;
+}
+
+__global__ void softmax(const float* x, float* y) {
+    __shared__ float ms[kBlock];
+    __shared__ float ss[kBlock];
     const int t = threadIdx.x;
     const float* row = x + blockIdx.x * kCols;
-    float m = row[t];
-    for (int c = t + kBlock; c < kCols; c += kBlock) m = fmaxf(m, row[c]);
-    s[t] = m;
+
+    float m = row[t], s = 1.0f;
+    for (int c = t + kBlock; c < kCols; c += kBlock) merge(m, s, row[c], 1.0f);
+
+    ms[t] = m;
+    ss[t] = s;
     for (int half = kBlock / 2; half > 0; half /= 2) {
         __syncthreads();
-        if (t < half) s[t] = fmaxf(s[t], s[t + half]);
+        if (t < half) {
+            m = ms[t];
+            s = ss[t];
+            merge(m, s, ms[t + half], ss[t + half]);
+            ms[t] = m;
+            ss[t] = s;
+        }
     }
-    if (t == 0) maxes[blockIdx.x] = s[0];
-}
-
-__global__ void row_sum(const float* x, const float* maxes, float* sums) {
-    __shared__ float s[kBlock];
-    const int t = threadIdx.x;
-    const float* row = x + blockIdx.x * kCols;
-    const float m = maxes[blockIdx.x];
-    float sum = 0.0f;
-    for (int c = t; c < kCols; c += kBlock) sum += expf(row[c] - m);
-    s[t] = sum;
-    for (int half = kBlock / 2; half > 0; half /= 2) {
-        __syncthreads();
-        if (t < half) s[t] += s[t + half];
-    }
-    if (t == 0) sums[blockIdx.x] = s[0];
-}
-
-__global__ void row_scale(const float* x, const float* maxes, const float* sums, float* y) {
-    const int t = threadIdx.x;
-    const float* row = x + blockIdx.x * kCols;
-    const float m = maxes[blockIdx.x];
-    const float inv = 1.0f / sums[blockIdx.x];
+    __syncthreads();
+    m = ms[0];
+    const float inv = 1.0f / ss[0];
     for (int c = t; c < kCols; c += kBlock) y[blockIdx.x * kCols + c] = expf(row[c] - m) * inv;
 }
 
-static void launch(SoftmaxProblem& p) {
-    p.writes_row_max = true;
-    row_max<<<p.size, kBlock>>>(p.d_x, p.d_max);
-    row_sum<<<p.size, kBlock>>>(p.d_x, p.d_max, p.d_sum);
-    row_scale<<<p.size, kBlock>>>(p.d_x, p.d_max, p.d_sum, p.d_y);
-}
+static void launch(SoftmaxProblem& p) { softmax<<<p.size, kBlock>>>(p.d_x, p.d_y); }
 
-KC_MAIN(SoftmaxProblem, "v1_three_pass", launch)
+KC_MAIN(SoftmaxProblem, "v2_online_fused", launch)
```
<!-- diff:end -->

## What to expect

One launch instead of three, and two reads of the input instead of three. The second read should hit the L1, because the same block read the row moments earlier. The merge costs two `exp` calls, so there's more arithmetic.

## What happened

Cycles fall by 25%, from 64,016 to 47,782, and traffic past the L1 halves, from 266,573 to 131,072. A third of L1 accesses hit, which is the whole second read. SIMD efficiency is 92%: in late rounds of the tree only a few lanes do the merge.

<!-- results:begin -->
| | Tag | `v1_three_pass` | `v2_online_fused` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 288,768 | 196,608 |
| Bank-conflict passes | MODELED | 0 | 0 |
| SIMD efficiency | MODELED | 98.8% | 94.9% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 64,016 | 47,782 |
| Cycles × busy SMs | SIMULATED | 1,920,480 (30 SMs) | 1,433,460 (30 SMs) |
| IPC | SIMULATED | 1118.0 | 1261.0 |
| Achieved occupancy | SIMULATED | 85.6% | 94.6% |
| Requests past the L1 | SIMULATED | 266,573 | 131,072 |
| L1 / L2 hit rate | SIMULATED | 7.8% / 64.8% | 33.3% / 29.9% |
| Bank-conflict cycles | SIMULATED | 0 | 0 |
| Median time, Apple GPU | MEASURED | 1.335 ms | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1024 rows × 512. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16384 rows × 512; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 20 regs, 0 B, 22 regs, 1,024 B, 38 regs, 1,024 B → 29 regs, 2,048 B.
<!-- results:end -->
