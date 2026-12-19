# SGEMM, step 6: float4 loads

Source: [`v6_float4.cu`](../../kernels/sgemm/v6_float4.cu) · [← 2D register blocking](v5_register_2d.md)

## The bottleneck before this change

v5 does 8 separate 4-byte loads for each step of k. Each one is an instruction to issue and a latency to wait for.

## The idea

Load `float4`s. One 16-byte load replaces four 4-byte loads, for global and shared memory alike. The thread's 4 columns become adjacent, so they fit in one vector. Each tile is then exactly 256 float4s: one load per thread.

## Predict before you run

A warp loads 32 consecutive float4s from shared memory. What's the fewest passes it can take?

<details><summary>Answer</summary>

4. That's 128 words, and 32 banks deliver one word each per pass. `test_float4_needs_four_passes_even_when_perfectly_spread` covers it.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v5_register_2d.cu
+++ v6_float4.cu
@@ -1,37 +1,57 @@
-// v5: each thread computes a 4x4 patch, so 8 loads feed 16 multiply-adds.
+// v6: same 4x4 patch, but every load moves a float4, so there are 4x fewer load instructions.
 #include "host.h"
 
 constexpr int kT = 16;
-constexpr int kRI = 4;  // rows per thread
-constexpr int kRJ = 4;  // columns per thread
+constexpr int kRI = 4;       // rows per thread
+constexpr int kRJ = 4;       // columns per thread: one float4
+constexpr int kQ = kT / 4;   // float4s per row of the A tile
 
-__global__ void sgemm(const float* A, const float* B, float* C, int n) {
-    __shared__ float As[kRI * kT][kT];
-    __shared__ float Bs[kT][kRJ * kT];
+__device__ inline void axpy4(float4& c, float a, const float4& b) {
+    c.x += a * b.x;
+    c.y += a * b.y;
+    c.z += a * b.z;
+    c.w += a * b.w;
+}
+
+__global__ void sgemm(const float4* A, const float4* B, float4* C, int n) {
+    __shared__ float4 As[kRI * kT][kQ];
+    __shared__ float4 Bs[kT][kT];
     const int tx = threadIdx.x, ty = threadIdx.y;
-    const int i0 = blockIdx.y * kRI * kT + ty;  // rows i0 + r*kT
-    const int j0 = blockIdx.x * kRJ * kT + tx;  // columns j0 + q*kT
+    const int tid = ty * kT + tx;
+    const int n4 = n / 4;                       // row length in float4s
+    const int i0 = blockIdx.y * kRI * kT;
+    const int j4 = blockIdx.x * kT + tx;        // this thread's float4 column
 
-    float c[kRI][kRJ] = {};
+    float4 c[kRI];
+    for (int r = 0; r < kRI; ++r) c[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
+
     for (int k0 = 0; k0 < n; k0 += kT) {
-        for (int r = 0; r < kRI; ++r) As[ty + r * kT][tx] = A[(i0 + r * kT) * n + k0 + tx];
-        for (int q = 0; q < kRJ; ++q) Bs[ty][tx + q * kT] = B[(k0 + ty) * n + j0 + q * kT];
+        // Each tile is exactly 256 float4s, so every thread loads one of each.
+        As[tid / kQ][tid % kQ] = A[(i0 + tid / kQ) * n4 + k0 / 4 + tid % kQ];
+        Bs[ty][tx] = B[(k0 + ty) * n4 + j4];
         __syncthreads();
-        for (int k = 0; k < kT; ++k) {
-            float a[kRI], b[kRJ];
-            for (int r = 0; r < kRI; ++r) a[r] = As[ty + r * kT][k];
-            for (int q = 0; q < kRJ; ++q) b[q] = Bs[k][tx + q * kT];
-            for (int r = 0; r < kRI; ++r)
-                for (int q = 0; q < kRJ; ++q) c[r][q] += a[r] * b[q];
+        for (int k4 = 0; k4 < kQ; ++k4) {
+            const float4 b0 = Bs[4 * k4 + 0][tx];
+            const float4 b1 = Bs[4 * k4 + 1][tx];
+            const float4 b2 = Bs[4 * k4 + 2][tx];
+            const float4 b3 = Bs[4 * k4 + 3][tx];
+            for (int r = 0; r < kRI; ++r) {
+                const float4 a = As[ty + r * kT][k4];
+                axpy4(c[r], a.x, b0);
+                axpy4(c[r], a.y, b1);
+                axpy4(c[r], a.z, b2);
+                axpy4(c[r], a.w, b3);
+            }
         }
         __syncthreads();
     }
-    for (int r = 0; r < kRI; ++r)
-        for (int q = 0; q < kRJ; ++q) C[(i0 + r * kT) * n + j0 + q * kT] = c[r][q];
+    for (int r = 0; r < kRI; ++r) C[(i0 + ty + r * kT) * n4 + j4] = c[r];
 }
 
 static void launch(SgemmProblem& p) {
-    sgemm<<<dim3(p.size / (kRJ * kT), p.size / (kRI * kT)), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
+    sgemm<<<dim3(p.size / (kRJ * kT), p.size / (kRI * kT)), dim3(kT, kT)>>>(
+        reinterpret_cast<const float4*>(p.d_a), reinterpret_cast<const float4*>(p.d_b),
+        reinterpret_cast<float4*>(p.d_c), p.size);
 }
 
-KC_MAIN(SgemmProblem, "v5_register_2d", launch)
+KC_MAIN(SgemmProblem, "v6_float4", launch)
```
<!-- diff:end -->

## What to expect

The same bytes should move with a quarter of the load instructions. Each load carries four times the data, so requests per load go up to 16, and the total stays the same.

## What happened

Shared loads drop 4×, from 262,144 to 65,536, and total requests are identical (73,728). Cycles fall 2.5×, from 116,205 to 46,442, although warp instructions only fall by 28%. The difference is waiting: issue slots lost to operands that aren't ready drop from 5.8 to 1.7 million. With only 8 warps per SM, there aren't enough other warps to hide load latency, so removing loads pays off twice.

The two tools disagree on bank conflicts here: Warp Lens says 0, GPGPU-Sim says 45,056. They count the same passes, but GPGPU-Sim calls every pass after the first a conflict. A full warp moving float4s needs 4 passes even with a perfect layout.

<!-- results:begin -->
| | Tag | `v5_register_2d` | `v6_float4` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 73,728 | 73,728 |
| Bank-conflict passes | MODELED | 8,192 | 0 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 116,205 | 46,442 |
| Cycles × busy SMs | SIMULATED | 1,859,280 (16 SMs) | 743,072 (16 SMs) |
| IPC | SIMULATED | 260.8 | 468.0 |
| Achieved occupancy | SIMULATED | 25.0% | 25.0% |
| Requests past the L1 | SIMULATED | 73,728 | 73,728 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 88.9% | 0.0% / 88.9% |
| Bank-conflict cycles | SIMULATED | 8,192 | 45,056 |
| Median time, Apple GPU | MEASURED | not run | 1.916 ms |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 256 × 256 matrices. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 1024 × 1024 matrices; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 64 regs, 8,192 B → 64 regs, 8,192 B.
<!-- results:end -->
