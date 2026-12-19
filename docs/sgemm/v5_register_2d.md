# SGEMM, step 5: 2D register blocking

Source: [`v5_register_2d.cu`](../../kernels/sgemm/v5_register_2d.cu) · [← 1D register blocking](v4_register_1d.md) · [float4 loads →](v6_float4.md)

## The bottleneck before this change

v4 reuses b across rows, but still loads a fresh a for every multiply-add.

## The idea

Block both ways: each thread computes a 4×4 patch. Four values of a and four of b feed 16 multiply-adds, so there are 8 loads for 16 operations. A block now produces 64×64 elements.

## Predict before you run

How large must n be before this version fills every SM on a T4 (40 SMs, 4 blocks each)?

<details><summary>Answer</summary>

It launches (n/64)² blocks and needs 160. That takes n/64 ≥ 12.65, so n = 832 with n a multiple of 64. The T4 notebook uses n = 1024, which gives 256 blocks.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v4_register_1d.cu
+++ v5_register_2d.cu
@@ -1,32 +1,37 @@
-// v4: each thread computes 4 rows of one column, so one load of b feeds 4 multiply-adds.
+// v5: each thread computes a 4x4 patch, so 8 loads feed 16 multiply-adds.
 #include "host.h"
 
 constexpr int kT = 16;
 constexpr int kRI = 4;  // rows per thread
+constexpr int kRJ = 4;  // columns per thread
 
 __global__ void sgemm(const float* A, const float* B, float* C, int n) {
     __shared__ float As[kRI * kT][kT];
-    __shared__ float Bs[kT][kT];
+    __shared__ float Bs[kT][kRJ * kT];
     const int tx = threadIdx.x, ty = threadIdx.y;
-    const int i0 = blockIdx.y * kRI * kT + ty;  // this thread owns rows i0 + r*kT
-    const int j = blockIdx.x * kT + tx;
+    const int i0 = blockIdx.y * kRI * kT + ty;  // rows i0 + r*kT
+    const int j0 = blockIdx.x * kRJ * kT + tx;  // columns j0 + q*kT
 
-    float c[kRI] = {};
+    float c[kRI][kRJ] = {};
     for (int k0 = 0; k0 < n; k0 += kT) {
         for (int r = 0; r < kRI; ++r) As[ty + r * kT][tx] = A[(i0 + r * kT) * n + k0 + tx];
-        Bs[ty][tx] = B[(k0 + ty) * n + j];
+        for (int q = 0; q < kRJ; ++q) Bs[ty][tx + q * kT] = B[(k0 + ty) * n + j0 + q * kT];
         __syncthreads();
         for (int k = 0; k < kT; ++k) {
-            const float b = Bs[k][tx];
-            for (int r = 0; r < kRI; ++r) c[r] += As[ty + r * kT][k] * b;
+            float a[kRI], b[kRJ];
+            for (int r = 0; r < kRI; ++r) a[r] = As[ty + r * kT][k];
+            for (int q = 0; q < kRJ; ++q) b[q] = Bs[k][tx + q * kT];
+            for (int r = 0; r < kRI; ++r)
+                for (int q = 0; q < kRJ; ++q) c[r][q] += a[r] * b[q];
         }
         __syncthreads();
     }
-    for (int r = 0; r < kRI; ++r) C[(i0 + r * kT) * n + j] = c[r];
+    for (int r = 0; r < kRI; ++r)
+        for (int q = 0; q < kRJ; ++q) C[(i0 + r * kT) * n + j0 + q * kT] = c[r][q];
 }
 
 static void launch(SgemmProblem& p) {
-    sgemm<<<dim3(p.size / kT, p.size / (kRI * kT)), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
+    sgemm<<<dim3(p.size / (kRJ * kT), p.size / (kRI * kT)), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
 }
 
-KC_MAIN(SgemmProblem, "v4_register_1d", launch)
+KC_MAIN(SgemmProblem, "v5_register_2d", launch)
```
<!-- diff:end -->

## What to expect

Shared loads per multiply-add fall from 1.25 to 0.5, and global traffic falls again. At n = 256 there will be only 16 blocks, so nearly half of the 30 SMs get nothing to do.

## What happened

Simulated cycles go **up**, from 75,100 to 116,205. That's not a mistake in the kernel. Only 16 SMs have work, and each holds a single block at 25% occupancy. Count the SMs in use and the picture flips: cycles × busy SMs falls by 17%, so each busy SM does more per cycle. On a matrix large enough to fill the GPU, that's the number that matters.

Warp Lens also turned up a side effect. Storing the B tile takes 2 passes, because its rows are 64 words long and the two rows a warp writes land on the same banks. GPGPU-Sim reports the same 8,192 extra cycles. Padding, as in transpose v3, would fix it.

<!-- results:begin -->
| | Tag | `v4_register_1d` | `v5_register_2d` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 172,032 | 73,728 |
| Bank-conflict passes | MODELED | 0 | 8,192 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 75,100 | 116,205 |
| Cycles × busy SMs | SIMULATED | 2,253,000 (30 SMs) | 1,859,280 (16 SMs) |
| IPC | SIMULATED | 583.6 | 260.8 |
| Achieved occupancy | SIMULATED | 53.4% | 25.0% |
| Requests past the L1 | SIMULATED | 172,032 | 73,728 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 95.2% | 0.0% / 88.9% |
| Bank-conflict cycles | SIMULATED | 0 | 8,192 |
| Median time, Apple GPU | MEASURED | not run | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 256 × 256 matrices. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 1024 × 1024 matrices; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 64 regs, 5,120 B → 64 regs, 8,192 B.
<!-- results:end -->
