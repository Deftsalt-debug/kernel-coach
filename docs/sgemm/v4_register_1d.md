# SGEMM, step 4: 1D register blocking

Source: [`v4_register_1d.cu`](../../kernels/sgemm/v4_register_1d.cu) · [← Shared tiling](v3_shared_tiling.md) · [2D register blocking →](v5_register_2d.md)

## The bottleneck before this change

Every multiply-add in v3 needs two shared loads, one for a and one for b. Loads outnumber arithmetic two to one.

## The idea

Give each thread 4 rows of C. One b then feeds 4 multiply-adds, so it's loaded once and reused from a register. The block now computes a 64×16 patch.

## Predict before you run

Registers per thread go from 60 to 64. With 256-thread blocks on Turing, how many registers could a thread use before occupancy drops?

<details><summary>Answer</summary>

An SM has 65,536 registers and 32 warps × 32 lanes = 1,024 threads at full occupancy, so 64 each. At 65 the allocation rounds up to 72, only 3 blocks fit, and occupancy drops to 75%. This kernel sits exactly on the edge.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v3_shared_tiling.cu
+++ v4_register_1d.cu
@@ -1,28 +1,32 @@
-// v3: the block loads 16x16 tiles of A and B into shared memory, and each value is reused 16 times.
+// v4: each thread computes 4 rows of one column, so one load of b feeds 4 multiply-adds.
 #include "host.h"
 
 constexpr int kT = 16;
+constexpr int kRI = 4;  // rows per thread
 
 __global__ void sgemm(const float* A, const float* B, float* C, int n) {
-    __shared__ float As[kT][kT];
+    __shared__ float As[kRI * kT][kT];
     __shared__ float Bs[kT][kT];
     const int tx = threadIdx.x, ty = threadIdx.y;
-    const int i = blockIdx.y * kT + ty;
+    const int i0 = blockIdx.y * kRI * kT + ty;  // this thread owns rows i0 + r*kT
     const int j = blockIdx.x * kT + tx;
 
-    float c = 0.0f;
+    float c[kRI] = {};
     for (int k0 = 0; k0 < n; k0 += kT) {
-        As[ty][tx] = A[i * n + k0 + tx];
+        for (int r = 0; r < kRI; ++r) As[ty + r * kT][tx] = A[(i0 + r * kT) * n + k0 + tx];
         Bs[ty][tx] = B[(k0 + ty) * n + j];
         __syncthreads();
-        for (int k = 0; k < kT; ++k) c += As[ty][k] * Bs[k][tx];
+        for (int k = 0; k < kT; ++k) {
+            const float b = Bs[k][tx];
+            for (int r = 0; r < kRI; ++r) c[r] += As[ty + r * kT][k] * b;
+        }
         __syncthreads();
     }
-    C[i * n + j] = c;
+    for (int r = 0; r < kRI; ++r) C[(i0 + r * kT) * n + j] = c[r];
 }
 
 static void launch(SgemmProblem& p) {
-    sgemm<<<dim3(p.size / kT, p.size / kT), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
+    sgemm<<<dim3(p.size / kT, p.size / (kRI * kT)), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
 }
 
-KC_MAIN(SgemmProblem, "v3_shared_tiling", launch)
+KC_MAIN(SgemmProblem, "v4_register_1d", launch)
```
<!-- diff:end -->

## What to expect

Shared loads per multiply-add fall from 2 to 1.25. Each tile of B also serves 4 times as many rows, so global loads fall too. The cost is more registers and a quarter as many blocks.

## What happened

Warp instructions fall by 32% and cycles by 15%, from 88,774 to 75,100. Achieved occupancy falls from 98% to 53%. That isn't a register limit: ptxas reports 64 registers, and 4 blocks still fit. At n = 256 there are only 64 blocks for 30 SMs, about 2 each.

<!-- results:begin -->
| | Tag | `v3_shared_tiling` | `v4_register_1d` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 270,336 | 172,032 |
| Bank-conflict passes | MODELED | 0 | 0 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 88,774 | 75,100 |
| Cycles × busy SMs | SIMULATED | 2,663,220 (30 SMs) | 2,253,000 (30 SMs) |
| IPC | SIMULATED | 727.2 | 583.6 |
| Achieved occupancy | SIMULATED | 97.9% | 53.4% |
| Requests past the L1 | SIMULATED | 227,776 | 172,032 |
| L1 / L2 hit rate | SIMULATED | 15.7% / 96.4% | 0.0% / 95.2% |
| Bank-conflict cycles | SIMULATED | 0 | 0 |
| Median time, Apple GPU | MEASURED | not run | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 256 × 256 matrices. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 1024 × 1024 matrices; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 60 regs, 2,048 B → 64 regs, 5,120 B.
<!-- results:end -->
