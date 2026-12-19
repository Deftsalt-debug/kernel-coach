# SGEMM, step 3: Shared tiling

Source: [`v3_shared_tiling.cu`](../../kernels/sgemm/v3_shared_tiling.cu) · [← Coalesced](v2_coalesced.md) · [1D register blocking →](v4_register_1d.md)

## The bottleneck before this change

Each value of A and B is fetched through the L1 again by every thread that needs it, and every fetch pays the cache's latency.

## The idea

Load a 16×16 tile of A and one of B into shared memory, then let all 256 threads multiply from there. Each loaded value gets used 16 times.

## Predict before you run

This version adds two barriers per tile. Why are both needed?

<details><summary>Answer</summary>

The first stops threads from reading the tile before everyone has written their part. The second stops a fast thread from overwriting the tile with the next one while others are still reading it. `tests/python/test_cpp_runner.py` deletes each barrier and confirms that the answer breaks.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v2_coalesced.cu
+++ v3_shared_tiling.cu
@@ -1,3 +1,3 @@
-// v2: swap the thread mapping, so a warp walks along a row of B and C.
+// v3: the block loads 16x16 tiles of A and B into shared memory, and each value is reused 16 times.
 #include "host.h"
 
@@ -5,8 +5,18 @@
 
 __global__ void sgemm(const float* A, const float* B, float* C, int n) {
-    const int i = blockIdx.y * kT + threadIdx.y;
-    const int j = blockIdx.x * kT + threadIdx.x;  // column: varies fastest inside a warp
+    __shared__ float As[kT][kT];
+    __shared__ float Bs[kT][kT];
+    const int tx = threadIdx.x, ty = threadIdx.y;
+    const int i = blockIdx.y * kT + ty;
+    const int j = blockIdx.x * kT + tx;
+
     float c = 0.0f;
-    for (int k = 0; k < n; ++k) c += A[i * n + k] * B[k * n + j];
+    for (int k0 = 0; k0 < n; k0 += kT) {
+        As[ty][tx] = A[i * n + k0 + tx];
+        Bs[ty][tx] = B[(k0 + ty) * n + j];
+        __syncthreads();
+        for (int k = 0; k < kT; ++k) c += As[ty][k] * Bs[k][tx];
+        __syncthreads();
+    }
     C[i * n + j] = c;
 }
@@ -16,3 +26,3 @@
 }
 
-KC_MAIN(SgemmProblem, "v2_coalesced", launch)
+KC_MAIN(SgemmProblem, "v3_shared_tiling", launch)
```
<!-- diff:end -->

## What to expect

Global loads should fall by 16× as instructions: one per thread per tile instead of 16. Each is now fully coalesced at 4 requests, so total requests should fall by about 8×.

## What happened

Requests drop 7.8×, and cycles drop 2.3×, from 207,788 to 88,774. Traffic past the L1 hardly changes again (240,640 to 227,776). The L1 was already providing the reuse. Shared memory provides the same reuse with lower latency and no tag lookups.

<!-- results:begin -->
| | Tag | `v2_coalesced` | `v3_shared_tiling` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 2,105,344 | 270,336 |
| Bank-conflict passes | MODELED | 0 | 0 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 207,788 | 88,774 |
| Cycles × busy SMs | SIMULATED | 6,233,640 (30 SMs) | 2,663,220 (30 SMs) |
| IPC | SIMULATED | 435.2 | 727.2 |
| Achieved occupancy | SIMULATED | 95.5% | 97.9% |
| Requests past the L1 | SIMULATED | 240,640 | 227,776 |
| L1 / L2 hit rate | SIMULATED | 88.6% / 96.6% | 15.7% / 96.4% |
| Bank-conflict cycles | SIMULATED | 0 | 0 |
| Median time, Apple GPU | MEASURED | not run | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 256 × 256 matrices. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 1024 × 1024 matrices; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 52 regs, 0 B → 60 regs, 2,048 B.
<!-- results:end -->
