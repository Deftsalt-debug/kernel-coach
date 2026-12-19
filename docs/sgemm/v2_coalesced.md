# SGEMM, step 2: Coalesced

Source: [`v2_coalesced.cu`](../../kernels/sgemm/v2_coalesced.cu) · [← Naive](v1_naive.md) · [Shared tiling →](v3_shared_tiling.md)

## The bottleneck before this change

Each load of A touches 16 sectors because the warp runs down the rows of A.

## The idea

Swap the mapping: x now picks the column. The 32 lanes read 16 consecutive values of B, and all lanes in a row share one value of A. The algorithm is identical. Only the assignment of threads to elements changed.

## Predict before you run

Why did cycles only halve when requests dropped by 4.25×?

<details><summary>Answer</summary>

Once the L1 was no longer swamped, something else became the limit. In v1 issue slots are mostly lost to a stalled pipeline (31 million). In v2 they're lost waiting for operands (15 million), which is the latency of getting every a and b through the L1. The next step attacks that.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v1_naive.cu
+++ v2_coalesced.cu
@@ -1,3 +1,3 @@
-// v1: one thread per output element, with threadIdx.x running down the rows.
+// v2: swap the thread mapping, so a warp walks along a row of B and C.
 #include "host.h"
 
@@ -5,6 +5,6 @@
 
 __global__ void sgemm(const float* A, const float* B, float* C, int n) {
-    const int i = blockIdx.x * kT + threadIdx.x;  // row: varies fastest inside a warp
-    const int j = blockIdx.y * kT + threadIdx.y;
+    const int i = blockIdx.y * kT + threadIdx.y;
+    const int j = blockIdx.x * kT + threadIdx.x;  // column: varies fastest inside a warp
     float c = 0.0f;
     for (int k = 0; k < n; ++k) c += A[i * n + k] * B[k * n + j];
@@ -16,3 +16,3 @@
 }
 
-KC_MAIN(SgemmProblem, "v1_naive", launch)
+KC_MAIN(SgemmProblem, "v2_coalesced", launch)
```
<!-- diff:end -->

## What to expect

B: 16 consecutive floats are 64 bytes, so 2 sectors. A: two distinct addresses, so 2 sectors. That is 2 requests per load instead of 8.5, 4.25× fewer.

## What happened

Requests fall by exactly 4.25×, and cycles fall 1.9×, from 390,794 to 207,788. The traffic past the L1 barely moves (266,624 to 240,640), so this wasn't a bandwidth problem. The gain came from asking the L1 for less.

<!-- results:begin -->
| | Tag | `v1_naive` | `v2_coalesced` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 8,945,664 | 2,105,344 |
| Bank-conflict passes | MODELED | 0 | 0 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 390,794 | 207,788 |
| Cycles × busy SMs | SIMULATED | 11,723,820 (30 SMs) | 6,233,640 (30 SMs) |
| IPC | SIMULATED | 231.4 | 435.2 |
| Achieved occupancy | SIMULATED | 96.3% | 95.5% |
| Requests past the L1 | SIMULATED | 266,624 | 240,640 |
| L1 / L2 hit rate | SIMULATED | 97.3% / 96.9% | 88.6% / 96.6% |
| Bank-conflict cycles | SIMULATED | 0 | 0 |
| Median time, Apple GPU | MEASURED | 11.213 ms | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 256 × 256 matrices. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 1024 × 1024 matrices; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 52 regs, 0 B → 52 regs, 0 B.
<!-- results:end -->
