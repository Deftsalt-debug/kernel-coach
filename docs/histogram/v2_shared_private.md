# Histogram, step 2: Shared private copy

Source: [`v2_shared_private.cu`](../../kernels/histogram/v2_shared_private.cu) · [← Global atomics](v1_global_atomics.md) · [Per-warp copies →](v3_per_warp.md)

## The bottleneck before this change

Nearly every increment becomes its own request to the L2, and popular bins queue up there.

## The idea

Give each block a private 256-bin histogram in shared memory. All 4,096 increments stay inside the SM. At the end each thread adds one bin to the global histogram, so 256 global atomics replace 4,096, and they're perfectly coalesced.

## Predict before you run

Lanes 3 and 7 both increment bin 100. Does that cost an extra pass?

<details><summary>Answer</summary>

Warp Lens says yes and GPGPU-Sim says no. Two loads of one word can share a pass, but two increments can't, because each must see the other's result. GPGPU-Sim treats atomics like loads here. The T4 has a counter for it (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom`), and the notebook collects it if profiling is allowed.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v1_global_atomics.cu
+++ v2_shared_private.cu
@@ -1,3 +1,3 @@
-// v1: one global atomic per input element.
+// v2: each block counts into a private histogram in shared memory, then merges it once.
 #include "host.h"
 
@@ -6,9 +6,16 @@
 
 __global__ void histogram(const unsigned char* x, unsigned int* hist, int n) {
-    const int first = blockIdx.x * kBlock * kPerThread + threadIdx.x;
+    __shared__ unsigned int local[kBins];
+    const int t = threadIdx.x;
+    local[t] = 0;  // kBlock == kBins, so each thread clears one bin
+    __syncthreads();
+
+    const int first = blockIdx.x * kBlock * kPerThread + t;
     for (int k = 0; k < kPerThread; ++k) {
         const int i = first + k * kBlock;
-        if (i < n) atomicAdd(&hist[x[i]], 1u);
+        if (i < n) atomicAdd(&local[x[i]], 1u);
     }
+    __syncthreads();
+    atomicAdd(&hist[t], local[t]);
 }
 
@@ -18,3 +25,3 @@
 }
 
-KC_MAIN(HistogramProblem, "v1_global_atomics", launch)
+KC_MAIN(HistogramProblem, "v2_shared_private", launch)
```
<!-- diff:end -->

## What to expect

Global requests should fall by more than 15×. Shared atomics take over the contention, and the question becomes how much they cost when several lanes pick the same bin or bank.

## What happened

Global requests fall 17×, from 709,296 to 40,960, and cycles fall 7.2×, from 154,217 to 21,276.

This is where the two tools genuinely disagree. Warp Lens counts 3.53 passes per shared atomic and GPGPU-Sim counts 3.04, because Warp Lens makes lanes that hit the same bin take turns. [docs/VALIDATION.md](../VALIDATION.md) goes into it.

<!-- results:begin -->
| | Tag | `v1_global_atomics` | `v2_shared_private` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 709,296 | 40,960 |
| Bank-conflict passes | MODELED | 0 | 82,804 |
| SIMD efficiency | MODELED | 100.0% | 100.0% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 154,217 | 21,276 |
| Cycles × busy SMs | SIMULATED | 4,626,510 (30 SMs) | 638,280 (30 SMs) |
| IPC | SIMULATED | 45.5 | 363.5 |
| Achieved occupancy | SIMULATED | 97.0% | 85.6% |
| Requests past the L1 | SIMULATED | 709,296 | 40,960 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 100.0% | 0.0% / 99.9% |
| Bank-conflict cycles | SIMULATED | 0 | 66,926 |
| Median time, Apple GPU | MEASURED | 2.893 ms | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1,048,576 bytes, 256 bins. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16,777,216 bytes, 256 bins; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 17 regs, 0 B → 17 regs, 1,024 B.
<!-- results:end -->
