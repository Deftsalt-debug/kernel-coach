# Reduction, step 2: Shared-memory tree

Source: [`v2_shared_tree.cu`](../../kernels/reduction/v2_shared_tree.cu) · [← Naive atomics](v1_naive_atomic.md) · [Sequential addressing →](v3_sequential_addressing.md)

## The bottleneck before this change

In v1 every element causes a global atomic on one address. The adds themselves are cheap. Queueing for that address is not.

## The idea

Addition is associative enough for our tolerance, so a block can add its own 256 values first. Each thread puts its value in shared memory, and then pairs are added in 8 rounds (256 → 128 → … → 1). Only the block's total goes to the global counter, so atomics drop from 256 per block to 1.

This version uses *interleaved* addressing: after round k, live values sit 2ᵏ words apart.

## Predict before you run

In the round where `stride` is 16, the 8 active threads access `s[t * 32]`. Which banks do they hit, and how many passes does that take?

<details><summary>Answer</summary>

Word index 32t is always bank 0, so all 8 lanes queue on one bank: 8 passes for the read of `s[left]`. `s[left + 16]` is always bank 16, for another 8 passes. Moving the same 8 words without conflicts would take 1 pass each.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v1_naive_atomic.cu
+++ v2_shared_tree.cu
@@ -1,3 +1,3 @@
-// v1: every thread adds its element straight into one global counter.
+// v2: reduce inside the block with a tree in shared memory, then do one atomic per block.
 #include "host.h"
 
@@ -5,6 +5,16 @@
 
 __global__ void reduce(const float* x, float* out, int n) {
-    const int i = blockIdx.x * blockDim.x + threadIdx.x;
-    if (i < n) atomicAdd(out, x[i]);
+    __shared__ float s[kBlock];
+    const int t = threadIdx.x;
+    const int i = blockIdx.x * kBlock + t;
+    s[t] = i < n ? x[i] : 0.0f;
+
+    // Interleaved addressing: partial sums stay spread out at multiples of 2*stride.
+    for (int stride = 1; stride < kBlock; stride *= 2) {
+        __syncthreads();
+        const int left = t * 2 * stride;
+        if (left < kBlock) s[left] += s[left + stride];
+    }
+    if (t == 0) atomicAdd(out, s[0]);
 }
 
@@ -14,3 +24,3 @@
 }
 
-KC_MAIN(ReductionProblem, "v1_naive_atomic", launch)
+KC_MAIN(ReductionProblem, "v2_shared_tree", launch)
```
<!-- diff:end -->

## What to expect

Global requests should fall by almost 9×, since only the loads and one atomic per block remain. There is a new cost, though. With a stride of 16 or more, a warp's accesses land on very few of the 32 banks, so late rounds should show heavy bank conflicts.

## What happened

Conflicts do appear: 430,080 extra passes over the run, and both tools report the same number. Warp Lens puts the average shared load at 3.8 passes. Even so, this version takes 19× fewer cycles than v1 (54,945 against 1,066,299), because global requests fall from 1,179,648 to 135,168 and almost none of them are atomics. Trading slow global atomics for conflicted shared accesses is still a very good trade.

<!-- results:begin -->
| | Tag | `v1_naive_atomic` | `v2_shared_tree` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 1,179,648 | 135,168 |
| Bank-conflict passes | MODELED | 0 | 430,080 |
| SIMD efficiency | MODELED | 100.0% | 98.7% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 1,066,299 | 54,945 |
| Cycles × busy SMs | SIMULATED | 31,988,970 (30 SMs) | 1,648,350 (30 SMs) |
| IPC | SIMULATED | 14.8 | 934.9 |
| Achieved occupancy | SIMULATED | 83.4% | 80.6% |
| Requests past the L1 | SIMULATED | 1,179,648 | 135,168 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 88.9% | 0.0% / 3.0% |
| Bank-conflict cycles | SIMULATED | 0 | 430,080 |
| Median time, Apple GPU | MEASURED | 0.843 ms | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1,048,576 floats. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16,777,216 floats; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 6 regs, 0 B → 12 regs, 1,024 B.
<!-- results:end -->
