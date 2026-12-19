# Reduction, step 3: Sequential addressing

Source: [`v3_sequential_addressing.cu`](../../kernels/reduction/v3_sequential_addressing.cu) · [← Shared-memory tree](v2_shared_tree.md) · [Warp shuffle →](v4_warp_shuffle.md)

## The bottleneck before this change

The tree in v2 spreads live values apart as it shrinks. Their spacing is a power of two, and so is the number of banks, so accesses pile up on a few banks.

## The idea

Keep the same tree, but pack the survivors. In each round, thread t < half adds `s[t + half]` into `s[t]`. Live values always fill `s[0..half)`, so a warp reads 32 consecutive words, one per bank.

## Predict before you run

Does this change reduce the number of shared-memory *instructions*? If not, where does the time saving come from?

<details><summary>Answer</summary>

No. Warp Lens and GPGPU-Sim both count the same 102,400 loads and 81,920 stores before and after. Each instruction simply finishes in one pass instead of several, so it holds the load/store unit for less time.

</details>

## The diff

<!-- diff:begin -->
```diff
--- v2_shared_tree.cu
+++ v3_sequential_addressing.cu
@@ -1,3 +1,3 @@
-// v2: reduce inside the block with a tree in shared memory, then do one atomic per block.
+// v3: same tree, but partial sums are always packed into the front of the array.
 #include "host.h"
 
@@ -10,9 +10,8 @@
     s[t] = i < n ? x[i] : 0.0f;
 
-    // Interleaved addressing: partial sums stay spread out at multiples of 2*stride.
-    for (int stride = 1; stride < kBlock; stride *= 2) {
+    // Sequential addressing: live values occupy s[0..half), so a warp touches consecutive words.
+    for (int half = kBlock / 2; half > 0; half /= 2) {
         __syncthreads();
-        const int left = t * 2 * stride;
-        if (left < kBlock) s[left] += s[left + stride];
+        if (t < half) s[t] += s[t + half];
     }
     if (t == 0) atomicAdd(out, s[0]);
@@ -24,3 +23,3 @@
 }
 
-KC_MAIN(ReductionProblem, "v2_shared_tree", launch)
+KC_MAIN(ReductionProblem, "v3_sequential_addressing", launch)
```
<!-- diff:end -->

## What to expect

Bank conflicts should go to zero. Nothing else changes: same loads, same atomics, same number of rounds. The gain is therefore limited to the share of time v2 spent in conflicts.

## What happened

Both tools agree that all 430,080 conflict passes disappear. Simulated cycles drop by about 12%, from 54,945 to 48,167. That's a modest gain for a complete fix, which tells you bank conflicts were never this kernel's main cost. Loading one element per thread is.

<!-- results:begin -->
| | Tag | `v2_shared_tree` | `v3_sequential_addressing` |
|---|---|---|---|
| Global requests (32 B) | MODELED | 135,168 | 135,168 |
| Bank-conflict passes | MODELED | 430,080 | 0 |
| SIMD efficiency | MODELED | 98.7% | 98.5% |
| Theoretical occupancy | MODELED | 100.0% | 100.0% |
| Cycles | SIMULATED | 54,945 | 48,167 |
| Cycles × busy SMs | SIMULATED | 1,648,350 (30 SMs) | 1,445,010 (30 SMs) |
| IPC | SIMULATED | 934.9 | 1023.1 |
| Achieved occupancy | SIMULATED | 80.6% | 78.9% |
| Requests past the L1 | SIMULATED | 135,168 | 135,168 |
| L1 / L2 hit rate | SIMULATED | 0.0% / 3.0% | 0.0% / 3.0% |
| Bank-conflict cycles | SIMULATED | 430,080 | 0 |
| Median time, Apple GPU | MEASURED | not run | not run |
| Median time, T4 | MEASURED | not run | not run |

MODELED by Warp Lens, sm_75; SIMULATED by GPGPU-Sim c3eeb6d19016, config SM75_RTX2060; both at 1,048,576 floats. Apple GPU: Apple M4 (10-core GPU, macOS 27.3) at 16,777,216 floats; only the naive and best versions are ported. T4: not run yet. Registers and shared memory per kernel, from ptxas: 12 regs, 1,024 B → 10 regs, 1,024 B.
<!-- results:end -->
