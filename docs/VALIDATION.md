# Warp Lens against GPGPU-Sim

Warp Lens predicts what a warp does to the memory system without running a GPU. This page checks those
predictions (MODELED) against GPGPU-Sim (SIMULATED) for all 20 versions.

The comparison means something because the two share no code:

- **Warp Lens** runs a Python port of the kernel under numba-cuda's CPU simulator. It records each
  thread's lines and addresses, rebuilds the warps, and applies the rules in
  [`warplens/model.py`](../warplens/model.py).
- **GPGPU-Sim** executes the PTX that nvcc compiled from the `.cu` file, on a cycle-level model of an
  RTX 2060.

Both run the same problem size on the same input. `kcoach validate` writes every comparison to
[`results/agreement.json`](../results/agreement.json), and a test fails if a difference above 2% has no
stated cause.

<!-- agreement:begin -->
Warp Lens (Warp Lens, sm_75) and GPGPU-Sim c3eeb6d19016, config SM75_RTX2060 use the same problem sizes.

| Quantity | Agree within 2% |
|---|---|
| warp instructions | 70 of 70 |
| requests or passes per instruction | 68 of 70 |
| bank-conflict passes | 17 of 20 |
| global requests reaching the L2 | 14 of 20 |
| SIMD efficiency | 15 of 20 |
| occupancy | 3 of 20 |

The table lists every disagreement outside that tolerance.

| Version | Quantity | MODELED | SIMULATED | Cause |
|---|---|---|---|---|
| reduction v1 | occupancy | 1.000 | 0.834 | slot-turnover |
| reduction v2 | SIMD efficiency | 0.987 | 0.938 | line-weighting |
| reduction v2 | occupancy | 1.000 | 0.806 | slot-turnover |
| reduction v3 | SIMD efficiency | 0.985 | 0.954 | line-weighting |
| reduction v3 | occupancy | 1.000 | 0.789 | slot-turnover |
| reduction v4 | SIMD efficiency | 0.963 | 0.862 | line-weighting |
| reduction v4 | occupancy | 1.000 | 0.674 | slot-turnover |
| reduction v5 | SIMD efficiency | 0.989 | 0.925 | line-weighting |
| reduction v5 | occupancy | 1.000 | 0.835 | slot-turnover |
| transpose v1 | occupancy | 1.000 | 0.646 | slot-turnover |
| transpose v2 | occupancy | 1.000 | 0.950 | slot-turnover |
| transpose v3 | occupancy | 1.000 | 0.923 | slot-turnover |
| sgemm v1 | global requests reaching the L2 | 8,945,664 | 266,624 | no-cache-model |
| sgemm v1 | occupancy | 1.000 | 0.963 | slot-turnover |
| sgemm v2 | global requests reaching the L2 | 2,105,344 | 240,640 | no-cache-model |
| sgemm v2 | occupancy | 1.000 | 0.955 | slot-turnover |
| sgemm v3 | global requests reaching the L2 | 270,336 | 227,776 | no-cache-model |
| sgemm v3 | occupancy | 1.000 | 0.979 | slot-turnover |
| sgemm v6 | bank-conflict passes | 0.000 | 45,056 | wide-access |
| softmax v1 | global requests reaching the L2 | 288,768 | 266,573 | no-cache-model |
| softmax v1 | occupancy | 1.000 | 0.856 | slot-turnover |
| softmax v2 | global requests reaching the L2 | 196,608 | 131,072 | no-cache-model |
| softmax v2 | SIMD efficiency | 0.949 | 0.920 | line-weighting |
| softmax v2 | occupancy | 1.000 | 0.946 | slot-turnover |
| softmax v3 | global requests reaching the L2 | 196,608 | 189,436 | no-cache-model |
| softmax v3 | occupancy | 1.000 | 0.921 | slot-turnover |
| histogram v1 | occupancy | 1.000 | 0.970 | slot-turnover |
| histogram v2 | shared atomic: passes per instruction | 3.527 | 3.042 | atomic-serialisation |
| histogram v2 | bank-conflict passes | 82,804 | 66,926 | atomic-serialisation |
| histogram v2 | occupancy | 1.000 | 0.856 | slot-turnover |
| histogram v3 | shared atomic: passes per instruction | 3.527 | 3.042 | atomic-serialisation |
| histogram v3 | bank-conflict passes | 82,804 | 66,926 | atomic-serialisation |
| histogram v3 | occupancy | 1.000 | 0.852 | slot-turnover |
<!-- agreement:end -->

## Where they agree

**Accesses issued, and requests or passes per access.** Every kind of access in every version matches
exactly, except shared atomics. That includes the 32-way conflict in transpose v2, the 8.5 requests per
load in naive SGEMM, and the scattered global atomics in histogram v1, which depend on the input data.

An exact match is surprising for a model that never sees the compiled code. It works because memory
accesses survive compilation. nvcc may unroll loops and reorder arithmetic, but it can't drop or merge
these loads and stores: they're separated by barriers or go to different addresses. The comparison is
also strict about *how many* warp instructions are issued, which means the divergence replay in
[`warplens/simt.py`](../warplens/simt.py) puts lanes back together at the right points.

## Where they disagree, and which one to believe

**Shared atomics (histogram v2 and v3).** When two lanes increment the same bin, Warp Lens charges two
passes and GPGPU-Sim charges one. In GPGPU-Sim, `generate_mem_accesses` counts *distinct words* per
bank. That's right for loads, where a word can be broadcast, but the code makes no exception for
atomics. Each increment has to see the result of the one before, so it can't be broadcast. Warp Lens's
rule is the more plausible one, but neither tool is evidence about real hardware. The T4 has a counter
for exactly this, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom`, and the notebook collects it
when profiling is allowed.

**Bank conflicts with float4 (SGEMM v6).** The pass counts are identical, so the model of the hardware
is the same. The word "conflict" isn't. 32 lanes × 16 bytes need at least 4 passes over 32 banks.
GPGPU-Sim counts every pass after the first as a conflict cycle. Warp Lens only counts passes beyond
the minimum, because those are the ones a better layout could remove.

**Requests that reach the L2.** Warp Lens stops at the edge of the warp and has no cache. Where data is
reused through the L1, it overstates what travels further, by 34× for naive SGEMM. Where the L1 can't
help (reductions, the tiled transposes, histograms) the two match. This is Warp Lens's biggest
limitation: it ranks access patterns, but it can't say how much an L1 would hide.

**SIMD efficiency.** Both measure active lanes per issued warp, but over different things: source lines
in one, PTX instructions in the other. The lines that run with few lanes sit under an `if` and compile
to several instructions, so Warp Lens is always the more optimistic of the two.

**Occupancy.** Warp Lens assumes that every slot that can be filled is filled. In GPGPU-Sim a new block
only starts once a whole block has finished (`register_cta_thread_exit` in `shader.cc`), so a warp that
finishes early leaves its slot empty until the other seven are done. That's why naive reduction sits at
83% even though it runs for a million cycles. The end of a run adds to the gap, when the last blocks
drain and SMs are partly empty.

## A correction made along the way

The first version of Warp Lens rounded the number of blocks per SM *up* when the grid was too small to
fill the GPU. For SGEMM v4 (64 blocks, 30 SMs) that predicted 75% occupancy against a simulated 53%.
The average busy SM holds 64 ÷ 30 = 2.13 blocks, which gives 53%. Warp Lens now uses the average. The
change came from this comparison, so occupancy on small grids isn't an independent prediction. The
other quantities weren't tuned.

## What this doesn't show

Agreement between a model and a simulator is not agreement with hardware. Both encode the same
published rules: 32-byte sectors, 32 banks of 4-byte words. If NVIDIA's hardware departs from those
rules, both would be wrong together. Only the T4 run can test that.
