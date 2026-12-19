# 25 interview questions about this repo

Answers quote this repo's own results. Tags: SIMULATED is GPGPU-Sim with `SM75_RTX2060`, MODELED is
Warp Lens, MEASURED is the Apple GPU (M4, 10-core GPU). Nothing here was measured on an NVIDIA GPU
unless `results/t4.json` exists.

## Memory

**1. What is coalescing, and where does it matter most here?**
A warp's 32 addresses are merged into requests for 32-byte sectors. Neighbouring floats need 4 requests;
scattered ones need up to 32. Naive transpose writes down a column and needs 32 requests per store.
Staging a tile cuts that to 4, and cycles drop from 215,874 to 87,353 (SIMULATED).

**2. Naive SGEMM has a 97% L1 hit rate. Why is it slow?**
Each load of A asks for 16 sectors, 8.5 per load on average over A and B. They nearly all hit, but the L1
has to serve every one, and the load/store unit stalls 7.9 million times waiting (SIMULATED). A hit rate
says nothing about how many requests there were.

**3. You swapped two indices in SGEMM and it got 1.9× faster. What changed?**
Only which thread computes which element. Requests per load went from 8.5 to 2 (both tools agree), and
cycles from 390,794 to 207,788 (SIMULATED). Traffic past the L1 fell just 10%, so the gain was L1
throughput, not memory bandwidth.

**4. Explain the 32×32 transpose bank conflict.**
Shared memory has 32 banks, and a word's bank is its index mod 32. Walking down column w reads words
32k + w, all in bank w, so a one-pass access takes 32. With 33-word rows the bank is (k + w) mod 32,
different for every lane. Conflict passes go from 1,015,808 to 0 and cycles fall 31% (SIMULATED).

**5. Would padding to 34 words work?**
Only halfway. Banks become 2k + w mod 32, which takes 16 values, so it's still a 2-way conflict. The row
length has to be odd, so that it shares no factor with 32.

**6. Did you find a conflict you hadn't designed in?**
Yes, in SGEMM v5. The B tile has 64-word rows, so the two rows one warp writes land on the same banks,
and the store takes 2 passes. Warp Lens and GPGPU-Sim both report 8,192 extra passes.

**7. How do shared loads and shared atomics differ in bank cost?**
Lanes loading the same word can share one read. Lanes incrementing the same word can't, because each needs
the previous result. Warp Lens models that. GPGPU-Sim treats both like loads, so on the histogram they
disagree: 3.53 passes per atomic (MODELED) against 3.04 (SIMULATED).

## Warps and scheduling

**8. What did replacing the shared-memory tree with shuffles buy?**
In the reduction, shared accesses fell from 184,320 to 36,864 warp instructions and barriers from 8 to 1.
Cycles only fell 5% (SIMULATED). With one element per thread, the loads and launch overhead dominate.

**9. Reduction v5 has a quarter of v4's IPC. Is that a regression?**
No. It issues 7× fewer instructions and finishes 1.65× sooner (SIMULATED). IPC measures how busy the
pipeline is, not progress.

**10. How does a SIMT core handle an `if`?**
It runs each side with a mask of active lanes, and rejoins them at the branch's immediate post-dominator.
Warp Lens rebuilds that: it recovers the control-flow graph from executed lines, computes
post-dominators, and replays each warp through a stack.

**11. Where is divergence visible in your results?**
In reduction v4, `if (lane == 0)` guards eight PTX instructions that run with one lane. SIMD efficiency is
86% (SIMULATED). Softmax v3 has no such branch and reaches 100%.

**12. What limits occupancy on Turing, and which kernel is closest to the edge?**
Warp slots (32 per SM), block slots (16), registers (65,536) and shared memory (64 KB). SGEMM v4 to v6
use 64 registers per thread, and 64 × 1,024 threads is exactly the whole register file. One more register
would cut occupancy to 75%.

**13. Is higher occupancy always better?**
No. SGEMM v3 runs at 98% and v6 at 25%, and v6 takes about half the cycles (SIMULATED). Occupancy helps
hide latency. v6 has less latency to hide, because it issues 4× fewer shared loads than v5.

## Algorithms

**14. Why does register blocking help SGEMM?**
A loaded value gets used several times before it's dropped. Shared loads per multiply-add go from 2 (v3)
to 1.25 (4×1) to 0.5 (4×4). With float4 the same data takes a quarter of the load instructions.

**15. Your SGEMM v5 takes more cycles than v4. Why keep it?**
At n = 256 its 64×64 blocks number only 16, for 30 SMs. Nearly half the GPU is idle. Cycles × busy SMs
falls 17%, so each busy SM does more per cycle, and v6 builds on it. It's a reminder to check how much of
the machine is working before comparing cycles.

**16. Explain online softmax.**
Keep a running max m and s = Σ exp(x − m). When the max grows, rescale s by exp(m_old − m_new). Partial
pairs merge the same way, so it works in a tree. It turns three passes into one kernel: traffic past the
L1 halves and cycles fall 25% (SIMULATED).

**17. Softmax v3 runs 39% fewer instructions than v2 but is only 10% faster. Why?**
An SM now works on 32 rows at once instead of 4. At 2 KB each they fill the 64 KB L1, so the second read
of a row usually misses. The hit rate falls from 33% to 4%, and traffic past the L1 rises 45% (SIMULATED).

**18. Per-warp histograms came out slower. Is the idea wrong?**
The simulator can't say. It shows 9% more cycles from clearing and summing 8 copies, but has no cost for
two warps contending for one shared word, which is what the copies avoid. The T4 run would answer it.

## Correctness

**19. How do you test floating-point sums without exact equality?**
The reference is double precision. The tolerance is 4·√n·u·Σ|x|, where u = 2⁻²⁴. The worst-case bound
grows with n and would hide bugs; rounding errors behave like a random walk, which gives √n. Transpose
and histogram must match exactly.

**20. You have no NVIDIA GPU. How do you know the `.cu` files are right?**
Three ways. nvcc compiles them for sm_75. A C++ shim runs the same source on the CPU, with every thread
as a fiber. GPGPU-Sim executes the compiled PTX and checks the answer. None of that is a hardware run,
and the README says so.

**21. Can your tests catch a missing barrier?**
Yes. The shim runs lanes in ascending and then descending order, and a mutation test deletes every
`__syncthreads()` in turn and expects a failure. The first run found a hole: a broken max in softmax v1
cancelled out of the final answer. The check now compares the max as well.

## Tools and honesty

**22. How did you validate Warp Lens, and how independent is the check?**
Against GPGPU-Sim on all 20 versions. Warp Lens traces Python ports, GPGPU-Sim runs nvcc's PTX, and they
share no code. Access counts and requests per access match exactly, except for shared atomics. They do
share assumptions, such as 32-byte sectors and 32 banks, so only hardware can test those.

**23. Where is Warp Lens wrong?**
It has no cache, so it overstates traffic where the L1 helps, by 34× for naive SGEMM. It weighs source
lines equally, so it's optimistic about SIMD efficiency. And it doesn't predict time at all.

**24. Why not quote the simulated cycles as T4 performance?**
The config is an RTX 2060: 30 SMs instead of 40, with different clocks and memory. The problems are
small, and each launch includes a fixed 5,000 cycles. The cycles are good for comparing versions with
each other.

**25. Which CUDA lessons didn't carry over to the Apple GPU?**
Two of them, on an M4 (MEASURED). Tiling the transpose gained nothing (1.459 ms naive, 1.482 ms tiled),
so uncoalesced writes aren't the problem there that they are on NVIDIA hardware. And naive atomics on one
address were only 1.3× slower than the best reduction, which suggests that they get combined before they
reach memory. Register blocking did carry over: SGEMM got 5.9× faster.
