# Final report

## What was built

- **20 CUDA versions** of five kernels, one optimisation per file, with a shared harness that checks every
  result against a double-precision reference.
- **A simulated NVIDIA GPU.** GPGPU-Sim runs in Docker on this Mac with its Turing config, `SM75_RTX2060`.
  All 20 versions run and give correct answers.
- **Warp Lens**, which predicts coalescing, bank conflicts, divergence and occupancy from memory traces.
- **Metal ports** of the naive and best version of each kernel, timed with GPU timestamps on an Apple M4.
- **A Kaggle notebook** for the T4, a CLI, a static dashboard, 20 write-ups and 25 interview questions.
- **Tests**: 98 in pytest, plus a C++ runner that executes the real `.cu` files on the CPU. 22 of the
  pytest cases check that deleting a barrier is caught.

## Results

<!-- tables:begin -->
### Reduction

MODELED and SIMULATED at 1,048,576 floats; MEASURED at 16,777,216 floats.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Apple M4 | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_naive_atomic` | 1,179,648 | 0 | 1,066,299 | 83.4% | 0.843 ms | not run |
| `v2_shared_tree` | 135,168 | 430,080 | 54,945 | 80.6% | not ported | not run |
| `v3_sequential_addressing` | 135,168 | 0 | 48,167 | 78.9% | not ported | not run |
| `v4_warp_shuffle` | 135,168 | 0 | 45,560 | 67.4% | not ported | not run |
| `v5_multi_element` | 131,328 | 0 | 27,564 | 83.5% | 0.636 ms | not run |

### Matrix transpose

MODELED and SIMULATED at 1024 × 1024 floats; MEASURED at 4096 × 4096 floats.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Apple M4 | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_naive` | 1,179,648 | 0 | 215,874 | 64.6% | 1.459 ms | not run |
| `v2_shared_tile` | 262,144 | 1,015,808 | 87,353 | 95.0% | not ported | not run |
| `v3_padded_tile` | 262,144 | 0 | 60,358 | 92.3% | 1.482 ms | not run |

### SGEMM

MODELED and SIMULATED at 256 × 256 matrices; MEASURED at 1024 × 1024 matrices.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Apple M4 | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_naive` | 8,945,664 | 0 | 390,794 | 96.3% | 11.213 ms | not run |
| `v2_coalesced` | 2,105,344 | 0 | 207,788 | 95.5% | not ported | not run |
| `v3_shared_tiling` | 270,336 | 0 | 88,774 | 97.9% | not ported | not run |
| `v4_register_1d` | 172,032 | 0 | 75,100 | 53.4% | not ported | not run |
| `v5_register_2d` | 73,728 | 8,192 | 116,205 | 25.0% | not ported | not run |
| `v6_float4` | 73,728 | 0 | 46,442 | 25.0% | 1.916 ms | not run |

### Softmax

MODELED and SIMULATED at 1024 rows × 512; MEASURED at 16384 rows × 512.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Apple M4 | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_three_pass` | 288,768 | 0 | 64,016 | 85.6% | 1.335 ms | not run |
| `v2_online_fused` | 196,608 | 0 | 47,782 | 94.6% | not ported | not run |
| `v3_warp_per_row` | 196,608 | 0 | 42,956 | 92.1% | 0.734 ms | not run |

### Histogram

MODELED and SIMULATED at 1,048,576 bytes, 256 bins; MEASURED at 16,777,216 bytes, 256 bins.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Apple M4 | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_global_atomics` | 709,296 | 0 | 154,217 | 97.0% | 2.893 ms | not run |
| `v2_shared_private` | 40,960 | 82,804 | 21,276 | 85.6% | not ported | not run |
| `v3_per_warp` | 40,960 | 82,804 | 23,123 | 85.2% | 0.217 ms | not run |
<!-- tables:end -->

Two results go against the ladder, and both are reported as they came out:

- **SGEMM v5 takes more simulated cycles than v4.** At n = 256 it has only 16 blocks for 30 SMs. Per busy
  SM it does more work, and v6 builds on it.
- **Histogram v3 is 9% slower than v2 in simulation.** GPGPU-Sim doesn't model the contention between
  warps that v3 avoids, so it can only show the extra work.

On the Mac, tiling the transpose gained nothing. [docs/METAL.md](docs/METAL.md) covers that.

## Where Warp Lens and GPGPU-Sim disagree

They match exactly on how many memory accesses each version issues (70 of 70 comparisons), and on requests
per access except for shared atomics (68 of 70). [docs/VALIDATION.md](docs/VALIDATION.md) lists every
difference.

| Disagreement | Why |
|---|---|
| Shared atomics: 3.53 passes (MODELED) against 3.04 (SIMULATED) | Warp Lens makes lanes that hit the same bin take turns. GPGPU-Sim treats atomics like loads, where a word can be shared |
| SGEMM v6 conflicts: 0 (MODELED) against 45,056 (SIMULATED) | Same passes, different definition. GPGPU-Sim counts every pass after the first; float4 needs several even in a perfect layout |
| Requests reaching the L2: up to 34× too high in Warp Lens | Warp Lens has no cache model |
| SIMD efficiency: Warp Lens up to 10 points higher | It weighs source lines, and the lines under an `if` compile to several instructions |
| Occupancy: Warp Lens up to 35 points higher | It assumes full slots. In GPGPU-Sim, a finished warp's slot stays empty until its block completes |

Agreement between the two isn't proof about hardware, because both assume the same published rules.

## Not done, or not verified

- **No NVIDIA hardware has run this code.** The notebook was rehearsed against GPGPU-Sim, including the
  fallback when profiling is denied. The path where Nsight Compute succeeds was only tested on made-up
  output in its CSV format.
- **CI has not run on GitHub**, because the repo hasn't been pushed. The same commands pass locally: the
  nvcc job in the same CUDA image, the others in a clean Linux container.
- **GPGPU-Sim's config is an RTX 2060**, not a T4. They share an architecture, but the T4 has 40 SMs to
  its 30, and different clocks and memory.
- **SGEMM was simulated at n = 256 only.** Larger sizes take too long.
- The middle versions of each ladder aren't ported to Metal. The brief asked for naive and best.

## Running the notebook on a T4

1. Push this repo to `github.com/Deftsalt-debug/kernel-coach` as a public repo. The notebook clones that
   address; for another one, change `REPO` in `cloud/make_notebook.py` and run
   `python3 cloud/make_notebook.py`.
2. On kaggle.com: **Create → New Notebook**, then **File → Import Notebook**, and upload
   `cloud/kaggle_t4.ipynb`.
3. In the right-hand panel, set **Accelerator** to **GPU T4 x2** and **Internet** to **On**.
4. Choose **Run All**.
5. Download `t4.json` from the **Output** panel and put it in `results/`.
6. Rebuild the dashboard and all tables, then commit:

```bash
make report
```

The README's headline, the dashboard and every write-up pick up the T4 numbers by themselves. The text in
the write-ups won't change, so it's worth checking it against the new numbers.
