# Kernel results

Warp Lens **models** requests and shared-memory passes using the Python ports. GPGPU-Sim **simulates** the compiled PTX using the SM75 RTX 2060 configuration. It has 30 streaming multiprocessors. The Mac figures are **measured** median times for the first and last Metal ports. Hardware and simulation use different problem sizes.

## Evidence by version

<!-- tables:begin -->
### Reduction

Warp Lens and GPGPU-Sim used 1,048,576 floats. The Mac used 16,777,216 floats.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Mac | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_naive_atomic` | 1,179,648 | 0 | 1,066,299 | 83.4% | 0.843 ms | not run |
| `v2_shared_tree` | 135,168 | 430,080 | 54,945 | 80.6% | not ported | not run |
| `v3_sequential_addressing` | 135,168 | 0 | 48,167 | 78.9% | not ported | not run |
| `v4_warp_shuffle` | 135,168 | 0 | 45,560 | 67.4% | not ported | not run |
| `v5_multi_element` | 131,328 | 0 | 27,564 | 83.5% | 0.636 ms | not run |

### Matrix transpose

Warp Lens and GPGPU-Sim used 1024 × 1024 floats. The Mac used 4096 × 4096 floats.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Mac | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_naive` | 1,179,648 | 0 | 215,874 | 64.6% | 1.459 ms | not run |
| `v2_shared_tile` | 262,144 | 1,015,808 | 87,353 | 95.0% | not ported | not run |
| `v3_padded_tile` | 262,144 | 0 | 60,358 | 92.3% | 1.482 ms | not run |

### SGEMM

Warp Lens and GPGPU-Sim used 256 × 256 matrices. The Mac used 1024 × 1024 matrices.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Mac | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_naive` | 8,945,664 | 0 | 390,794 | 96.3% | 11.213 ms | not run |
| `v2_coalesced` | 2,105,344 | 0 | 207,788 | 95.5% | not ported | not run |
| `v3_shared_tiling` | 270,336 | 0 | 88,774 | 97.9% | not ported | not run |
| `v4_register_1d` | 172,032 | 0 | 75,100 | 53.4% | not ported | not run |
| `v5_register_2d` | 73,728 | 8,192 | 116,205 | 25.0% | not ported | not run |
| `v6_float4` | 73,728 | 0 | 46,442 | 25.0% | 1.916 ms | not run |

### Softmax

Warp Lens and GPGPU-Sim used 1024 rows × 512. The Mac used 16384 rows × 512.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Mac | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_three_pass` | 288,768 | 0 | 64,016 | 85.6% | 1.335 ms | not run |
| `v2_online_fused` | 196,608 | 0 | 47,782 | 94.6% | not ported | not run |
| `v3_warp_per_row` | 196,608 | 0 | 42,956 | 92.1% | 0.734 ms | not run |

### Histogram

Warp Lens and GPGPU-Sim used 1,048,576 bytes, 256 bins. The Mac used 16,777,216 bytes, 256 bins.

| Version | MODELED requests | MODELED conflict passes | SIMULATED cycles | SIMULATED occupancy | MEASURED Mac | MEASURED T4 |
|---|---|---|---|---|---|---|
| `v1_global_atomics` | 709,296 | 0 | 154,217 | 97.0% | 2.893 ms | not run |
| `v2_shared_private` | 40,960 | 82,804 | 21,276 | 85.6% | not ported | not run |
| `v3_per_warp` | 40,960 | 82,804 | 23,123 | 85.2% | 0.217 ms | not run |
<!-- tables:end -->

## Reading the original run

The observations below describe the [original evidence](https://github.com/Deftsalt-debug/kernel-coach/tree/4eabd8afe9bae3a80c71a4b8cabfe2267bfc85dc/results). Only the tables regenerate. Two versions spent more cycles in the simulator than their predecessors.

- **SGEMM v5** has just 16 blocks for 30 SMs at n = 256. Compare the busy-SM counts when interpreting v4 through v6.
- **Histogram v3** took 9% more cycles than v2. The simulator charges for the extra work, but omits contention between warps that the new design tries to avoid.

On the Mac, the median for transpose rose from 1.459 to 1.482 ms. The [Metal guide](METAL.md) discusses the small change. Medians alone cannot establish a significant difference.

## Where Warp Lens and GPGPU-Sim disagree

They match exactly on how many memory accesses each version issues (70 of 70 comparisons), and on requests
per access except for shared atomics (68 of 70). [the validation table](VALIDATION.md) lists every
difference.

| Disagreement | Why |
|---|---|
| Shared atomics: 3.53 passes (MODELED) against 3.04 (SIMULATED) | Warp Lens makes lanes that hit the same bin take turns. GPGPU-Sim treats atomics like loads, where a word can be shared |
| SGEMM v6 conflicts: 0 (MODELED) against 45,056 (SIMULATED) | Same passes, different definition. GPGPU-Sim counts each extra pass. float4 needs several even in a perfect layout |
| Requests reaching the L2: up to 34× too high in Warp Lens | Warp Lens has no cache model |
| SIMD efficiency: Warp Lens up to 10 points higher | It weighs source lines, and the lines under an `if` compile to several instructions |
| Occupancy: Warp Lens up to 35 points higher | It assumes full slots. In GPGPU-Sim, a finished warp's slot stays empty until its block completes |

Agreement between the two isn't proof about hardware, because both assume the same published rules.

## Limits of the roofline

Arithmetic intensity uses compulsory transfers. Each input is read once and each output is written once. Only reduction, SGEMM and softmax have floating-point work in this chart. The Mac ceilings are measured. The optional T4 line uses measured ceilings only if a complete hardware run is available.

The dashed T4 estimate assumes 40 SMs × 64 FP32 lanes × 2 operations per fused multiply-add × 1.59 GHz, or 8,140.8 GFLOP/s. It uses the 320 GB/s bandwidth in [NVIDIA’s comparison](https://developer.nvidia.com/blog/accelerating-ai-inference-workloads-with-nvidia-a30-gpu/). An [earlier data sheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf#page=1) lists 300 GB/s. Changing the assumption moves the bandwidth slope.

The original SGEMM simulation used n = 256 only. A [T4 hardware run](T4.md) and successful Nsight Compute collection are still unverified. Rehearsals check the simulator path and profiling fallback. Counter parsing uses test CSV data.
