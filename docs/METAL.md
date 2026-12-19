# CUDA to Metal

The Metal ports in [`metal/shaders/`](../metal/shaders) cover the naive and the best version of each
kernel. They run the same ideas on hardware that is at hand. The CUDA files remain the source of truth.

## Mapping

| CUDA | Metal | Notes |
|---|---|---|
| Thread block | Threadgroup | `dispatchThreadgroups(_:threadsPerThreadgroup:)` takes the same two sizes |
| Warp (32 lanes) | SIMD-group | 32 lanes on this GPU. Metal doesn't promise that, so the host checks `threadExecutionWidth` and stops if it differs |
| `threadIdx`, `blockIdx` | `[[thread_position_in_threadgroup]]`, `[[threadgroup_position_in_grid]]` | Kernel arguments instead of built-in variables |
| `threadIdx.x % 32`, `threadIdx.x / 32` | `[[thread_index_in_simdgroup]]`, `[[simdgroup_index_in_threadgroup]]` | Metal provides them directly. The ports use them instead of doing the arithmetic |
| `__shared__` array | `threadgroup` memory | The host sets its size with `setThreadgroupMemoryLength` |
| `__syncthreads()` | `threadgroup_barrier(mem_flags::mem_threadgroup)` | Metal makes you say which memory the barrier orders |
| `__shfl_down_sync(mask, v, d)` | `simd_shuffle_down(v, d)` | No mask. Out-of-range lanes are undefined in Metal; CUDA gives them their own value back |
| `__shfl_xor_sync(mask, v, d)` | `simd_shuffle(v, lane ^ d)` | Metal has no XOR shuffle, so the port computes the lane |
| `atomicAdd(float*)` | `atomic_fetch_add_explicit(atomic_float*)` | Needs `atomic_float`, and always an explicit memory order |
| `atomicAdd` on shared memory | `threadgroup atomic_uint` | The memory itself has to be declared atomic, so clearing it is an atomic store too |
| `float4` | `float4` | Built in, with arithmetic operators |
| CUDA events | `MTLCommandBuffer.gpuStartTime`, `gpuEndTime` | Both are GPU clocks |
| `cudaMalloc`, `cudaMemcpy` | `makeBuffer(options: .storageModeShared)` | CPU and GPU share memory, so nothing is copied |

## Why Swift and not MLX

`mx.fast.metal_kernel` would have been shorter, but MLX doesn't expose GPU timestamps. Timing from the
CPU would have included its scheduler. The Swift host reads the GPU's own start and end times.

## How the timings are taken

Each version gets 5 warm-up runs, then 30 timed runs; the result is the median. Outputs are cleared
before every run, outside the timed region. Every result is checked against a double-precision
reference, and a wrong answer stops the program. Nothing else should be running: `make all` runs the
timings after the simulations, not alongside them.

## Where Apple's GPU behaves differently

All times are MEASURED on an Apple M4 (10-core GPU, macOS 27.3).

| Kernel | Naive | Best | Speed-up |
|---|---|---|---|
| Reduction, 16,777,216 floats | 0.843 ms | 0.636 ms | 1.3× |
| Transpose, 4096 × 4096 | 1.459 ms | 1.482 ms | none |
| SGEMM, 1024 × 1024 | 11.213 ms | 1.916 ms | 5.9× |
| Softmax, 16,384 rows × 512 | 1.335 ms | 0.734 ms | 1.8× |
| Histogram, 16,777,216 bytes | 2.893 ms | 0.217 ms | 13.3× |

**Atomics on one address are far cheaper than expected.** Naive reduction does 16.8 million atomic adds
to a single float in 0.843 ms, or about 20 per nanosecond. A single memory location can't be updated that
often one add at a time, so something must be combining them first, perhaps within each SIMD-group.
Apple doesn't document it, and these timings can't show whether the compiler or the hardware does it. In
GPGPU-Sim the same kernel manages about one atomic per cycle.

**Reduction is already limited by memory.** The best version reads 64 MiB at 105.6 GB/s. The read
benchmark peaks at 103.9 GB/s, so within the spread of the timings there's nothing left to gain.

**Tiling doesn't help the transpose.** The naive version writes down columns, which costs 8× the
requests on an NVIDIA GPU. Here it's as fast as the tiled one; the 2% between them is about the spread of
repeated runs. The likely reasons are a different cache line and write path, but Apple publishes neither,
so this is an observation, not an explanation.

**Global atomics spread over many bins are expensive.** The histogram shows the opposite of the
reduction: with 256 targets, private copies are 13× faster. Whatever combines the reduction's atomics
doesn't rescue this pattern.

**Bank conflicts can't be checked.** Apple doesn't document how threadgroup memory is banked. The
transpose port keeps its padding column so that it matches the CUDA file, but nothing here shows that it
matters.

**CPU work slows the GPU down.** They share memory bandwidth. While a macOS malware scan was running,
memory-bound kernels varied by up to 10% and SGEMM by 0.3%. `kcoach` therefore waits until no process is
using more than half a core, and records what it saw. With a quiet machine, two repeats stayed within
2.0% of the stored medians.
