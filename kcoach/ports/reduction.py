import numpy as np
from numba import cuda

from . import Launch

BLOCK = 256
WARP = 32
WARPS_PER_BLOCK = BLOCK // WARP
PER_THREAD = 16


@cuda.jit
def reduce_v1(x, out, n):
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    if i < n:
        cuda.atomic.add(out, 0, x[i])


@cuda.jit
def reduce_v2(x, out, n):
    s = cuda.shared.array(BLOCK, np.float32)
    t = cuda.threadIdx.x
    i = cuda.blockIdx.x * BLOCK + t
    s[t] = x[i] if i < n else np.float32(0)
    stride = 1
    while stride < BLOCK:
        cuda.syncthreads()
        left = t * 2 * stride
        if left < BLOCK:
            s[left] += s[left + stride]
        stride *= 2
    if t == 0:
        cuda.atomic.add(out, 0, s[0])


@cuda.jit
def reduce_v3(x, out, n):
    s = cuda.shared.array(BLOCK, np.float32)
    t = cuda.threadIdx.x
    i = cuda.blockIdx.x * BLOCK + t
    s[t] = x[i] if i < n else np.float32(0)
    half = BLOCK // 2
    while half > 0:
        cuda.syncthreads()
        if t < half:
            s[t] += s[t + half]
        half //= 2
    if t == 0:
        cuda.atomic.add(out, 0, s[0])


@cuda.jit(device=True)
def warp_sum(v):
    d = WARP // 2
    while d > 0:
        v += cuda.shfl_down_sync(0xFFFFFFFF, v, d)
        d //= 2
    return v


@cuda.jit
def reduce_v4(x, out, n):
    s = cuda.shared.array(WARPS_PER_BLOCK, np.float32)
    t = cuda.threadIdx.x
    lane = t % WARP
    i = cuda.blockIdx.x * BLOCK + t
    warp_total = warp_sum(x[i] if i < n else np.float32(0))
    if lane == 0:
        s[t // WARP] = warp_total
    cuda.syncthreads()
    if t < WARP:
        total = warp_sum(s[t] if t < WARPS_PER_BLOCK else np.float32(0))
        if t == 0:
            cuda.atomic.add(out, 0, total)


@cuda.jit
def reduce_v5(x, out, n):
    s = cuda.shared.array(WARPS_PER_BLOCK, np.float32)
    t = cuda.threadIdx.x
    lane = t % WARP
    first = cuda.blockIdx.x * BLOCK * PER_THREAD
    acc = np.float32(0)
    for k in range(PER_THREAD):
        i = first + k * BLOCK + t
        if i < n:
            acc += x[i]
    warp_total = warp_sum(acc)
    if lane == 0:
        s[t // WARP] = warp_total
    cuda.syncthreads()
    if t < WARP:
        total = warp_sum(s[t] if t < WARPS_PER_BLOCK else np.float32(0))
        if t == 0:
            cuda.atomic.add(out, 0, total)


def _launcher(kernel, per_block):
    def launch(p, wrap):
        blocks = -(-p.size // per_block)
        kernel[blocks, BLOCK](wrap("x", p.inputs["x"]), wrap("out", p.outputs["out"]), p.size)

    return Launch(launch, (kernel, warp_sum))


VERSIONS = {
    "v1_naive_atomic": _launcher(reduce_v1, BLOCK),
    "v2_shared_tree": _launcher(reduce_v2, BLOCK),
    "v3_sequential_addressing": _launcher(reduce_v3, BLOCK),
    "v4_warp_shuffle": _launcher(reduce_v4, BLOCK),
    "v5_multi_element": _launcher(reduce_v5, BLOCK * PER_THREAD),
}
