import numpy as np
from numba import cuda

from . import Launch

BINS = 256
BLOCK = 256
WARP = 32
WARPS_PER_BLOCK = BLOCK // WARP
PER_THREAD = 16


@cuda.jit
def histogram_v1(x, hist, n):
    first = cuda.blockIdx.x * BLOCK * PER_THREAD + cuda.threadIdx.x
    for k in range(PER_THREAD):
        i = first + k * BLOCK
        if i < n:
            cuda.atomic.add(hist, x[i], np.uint32(1))


@cuda.jit
def histogram_v2(x, hist, n):
    local = cuda.shared.array(BINS, np.uint32)
    t = cuda.threadIdx.x
    local[t] = 0
    cuda.syncthreads()
    first = cuda.blockIdx.x * BLOCK * PER_THREAD + t
    for k in range(PER_THREAD):
        i = first + k * BLOCK
        if i < n:
            cuda.atomic.add(local, x[i], np.uint32(1))
    cuda.syncthreads()
    cuda.atomic.add(hist, t, local[t])


@cuda.jit
def histogram_v3(x, hist, n):
    sub = cuda.shared.array((WARPS_PER_BLOCK, BINS), np.uint32)
    t = cuda.threadIdx.x
    w = t // WARP
    for b in range(t % WARP, BINS, WARP):
        sub[w, b] = 0
    cuda.syncthreads()
    first = cuda.blockIdx.x * BLOCK * PER_THREAD + t
    for k in range(PER_THREAD):
        i = first + k * BLOCK
        if i < n:
            cuda.atomic.add(sub, (w, x[i]), np.uint32(1))
    cuda.syncthreads()
    total = np.uint32(0)
    for v in range(WARPS_PER_BLOCK):
        total += sub[v, t]
    cuda.atomic.add(hist, t, total)


def _launcher(kernel):
    def launch(p, wrap):
        blocks = -(-p.size // (BLOCK * PER_THREAD))
        kernel[blocks, BLOCK](wrap("x", p.inputs["x"]), wrap("hist", p.outputs["hist"]), p.size)

    return Launch(launch, (kernel,))


VERSIONS = {
    "v1_global_atomics": _launcher(histogram_v1),
    "v2_shared_private": _launcher(histogram_v2),
    "v3_per_warp": _launcher(histogram_v3),
}
