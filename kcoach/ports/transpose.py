import numpy as np
from numba import cuda

TILE = 32


@cuda.jit
def transpose_v1(src, dst, n):
    x = cuda.blockIdx.x * TILE + cuda.threadIdx.x
    y = cuda.blockIdx.y * TILE + cuda.threadIdx.y
    dst[x * n + y] = src[y * n + x]


@cuda.jit
def transpose_v2(src, dst, n):
    tile = cuda.shared.array((TILE, TILE), np.float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    tile[ty, tx] = src[(cuda.blockIdx.y * TILE + ty) * n + cuda.blockIdx.x * TILE + tx]
    cuda.syncthreads()
    dst[(cuda.blockIdx.x * TILE + ty) * n + cuda.blockIdx.y * TILE + tx] = tile[tx, ty]


@cuda.jit
def transpose_v3(src, dst, n):
    tile = cuda.shared.array((TILE, TILE + 1), np.float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    tile[ty, tx] = src[(cuda.blockIdx.y * TILE + ty) * n + cuda.blockIdx.x * TILE + tx]
    cuda.syncthreads()
    dst[(cuda.blockIdx.x * TILE + ty) * n + cuda.blockIdx.y * TILE + tx] = tile[tx, ty]


def _launcher(kernel):
    def launch(p, wrap):
        tiles = p.size // TILE
        kernel[(tiles, tiles), (TILE, TILE)](
            wrap("in", p.inputs["in"]), wrap("out", p.outputs["out"]), p.size
        )

    launch.functions = (kernel,)
    return launch


VERSIONS = {
    "v1_naive": _launcher(transpose_v1),
    "v2_shared_tile": _launcher(transpose_v2),
    "v3_padded_tile": _launcher(transpose_v3),
}
