import math

import numpy as np
from numba import cuda

COLS = 512
BLOCK = 256
WARP = 32
ROWS_PER_BLOCK = BLOCK // WARP


@cuda.jit(device=True)
def expf(v):
    return np.float32(math.exp(v))


@cuda.jit
def row_max(x, maxes):
    s = cuda.shared.array(BLOCK, np.float32)
    t = cuda.threadIdx.x
    row = cuda.blockIdx.x * COLS
    m = x[row + t]
    for c in range(t + BLOCK, COLS, BLOCK):
        m = max(m, x[row + c])
    s[t] = m
    half = BLOCK // 2
    while half > 0:
        cuda.syncthreads()
        if t < half:
            s[t] = max(s[t], s[t + half])
        half //= 2
    if t == 0:
        maxes[cuda.blockIdx.x] = s[0]


@cuda.jit
def row_sum(x, maxes, sums):
    s = cuda.shared.array(BLOCK, np.float32)
    t = cuda.threadIdx.x
    row = cuda.blockIdx.x * COLS
    m = maxes[cuda.blockIdx.x]
    acc = np.float32(0)
    for c in range(t, COLS, BLOCK):
        acc += expf(x[row + c] - m)
    s[t] = acc
    half = BLOCK // 2
    while half > 0:
        cuda.syncthreads()
        if t < half:
            s[t] += s[t + half]
        half //= 2
    if t == 0:
        sums[cuda.blockIdx.x] = s[0]


@cuda.jit
def row_scale(x, maxes, sums, y):
    t = cuda.threadIdx.x
    row = cuda.blockIdx.x * COLS
    m = maxes[cuda.blockIdx.x]
    inv = np.float32(1) / sums[cuda.blockIdx.x]
    for c in range(t, COLS, BLOCK):
        y[row + c] = expf(x[row + c] - m) * inv


@cuda.jit(device=True)
def merge(m, s, m2, s2):
    top = max(m, m2)
    return top, s * expf(m - top) + s2 * expf(m2 - top)


@cuda.jit
def softmax_v2(x, y):
    ms = cuda.shared.array(BLOCK, np.float32)
    ss = cuda.shared.array(BLOCK, np.float32)
    t = cuda.threadIdx.x
    row = cuda.blockIdx.x * COLS
    m, s = x[row + t], np.float32(1)
    for c in range(t + BLOCK, COLS, BLOCK):
        m, s = merge(m, s, x[row + c], np.float32(1))
    ms[t] = m
    ss[t] = s
    half = BLOCK // 2
    while half > 0:
        cuda.syncthreads()
        if t < half:
            m, s = merge(ms[t], ss[t], ms[t + half], ss[t + half])
            ms[t] = m
            ss[t] = s
        half //= 2
    cuda.syncthreads()
    m = ms[0]
    inv = np.float32(1) / ss[0]
    for c in range(t, COLS, BLOCK):
        y[row + c] = expf(x[row + c] - m) * inv


@cuda.jit
def softmax_v3(x, y):
    lane = cuda.threadIdx.x % WARP
    row = (cuda.blockIdx.x * ROWS_PER_BLOCK + cuda.threadIdx.x // WARP) * COLS
    m, s = x[row + lane], np.float32(1)
    for c in range(lane + WARP, COLS, WARP):
        m, s = merge(m, s, x[row + c], np.float32(1))
    d = 1
    while d < WARP:
        m2 = cuda.shfl_xor_sync(0xFFFFFFFF, m, d)
        s2 = cuda.shfl_xor_sync(0xFFFFFFFF, s, d)
        m, s = merge(m, s, m2, s2)
        d *= 2
    inv = np.float32(1) / s
    for c in range(lane, COLS, WARP):
        y[row + c] = expf(x[row + c] - m) * inv


def launch_v1(p, wrap):
    x, y = wrap("x", p.inputs["x"]), wrap("y", p.outputs["y"])
    maxes, sums = wrap("max", p.scratch["max"]), wrap("sum", p.scratch["sum"])
    row_max[p.size, BLOCK](x, maxes)
    row_sum[p.size, BLOCK](x, maxes, sums)
    row_scale[p.size, BLOCK](x, maxes, sums, y)


def launch_v2(p, wrap):
    softmax_v2[p.size, BLOCK](wrap("x", p.inputs["x"]), wrap("y", p.outputs["y"]))


def launch_v3(p, wrap):
    softmax_v3[p.size // ROWS_PER_BLOCK, BLOCK](wrap("x", p.inputs["x"]), wrap("y", p.outputs["y"]))


launch_v1.functions = (row_max, row_sum, row_scale)
launch_v2.functions = (softmax_v2, merge)
launch_v3.functions = (softmax_v3, merge)

VERSIONS = {
    "v1_three_pass": launch_v1,
    "v2_online_fused": launch_v2,
    "v3_warp_per_row": launch_v3,
}
