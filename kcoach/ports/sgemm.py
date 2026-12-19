import numpy as np
from numba import cuda

from . import Launch

T = 16
RI = 4  # rows per thread
RJ = 4  # columns per thread
Q = T // 4  # float4s per row of the A tile in v6


@cuda.jit
def sgemm_v1(A, B, C, n):
    i = cuda.blockIdx.x * T + cuda.threadIdx.x
    j = cuda.blockIdx.y * T + cuda.threadIdx.y
    c = np.float32(0)
    for k in range(n):
        c += A[i * n + k] * B[k * n + j]
    C[i * n + j] = c


@cuda.jit
def sgemm_v2(A, B, C, n):
    i = cuda.blockIdx.y * T + cuda.threadIdx.y
    j = cuda.blockIdx.x * T + cuda.threadIdx.x
    c = np.float32(0)
    for k in range(n):
        c += A[i * n + k] * B[k * n + j]
    C[i * n + j] = c


@cuda.jit
def sgemm_v3(A, B, C, n):
    As = cuda.shared.array((T, T), np.float32)
    Bs = cuda.shared.array((T, T), np.float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    i = cuda.blockIdx.y * T + ty
    j = cuda.blockIdx.x * T + tx
    c = np.float32(0)
    for k0 in range(0, n, T):
        As[ty, tx] = A[i * n + k0 + tx]
        Bs[ty, tx] = B[(k0 + ty) * n + j]
        cuda.syncthreads()
        for k in range(T):
            c += As[ty, k] * Bs[k, tx]
        cuda.syncthreads()
    C[i * n + j] = c


# The .cu versions unroll the fixed 4-iteration loops, so here they are written out or kept on one line.
@cuda.jit
def sgemm_v4(A, B, C, n):
    As = cuda.shared.array((RI * T, T), np.float32)
    Bs = cuda.shared.array((T, T), np.float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    i0 = cuda.blockIdx.y * RI * T + ty
    j = cuda.blockIdx.x * T + tx
    c0 = c1 = c2 = c3 = np.float32(0)
    for k0 in range(0, n, T):
        As[ty, tx] = A[i0 * n + k0 + tx]
        As[ty + T, tx] = A[(i0 + T) * n + k0 + tx]
        As[ty + 2 * T, tx] = A[(i0 + 2 * T) * n + k0 + tx]
        As[ty + 3 * T, tx] = A[(i0 + 3 * T) * n + k0 + tx]
        Bs[ty, tx] = B[(k0 + ty) * n + j]
        cuda.syncthreads()
        for k in range(T):
            b = Bs[k, tx]
            c0 += As[ty, k] * b
            c1 += As[ty + T, k] * b
            c2 += As[ty + 2 * T, k] * b
            c3 += As[ty + 3 * T, k] * b
        cuda.syncthreads()
    C[i0 * n + j] = c0
    C[(i0 + T) * n + j] = c1
    C[(i0 + 2 * T) * n + j] = c2
    C[(i0 + 3 * T) * n + j] = c3


@cuda.jit
def sgemm_v5(A, B, C, n):
    As = cuda.shared.array((RI * T, T), np.float32)
    Bs = cuda.shared.array((T, RJ * T), np.float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    i0 = cuda.blockIdx.y * RI * T + ty
    j0 = cuda.blockIdx.x * RJ * T + tx
    c = np.zeros((RI, RJ), np.float32)
    for k0 in range(0, n, T):
        for r in range(RI):
            As[ty + r * T, tx] = A[(i0 + r * T) * n + k0 + tx]
        for q in range(RJ):
            Bs[ty, tx + q * T] = B[(k0 + ty) * n + j0 + q * T]
        cuda.syncthreads()
        for k in range(T):
            a0, a1, a2, a3 = As[ty, k], As[ty + T, k], As[ty + 2 * T, k], As[ty + 3 * T, k]
            b0, b1, b2, b3 = Bs[k, tx], Bs[k, tx + T], Bs[k, tx + 2 * T], Bs[k, tx + 3 * T]
            b = np.array([b0, b1, b2, b3], np.float32)
            c[0] += a0 * b
            c[1] += a1 * b
            c[2] += a2 * b
            c[3] += a3 * b
        cuda.syncthreads()
    for r in range(RI):
        for q in range(RJ):
            C[(i0 + r * T) * n + j0 + q * T] = c[r, q]


# A trailing axis of length 4 stands for a float4: one access, 16 bytes.
@cuda.jit
def sgemm_v6(A, B, C, n):
    As = cuda.shared.array((RI * T, Q, 4), np.float32)
    Bs = cuda.shared.array((T, T, 4), np.float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    tid = ty * T + tx
    n4 = n // 4
    i0 = cuda.blockIdx.y * RI * T
    j4 = cuda.blockIdx.x * T + tx
    c = np.zeros((RI, 4), np.float32)
    for k0 in range(0, n, T):
        As[tid // Q, tid % Q] = A[(i0 + tid // Q) * n4 + k0 // 4 + tid % Q]
        Bs[ty, tx] = B[(k0 + ty) * n4 + j4]
        cuda.syncthreads()
        for k4 in range(Q):
            b0, b1, b2, b3 = Bs[4 * k4, tx], Bs[4 * k4 + 1, tx], Bs[4 * k4 + 2, tx], Bs[4 * k4 + 3, tx]
            for r in range(RI):
                a = As[ty + r * T, k4]
                c[r] += a[0] * b0
                c[r] += a[1] * b1
                c[r] += a[2] * b2
                c[r] += a[3] * b3
        cuda.syncthreads()
    for r in range(RI):
        C[(i0 + ty + r * T) * n4 + j4] = c[r]


def _launcher(kernel, rows, cols, vector=1):
    """One block computes a (rows x cols) patch of C."""

    def launch(p, wrap):
        shape = (-1, 4) if vector == 4 else (-1,)
        A, B, C = (
            wrap(name, array.reshape(shape), vector)
            for name, array in (("A", p.inputs["A"]), ("B", p.inputs["B"]), ("C", p.outputs["C"]))
        )
        kernel[(p.size // cols, p.size // rows), (T, T)](A, B, C, p.size)

    return Launch(launch, (kernel,))


VERSIONS = {
    "v1_naive": _launcher(sgemm_v1, T, T),
    "v2_coalesced": _launcher(sgemm_v2, T, T),
    "v3_shared_tiling": _launcher(sgemm_v3, T, T),
    "v4_register_1d": _launcher(sgemm_v4, RI * T, T),
    "v5_register_2d": _launcher(sgemm_v5, RI * T, RJ * T),
    "v6_float4": _launcher(sgemm_v6, RI * T, RJ * T, vector=4),
}
