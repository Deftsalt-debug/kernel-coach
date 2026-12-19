// v3: the block loads 16x16 tiles of A and B into shared memory, and each value is reused 16 times.
#include "host.h"

constexpr int kT = 16;

__global__ void sgemm(const float* A, const float* B, float* C, int n) {
    __shared__ float As[kT][kT];
    __shared__ float Bs[kT][kT];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i = blockIdx.y * kT + ty;
    const int j = blockIdx.x * kT + tx;

    float c = 0.0f;
    for (int k0 = 0; k0 < n; k0 += kT) {
        As[ty][tx] = A[i * n + k0 + tx];
        Bs[ty][tx] = B[(k0 + ty) * n + j];
        __syncthreads();
        for (int k = 0; k < kT; ++k) c += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[i * n + j] = c;
}

static void launch(SgemmProblem& p) {
    sgemm<<<dim3(p.size / kT, p.size / kT), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
}

KC_MAIN(SgemmProblem, "v3_shared_tiling", launch)
