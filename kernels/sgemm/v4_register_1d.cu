// v4: each thread computes 4 rows of one column, so one load of b feeds 4 multiply-adds.
#include "host.h"

constexpr int kT = 16;
constexpr int kRI = 4;  // rows per thread

__global__ void sgemm(const float* A, const float* B, float* C, int n) {
    __shared__ float As[kRI * kT][kT];
    __shared__ float Bs[kT][kT];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i0 = blockIdx.y * kRI * kT + ty;  // this thread owns rows i0 + r*kT
    const int j = blockIdx.x * kT + tx;

    float c[kRI] = {};
    for (int k0 = 0; k0 < n; k0 += kT) {
        for (int r = 0; r < kRI; ++r) As[ty + r * kT][tx] = A[(i0 + r * kT) * n + k0 + tx];
        Bs[ty][tx] = B[(k0 + ty) * n + j];
        __syncthreads();
        for (int k = 0; k < kT; ++k) {
            const float b = Bs[k][tx];
            for (int r = 0; r < kRI; ++r) c[r] += As[ty + r * kT][k] * b;
        }
        __syncthreads();
    }
    for (int r = 0; r < kRI; ++r) C[(i0 + r * kT) * n + j] = c[r];
}

static void launch(SgemmProblem& p) {
    sgemm<<<dim3(p.size / kT, p.size / (kRI * kT)), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
}

KC_MAIN(SgemmProblem, "v4_register_1d", launch)
