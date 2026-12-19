// v5: each thread computes a 4x4 patch, so 8 loads feed 16 multiply-adds.
#include "host.h"

constexpr int kT = 16;
constexpr int kRI = 4;  // rows per thread
constexpr int kRJ = 4;  // columns per thread

__global__ void sgemm(const float* A, const float* B, float* C, int n) {
    __shared__ float As[kRI * kT][kT];
    __shared__ float Bs[kT][kRJ * kT];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int i0 = blockIdx.y * kRI * kT + ty;  // rows i0 + r*kT
    const int j0 = blockIdx.x * kRJ * kT + tx;  // columns j0 + q*kT

    float c[kRI][kRJ] = {};
    for (int k0 = 0; k0 < n; k0 += kT) {
        for (int r = 0; r < kRI; ++r) As[ty + r * kT][tx] = A[(i0 + r * kT) * n + k0 + tx];
        for (int q = 0; q < kRJ; ++q) Bs[ty][tx + q * kT] = B[(k0 + ty) * n + j0 + q * kT];
        __syncthreads();
        for (int k = 0; k < kT; ++k) {
            float a[kRI], b[kRJ];
            for (int r = 0; r < kRI; ++r) a[r] = As[ty + r * kT][k];
            for (int q = 0; q < kRJ; ++q) b[q] = Bs[k][tx + q * kT];
            for (int r = 0; r < kRI; ++r)
                for (int q = 0; q < kRJ; ++q) c[r][q] += a[r] * b[q];
        }
        __syncthreads();
    }
    for (int r = 0; r < kRI; ++r)
        for (int q = 0; q < kRJ; ++q) C[(i0 + r * kT) * n + j0 + q * kT] = c[r][q];
}

static void launch(SgemmProblem& p) {
    sgemm<<<dim3(p.size / (kRJ * kT), p.size / (kRI * kT)), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
}

KC_MAIN(SgemmProblem, "v5_register_2d", launch)
