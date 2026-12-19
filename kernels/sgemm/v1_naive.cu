// v1: one thread per output element, with threadIdx.x running down the rows.
#include "host.h"

constexpr int kT = 16;

__global__ void sgemm(const float* A, const float* B, float* C, int n) {
    const int i = blockIdx.x * kT + threadIdx.x;  // row: varies fastest inside a warp
    const int j = blockIdx.y * kT + threadIdx.y;
    float c = 0.0f;
    for (int k = 0; k < n; ++k) c += A[i * n + k] * B[k * n + j];
    C[i * n + j] = c;
}

static void launch(SgemmProblem& p) {
    sgemm<<<dim3(p.size / kT, p.size / kT), dim3(kT, kT)>>>(p.d_a, p.d_b, p.d_c, p.size);
}

KC_MAIN(SgemmProblem, "v1_naive", launch)
