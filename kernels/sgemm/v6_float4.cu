// v6: same 4x4 patch, but every load moves a float4, so there are 4x fewer load instructions.
#include "host.h"

constexpr int kT = 16;
constexpr int kRI = 4;       // rows per thread
constexpr int kRJ = 4;       // columns per thread: one float4
constexpr int kQ = kT / 4;   // float4s per row of the A tile

__device__ inline void axpy4(float4& c, float a, const float4& b) {
    c.x += a * b.x;
    c.y += a * b.y;
    c.z += a * b.z;
    c.w += a * b.w;
}

__global__ void sgemm(const float4* A, const float4* B, float4* C, int n) {
    __shared__ float4 As[kRI * kT][kQ];
    __shared__ float4 Bs[kT][kT];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * kT + tx;
    const int n4 = n / 4;                       // row length in float4s
    const int i0 = blockIdx.y * kRI * kT;
    const int j4 = blockIdx.x * kT + tx;        // this thread's float4 column

    float4 c[kRI];
    for (int r = 0; r < kRI; ++r) c[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int k0 = 0; k0 < n; k0 += kT) {
        // Each tile is exactly 256 float4s, so every thread loads one of each.
        As[tid / kQ][tid % kQ] = A[(i0 + tid / kQ) * n4 + k0 / 4 + tid % kQ];
        Bs[ty][tx] = B[(k0 + ty) * n4 + j4];
        __syncthreads();
        for (int k4 = 0; k4 < kQ; ++k4) {
            const float4 b0 = Bs[4 * k4 + 0][tx];
            const float4 b1 = Bs[4 * k4 + 1][tx];
            const float4 b2 = Bs[4 * k4 + 2][tx];
            const float4 b3 = Bs[4 * k4 + 3][tx];
            for (int r = 0; r < kRI; ++r) {
                const float4 a = As[ty + r * kT][k4];
                axpy4(c[r], a.x, b0);
                axpy4(c[r], a.y, b1);
                axpy4(c[r], a.z, b2);
                axpy4(c[r], a.w, b3);
            }
        }
        __syncthreads();
    }
    for (int r = 0; r < kRI; ++r) C[(i0 + ty + r * kT) * n4 + j4] = c[r];
}

static void launch(SgemmProblem& p) {
    sgemm<<<dim3(p.size / (kRJ * kT), p.size / (kRI * kT)), dim3(kT, kT)>>>(
        reinterpret_cast<const float4*>(p.d_a), reinterpret_cast<const float4*>(p.d_b),
        reinterpret_cast<float4*>(p.d_c), p.size);
}

KC_MAIN(SgemmProblem, "v6_float4", launch)
