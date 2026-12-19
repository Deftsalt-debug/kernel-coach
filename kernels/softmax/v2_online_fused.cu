// v2: online softmax. Max and sum are found together in one pass, so three kernels become one.
#include "host.h"

constexpr int kBlock = 256;  // one block per row

// A running (max, sum) pair, where sum = sum(exp(v - max)) over the values seen so far. When the
// max grows, the old sum is rescaled instead of being recomputed.
__device__ inline void merge(float& m, float& s, float m2, float s2) {
    const float top = fmaxf(m, m2);
    s = s * expf(m - top) + s2 * expf(m2 - top);
    m = top;
}

__global__ void softmax(const float* x, float* y) {
    __shared__ float ms[kBlock];
    __shared__ float ss[kBlock];
    const int t = threadIdx.x;
    const float* row = x + blockIdx.x * kCols;

    float m = row[t], s = 1.0f;
    for (int c = t + kBlock; c < kCols; c += kBlock) merge(m, s, row[c], 1.0f);

    ms[t] = m;
    ss[t] = s;
    for (int half = kBlock / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) {
            m = ms[t];
            s = ss[t];
            merge(m, s, ms[t + half], ss[t + half]);
            ms[t] = m;
            ss[t] = s;
        }
    }
    __syncthreads();
    m = ms[0];
    const float inv = 1.0f / ss[0];
    for (int c = t; c < kCols; c += kBlock) y[blockIdx.x * kCols + c] = expf(row[c] - m) * inv;
}

static void launch(SoftmaxProblem& p) { softmax<<<p.size, kBlock>>>(p.d_x, p.d_y); }

KC_MAIN(SoftmaxProblem, "v2_online_fused", launch)
