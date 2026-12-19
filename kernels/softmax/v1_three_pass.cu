// v1: three kernels, one per mathematical step. Each one reads the whole input again.
#include "host.h"

constexpr int kBlock = 256;  // one block per row

__global__ void row_max(const float* x, float* maxes) {
    __shared__ float s[kBlock];
    const int t = threadIdx.x;
    const float* row = x + blockIdx.x * kCols;
    float m = row[t];
    for (int c = t + kBlock; c < kCols; c += kBlock) m = fmaxf(m, row[c]);
    s[t] = m;
    for (int half = kBlock / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) s[t] = fmaxf(s[t], s[t + half]);
    }
    if (t == 0) maxes[blockIdx.x] = s[0];
}

__global__ void row_sum(const float* x, const float* maxes, float* sums) {
    __shared__ float s[kBlock];
    const int t = threadIdx.x;
    const float* row = x + blockIdx.x * kCols;
    const float m = maxes[blockIdx.x];
    float sum = 0.0f;
    for (int c = t; c < kCols; c += kBlock) sum += expf(row[c] - m);
    s[t] = sum;
    for (int half = kBlock / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) s[t] += s[t + half];
    }
    if (t == 0) sums[blockIdx.x] = s[0];
}

__global__ void row_scale(const float* x, const float* maxes, const float* sums, float* y) {
    const int t = threadIdx.x;
    const float* row = x + blockIdx.x * kCols;
    const float m = maxes[blockIdx.x];
    const float inv = 1.0f / sums[blockIdx.x];
    for (int c = t; c < kCols; c += kBlock) y[blockIdx.x * kCols + c] = expf(row[c] - m) * inv;
}

static void launch(SoftmaxProblem& p) {
    p.writes_row_max = true;
    row_max<<<p.size, kBlock>>>(p.d_x, p.d_max);
    row_sum<<<p.size, kBlock>>>(p.d_x, p.d_max, p.d_sum);
    row_scale<<<p.size, kBlock>>>(p.d_x, p.d_max, p.d_sum, p.d_y);
}

KC_MAIN(SoftmaxProblem, "v1_three_pass", launch)
