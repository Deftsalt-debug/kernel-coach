// v3: one warp owns one row. Shuffles replace shared memory, and no block-wide barrier is needed.
#include "host.h"

constexpr int kBlock = 256;
constexpr int kWarp = 32;
constexpr int kRowsPerBlock = kBlock / kWarp;

__device__ inline void merge(float& m, float& s, float m2, float s2) {
    const float top = fmaxf(m, m2);
    s = s * expf(m - top) + s2 * expf(m2 - top);
    m = top;
}

__global__ void softmax(const float* x, float* y) {
    const int lane = threadIdx.x % kWarp;
    const int r = blockIdx.x * kRowsPerBlock + threadIdx.x / kWarp;
    const float* row = x + r * kCols;

    float m = row[lane], s = 1.0f;
    for (int c = lane + kWarp; c < kCols; c += kWarp) merge(m, s, row[c], 1.0f);

    // Butterfly exchange: after log2(32) steps every lane holds the row's max and sum.
    for (int d = 1; d < kWarp; d *= 2) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, d);
        const float s2 = __shfl_xor_sync(0xffffffffu, s, d);
        merge(m, s, m2, s2);
    }

    const float inv = 1.0f / s;
    for (int c = lane; c < kCols; c += kWarp) y[r * kCols + c] = expf(row[c] - m) * inv;
}

static void launch(SoftmaxProblem& p) { softmax<<<p.size / kRowsPerBlock, kBlock>>>(p.d_x, p.d_y); }

KC_MAIN(SoftmaxProblem, "v3_warp_per_row", launch)
