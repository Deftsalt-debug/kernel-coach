// v5: each thread sums many elements before any communication, so the tree cost is amortised.
#include "host.h"

constexpr int kBlock = 256;
constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = kBlock / kWarp;
constexpr int kPerThread = 16;

__device__ inline float warp_sum(float v) {
    for (int d = kWarp / 2; d > 0; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;  // complete only in lane 0
}

__global__ void reduce(const float* x, float* out, int n) {
    __shared__ float s[kWarpsPerBlock];
    const int t = threadIdx.x;
    const int lane = t % kWarp;
    const int first = blockIdx.x * kBlock * kPerThread;

    // Stepping by the block size keeps neighbouring threads on neighbouring addresses.
    float sum = 0.0f;
    for (int k = 0; k < kPerThread; ++k) {
        const int i = first + k * kBlock + t;
        if (i < n) sum += x[i];
    }

    const float warp_total = warp_sum(sum);
    if (lane == 0) s[t / kWarp] = warp_total;
    __syncthreads();

    if (t < kWarp) {
        const float total = warp_sum(t < kWarpsPerBlock ? s[t] : 0.0f);
        if (t == 0) atomicAdd(out, total);
    }
}

static void launch(ReductionProblem& p) {
    const int chunk = kBlock * kPerThread;
    const int blocks = kc::round_up(p.size, chunk) / chunk;
    reduce<<<blocks, kBlock>>>(p.d_x, p.d_out, p.size);
}

KC_MAIN(ReductionProblem, "v5_multi_element", launch)
