// v3: one sub-histogram per warp, so threads only contend with the 31 others in their warp.
#include "host.h"

constexpr int kBlock = 256;
constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = kBlock / kWarp;
constexpr int kPerThread = 16;

__global__ void histogram(const unsigned char* x, unsigned int* hist, int n) {
    __shared__ unsigned int sub[kWarpsPerBlock][kBins];
    const int t = threadIdx.x;
    const int w = t / kWarp;
    for (int b = t % kWarp; b < kBins; b += kWarp) sub[w][b] = 0;
    __syncthreads();

    const int first = blockIdx.x * kBlock * kPerThread + t;
    for (int k = 0; k < kPerThread; ++k) {
        const int i = first + k * kBlock;
        if (i < n) atomicAdd(&sub[w][x[i]], 1u);
    }
    __syncthreads();

    unsigned int total = 0;
    for (int v = 0; v < kWarpsPerBlock; ++v) total += sub[v][t];
    atomicAdd(&hist[t], total);
}

static void launch(HistogramProblem& p) {
    const int chunk = kBlock * kPerThread;
    histogram<<<kc::round_up(p.size, chunk) / chunk, kBlock>>>(p.d_x, p.d_hist, p.size);
}

KC_MAIN(HistogramProblem, "v3_per_warp", launch)
