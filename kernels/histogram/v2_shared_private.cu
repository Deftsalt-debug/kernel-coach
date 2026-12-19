// v2: each block counts into a private histogram in shared memory, then merges it once.
#include "host.h"

constexpr int kBlock = 256;
constexpr int kPerThread = 16;

__global__ void histogram(const unsigned char* x, unsigned int* hist, int n) {
    __shared__ unsigned int local[kBins];
    const int t = threadIdx.x;
    local[t] = 0;  // kBlock == kBins, so each thread clears one bin
    __syncthreads();

    const int first = blockIdx.x * kBlock * kPerThread + t;
    for (int k = 0; k < kPerThread; ++k) {
        const int i = first + k * kBlock;
        if (i < n) atomicAdd(&local[x[i]], 1u);
    }
    __syncthreads();
    atomicAdd(&hist[t], local[t]);
}

static void launch(HistogramProblem& p) {
    const int chunk = kBlock * kPerThread;
    histogram<<<kc::round_up(p.size, chunk) / chunk, kBlock>>>(p.d_x, p.d_hist, p.size);
}

KC_MAIN(HistogramProblem, "v2_shared_private", launch)
