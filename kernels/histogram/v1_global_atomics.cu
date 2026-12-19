// v1: one global atomic per input element.
#include "host.h"

constexpr int kBlock = 256;
constexpr int kPerThread = 16;

__global__ void histogram(const unsigned char* x, unsigned int* hist, int n) {
    const int first = blockIdx.x * kBlock * kPerThread + threadIdx.x;
    for (int k = 0; k < kPerThread; ++k) {
        const int i = first + k * kBlock;
        if (i < n) atomicAdd(&hist[x[i]], 1u);
    }
}

static void launch(HistogramProblem& p) {
    const int chunk = kBlock * kPerThread;
    histogram<<<kc::round_up(p.size, chunk) / chunk, kBlock>>>(p.d_x, p.d_hist, p.size);
}

KC_MAIN(HistogramProblem, "v1_global_atomics", launch)
