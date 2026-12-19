// v1: every thread adds its element straight into one global counter.
#include "host.h"

constexpr int kBlock = 256;

__global__ void reduce(const float* x, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

static void launch(ReductionProblem& p) {
    const int blocks = kc::round_up(p.size, kBlock) / kBlock;
    reduce<<<blocks, kBlock>>>(p.d_x, p.d_out, p.size);
}

KC_MAIN(ReductionProblem, "v1_naive_atomic", launch)
