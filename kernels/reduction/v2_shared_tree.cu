// v2: reduce inside the block with a tree in shared memory, then do one atomic per block.
#include "host.h"

constexpr int kBlock = 256;

__global__ void reduce(const float* x, float* out, int n) {
    __shared__ float s[kBlock];
    const int t = threadIdx.x;
    const int i = blockIdx.x * kBlock + t;
    s[t] = i < n ? x[i] : 0.0f;

    // Interleaved addressing: partial sums stay spread out at multiples of 2*stride.
    for (int stride = 1; stride < kBlock; stride *= 2) {
        __syncthreads();
        const int left = t * 2 * stride;
        if (left < kBlock) s[left] += s[left + stride];
    }
    if (t == 0) atomicAdd(out, s[0]);
}

static void launch(ReductionProblem& p) {
    const int blocks = kc::round_up(p.size, kBlock) / kBlock;
    reduce<<<blocks, kBlock>>>(p.d_x, p.d_out, p.size);
}

KC_MAIN(ReductionProblem, "v2_shared_tree", launch)
