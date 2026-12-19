// v3: same tree, but partial sums are always packed into the front of the array.
#include "host.h"

constexpr int kBlock = 256;

__global__ void reduce(const float* x, float* out, int n) {
    __shared__ float s[kBlock];
    const int t = threadIdx.x;
    const int i = blockIdx.x * kBlock + t;
    s[t] = i < n ? x[i] : 0.0f;

    // Sequential addressing: live values occupy s[0..half), so a warp touches consecutive words.
    for (int half = kBlock / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) s[t] += s[t + half];
    }
    if (t == 0) atomicAdd(out, s[0]);
}

static void launch(ReductionProblem& p) {
    const int blocks = kc::round_up(p.size, kBlock) / kBlock;
    reduce<<<blocks, kBlock>>>(p.d_x, p.d_out, p.size);
}

KC_MAIN(ReductionProblem, "v3_sequential_addressing", launch)
