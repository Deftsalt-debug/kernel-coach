// v4: reduce inside each warp with register-to-register shuffles; shared memory only joins warps.
#include "host.h"

constexpr int kBlock = 256;
constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = kBlock / kWarp;

__device__ inline float warp_sum(float v) {
    for (int d = kWarp / 2; d > 0; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;  // complete only in lane 0
}

__global__ void reduce(const float* x, float* out, int n) {
    __shared__ float s[kWarpsPerBlock];
    const int t = threadIdx.x;
    const int lane = t % kWarp;
    const int i = blockIdx.x * kBlock + t;

    const float warp_total = warp_sum(i < n ? x[i] : 0.0f);
    if (lane == 0) s[t / kWarp] = warp_total;
    __syncthreads();

    if (t < kWarp) {  // the first warp joins the per-warp totals
        const float total = warp_sum(t < kWarpsPerBlock ? s[t] : 0.0f);
        if (t == 0) atomicAdd(out, total);
    }
}

static void launch(ReductionProblem& p) {
    const int blocks = kc::round_up(p.size, kBlock) / kBlock;
    reduce<<<blocks, kBlock>>>(p.d_x, p.d_out, p.size);
}

KC_MAIN(ReductionProblem, "v4_warp_shuffle", launch)
