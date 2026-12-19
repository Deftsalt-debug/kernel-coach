// v1: copy each element straight to its destination. Reads are coalesced, writes are not.
#include "host.h"

constexpr int kTile = 32;

__global__ void transpose(const float* in, float* out, int n) {
    const int x = blockIdx.x * kTile + threadIdx.x;
    const int y = blockIdx.y * kTile + threadIdx.y;
    out[x * n + y] = in[y * n + x];
}

static void launch(TransposeProblem& p) {
    const int tiles = p.size / kTile;
    transpose<<<dim3(tiles, tiles), dim3(kTile, kTile)>>>(p.d_in, p.d_out, p.size);
}

KC_MAIN(TransposeProblem, "v1_naive", launch)
