// v3: one padding column makes a column walk touch 32 different banks.
#include "host.h"

constexpr int kTile = 32;

__global__ void transpose(const float* in, float* out, int n) {
    __shared__ float tile[kTile][kTile + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;

    tile[ty][tx] = in[(blockIdx.y * kTile + ty) * n + blockIdx.x * kTile + tx];
    __syncthreads();
    // Row stride is 33 words, so consecutive rows land in consecutive banks.
    out[(blockIdx.x * kTile + ty) * n + blockIdx.y * kTile + tx] = tile[tx][ty];
}

static void launch(TransposeProblem& p) {
    const int tiles = p.size / kTile;
    transpose<<<dim3(tiles, tiles), dim3(kTile, kTile)>>>(p.d_in, p.d_out, p.size);
}

KC_MAIN(TransposeProblem, "v3_padded_tile", launch)
