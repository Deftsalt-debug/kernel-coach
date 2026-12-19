// v2: stage a 32x32 tile in shared memory, so both global accesses run along rows.
#include "host.h"

constexpr int kTile = 32;

__global__ void transpose(const float* in, float* out, int n) {
    __shared__ float tile[kTile][kTile];
    const int tx = threadIdx.x, ty = threadIdx.y;

    tile[ty][tx] = in[(blockIdx.y * kTile + ty) * n + blockIdx.x * kTile + tx];
    __syncthreads();
    // The transpose happens here: a warp walks down a column of the tile.
    out[(blockIdx.x * kTile + ty) * n + blockIdx.y * kTile + tx] = tile[tx][ty];
}

static void launch(TransposeProblem& p) {
    const int tiles = p.size / kTile;
    transpose<<<dim3(tiles, tiles), dim3(kTile, kTile)>>>(p.d_in, p.d_out, p.size);
}

KC_MAIN(TransposeProblem, "v2_shared_tile", launch)
