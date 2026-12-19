#include <metal_stdlib>
using namespace metal;

constant uint kTile = 32;

// Port of kernels/transpose/v1_naive.cu.
kernel void transpose_v1_naive(device const float* in [[buffer(0)]],
                               device float* out [[buffer(1)]],
                               constant uint& n [[buffer(2)]],
                               uint2 p [[thread_position_in_grid]]) {
    out[p.x * n + p.y] = in[p.y * n + p.x];
}

// Port of kernels/transpose/v3_padded_tile.cu. The padding column is kept so the port is faithful,
// although Apple does not document its threadgroup-memory banking.
kernel void transpose_v3_padded_tile(device const float* in [[buffer(0)]],
                                     device float* out [[buffer(1)]],
                                     constant uint& n [[buffer(2)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint2 t [[thread_position_in_threadgroup]],
                                     threadgroup float* tile [[threadgroup(0)]]) {
    tile[t.y * (kTile + 1) + t.x] = in[(group.y * kTile + t.y) * n + group.x * kTile + t.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[(group.x * kTile + t.y) * n + group.y * kTile + t.x] = tile[t.x * (kTile + 1) + t.y];
}
