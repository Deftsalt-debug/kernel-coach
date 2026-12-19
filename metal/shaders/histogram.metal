#include <metal_stdlib>
using namespace metal;

constant uint kBins = 256;
constant uint kBlock = 256;
constant uint kWarp = 32;
constant uint kWarps = kBlock / kWarp;
constant uint kPerThread = 16;

// Port of kernels/histogram/v1_global_atomics.cu.
kernel void histogram_v1_global_atomics(device const uchar* x [[buffer(0)]],
                                        device atomic_uint* hist [[buffer(1)]],
                                        constant uint& n [[buffer(2)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        uint t [[thread_position_in_threadgroup]]) {
    const uint first = group * kBlock * kPerThread + t;
    for (uint k = 0; k < kPerThread; ++k) {
        const uint i = first + k * kBlock;
        if (i < n) atomic_fetch_add_explicit(&hist[x[i]], 1u, memory_order_relaxed);
    }
}

// Port of kernels/histogram/v3_per_warp.cu.
kernel void histogram_v3_per_warp(device const uchar* x [[buffer(0)]],
                                  device atomic_uint* hist [[buffer(1)]],
                                  constant uint& n [[buffer(2)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint t [[thread_position_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint warp [[simdgroup_index_in_threadgroup]],
                                  threadgroup atomic_uint* sub [[threadgroup(0)]]) {
    for (uint b = lane; b < kBins; b += kWarp)
        atomic_store_explicit(&sub[warp * kBins + b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint first = group * kBlock * kPerThread + t;
    for (uint k = 0; k < kPerThread; ++k) {
        const uint i = first + k * kBlock;
        if (i < n) atomic_fetch_add_explicit(&sub[warp * kBins + x[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = 0;
    for (uint w = 0; w < kWarps; ++w) total += atomic_load_explicit(&sub[w * kBins + t], memory_order_relaxed);
    atomic_fetch_add_explicit(&hist[t], total, memory_order_relaxed);
}
