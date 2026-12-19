#include <metal_stdlib>
using namespace metal;

// Port of kernels/reduction/v1_naive_atomic.cu. atomicAdd on a float becomes atomic_float.
kernel void reduction_v1_naive_atomic(device const float* x [[buffer(0)]],
                                      device atomic_float* out [[buffer(1)]],
                                      constant uint& n [[buffer(2)]],
                                      uint i [[thread_position_in_grid]]) {
    if (i < n) atomic_fetch_add_explicit(out, x[i], memory_order_relaxed);
}

static float simd_total(float v, uint width) {
    for (uint d = width / 2; d > 0; d /= 2) v += simd_shuffle_down(v, ushort(d));
    return v;  // complete only in lane 0
}

// Port of kernels/reduction/v5_multi_element.cu.
kernel void reduction_v5_multi_element(device const float* x [[buffer(0)]],
                                       device atomic_float* out [[buffer(1)]],
                                       constant uint& n [[buffer(2)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint t [[thread_position_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint warp [[simdgroup_index_in_threadgroup]],
                                       threadgroup float* s [[threadgroup(0)]]) {
    constexpr uint kBlock = 256, kWarp = 32, kWarps = kBlock / kWarp, kPerThread = 16;
    const uint first = group * kBlock * kPerThread;
    float sum = 0.0f;
    for (uint k = 0; k < kPerThread; ++k) {
        const uint i = first + k * kBlock + t;
        if (i < n) sum += x[i];
    }
    // simd_shuffle_down leaves the top lanes undefined, so they must not feed lane 0. They do not:
    // lane 0 only ever adds lanes 16, 8, 4, 2 and 1, whose own inputs stay in range.
    const float warp_total = simd_total(sum, kWarp);
    if (lane == 0) s[warp] = warp_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
        const float total = simd_total(lane < kWarps ? s[lane] : 0.0f, kWarp);
        if (lane == 0) atomic_fetch_add_explicit(out, total, memory_order_relaxed);
    }
}
