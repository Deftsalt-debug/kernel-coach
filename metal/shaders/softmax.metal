#include <metal_stdlib>
using namespace metal;

constant uint kCols = 512;
constant uint kBlock = 256;
constant uint kWarp = 32;

// Port of kernels/softmax/v1_three_pass.cu: three dispatches, one per step.
kernel void softmax_v1_row_max(device const float* x [[buffer(0)]],
                               device float* maxes [[buffer(1)]],
                               uint r [[threadgroup_position_in_grid]],
                               uint t [[thread_position_in_threadgroup]],
                               threadgroup float* s [[threadgroup(0)]]) {
    device const float* row = x + r * kCols;
    float m = row[t];
    for (uint c = t + kBlock; c < kCols; c += kBlock) m = fmax(m, row[c]);
    s[t] = m;
    for (uint half_ = kBlock / 2; half_ > 0; half_ /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < half_) s[t] = fmax(s[t], s[t + half_]);
    }
    if (t == 0) maxes[r] = s[0];
}

kernel void softmax_v1_row_sum(device const float* x [[buffer(0)]],
                               device const float* maxes [[buffer(1)]],
                               device float* sums [[buffer(2)]],
                               uint r [[threadgroup_position_in_grid]],
                               uint t [[thread_position_in_threadgroup]],
                               threadgroup float* s [[threadgroup(0)]]) {
    device const float* row = x + r * kCols;
    const float m = maxes[r];
    float sum = 0.0f;
    for (uint c = t; c < kCols; c += kBlock) sum += exp(row[c] - m);
    s[t] = sum;
    for (uint half_ = kBlock / 2; half_ > 0; half_ /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < half_) s[t] += s[t + half_];
    }
    if (t == 0) sums[r] = s[0];
}

kernel void softmax_v1_row_scale(device const float* x [[buffer(0)]],
                                 device const float* maxes [[buffer(1)]],
                                 device const float* sums [[buffer(2)]],
                                 device float* y [[buffer(3)]],
                                 uint r [[threadgroup_position_in_grid]],
                                 uint t [[thread_position_in_threadgroup]]) {
    device const float* row = x + r * kCols;
    const float m = maxes[r];
    const float inv = 1.0f / sums[r];
    for (uint c = t; c < kCols; c += kBlock) y[r * kCols + c] = exp(row[c] - m) * inv;
}

static void merge(thread float& m, thread float& s, float m2, float s2) {
    const float top = fmax(m, m2);
    s = s * exp(m - top) + s2 * exp(m2 - top);
    m = top;
}

// Port of kernels/softmax/v3_warp_per_row.cu. __shfl_xor_sync becomes simd_shuffle(v, lane ^ d).
kernel void softmax_v3_warp_per_row(device const float* x [[buffer(0)]],
                                    device float* y [[buffer(1)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint warp [[simdgroup_index_in_threadgroup]]) {
    const uint r = group * (kBlock / kWarp) + warp;
    device const float* row = x + r * kCols;
    float m = row[lane], s = 1.0f;
    for (uint c = lane + kWarp; c < kCols; c += kWarp) merge(m, s, row[c], 1.0f);
    for (uint d = 1; d < kWarp; d *= 2) {
        const float m2 = simd_shuffle(m, ushort(lane ^ d));
        const float s2 = simd_shuffle(s, ushort(lane ^ d));
        merge(m, s, m2, s2);
    }
    const float inv = 1.0f / s;
    for (uint c = lane; c < kCols; c += kWarp) y[r * kCols + c] = exp(row[c] - m) * inv;
}
