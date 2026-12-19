#include <metal_stdlib>
using namespace metal;

// The two ceilings of the Mac's roofline, measured rather than looked up.

// Compute: 16 independent float4 chains per thread, no memory traffic.
kernel void peak_flops(device float* out [[buffer(0)]],
                       constant uint& iterations [[buffer(1)]],
                       uint id [[thread_position_in_grid]]) {
    float4 a[4];
    for (uint i = 0; i < 4; ++i) a[i] = float4(id + i, id + i + 1, id + i + 2, id + i + 3) * 1e-6f;
    const float4 m = float4(0.999f), k = float4(1e-3f);
    for (uint i = 0; i < iterations; ++i) {
        a[0] = fma(a[0], m, k);
        a[1] = fma(a[1], m, k);
        a[2] = fma(a[2], m, k);
        a[3] = fma(a[3], m, k);
    }
    const float4 s = a[0] + a[1] + a[2] + a[3];
    out[id] = s.x + s.y + s.z + s.w;  // keeps the work alive
}

// Bandwidth, read only: each thread scans 16 floats. Scalar reads reached a higher rate than float4
// reads on an M4.
kernel void read_only(device const float* b [[buffer(0)]],
                      device float* sink [[buffer(1)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint t [[thread_position_in_threadgroup]]) {
    float s = 0.0f;
    for (uint k = 0; k < 16; ++k) s += b[group * 4096 + k * 256 + t];
    if (s == 12345.0f) sink[0] = s;  // never true for zeroed input
}

// Bandwidth: STREAM triad, two float4 reads and one write per thread.
kernel void triad(device const float4* b [[buffer(0)]],
                  device const float4* c [[buffer(1)]],
                  device float4* a [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    a[i] = b[i] + 3.0f * c[i];
}
