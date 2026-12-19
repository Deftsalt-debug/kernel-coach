#include <metal_stdlib>
using namespace metal;

constant uint kT = 16;
constant uint kRI = 4;
constant uint kQ = kT / 4;

// Port of kernels/sgemm/v1_naive.cu: x runs down the rows.
kernel void sgemm_v1_naive(device const float* A [[buffer(0)]],
                           device const float* B [[buffer(1)]],
                           device float* C [[buffer(2)]],
                           constant uint& n [[buffer(3)]],
                           uint2 p [[thread_position_in_grid]]) {
    const uint i = p.x, j = p.y;
    float c = 0.0f;
    for (uint k = 0; k < n; ++k) c += A[i * n + k] * B[k * n + j];
    C[i * n + j] = c;
}

// Port of kernels/sgemm/v6_float4.cu.
kernel void sgemm_v6_float4(device const float4* A [[buffer(0)]],
                            device const float4* B [[buffer(1)]],
                            device float4* C [[buffer(2)]],
                            constant uint& n [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 t [[thread_position_in_threadgroup]],
                            uint tid [[thread_index_in_threadgroup]],
                            threadgroup float4* As [[threadgroup(0)]],
                            threadgroup float4* Bs [[threadgroup(1)]]) {
    const uint n4 = n / 4;
    const uint i0 = group.y * kRI * kT;
    const uint j4 = group.x * kT + t.x;
    float4 c[kRI] = {float4(0), float4(0), float4(0), float4(0)};
    for (uint k0 = 0; k0 < n; k0 += kT) {
        As[tid] = A[(i0 + tid / kQ) * n4 + k0 / 4 + tid % kQ];
        Bs[tid] = B[(k0 + t.y) * n4 + j4];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k4 = 0; k4 < kQ; ++k4) {
            const float4 b0 = Bs[(4 * k4 + 0) * kT + t.x];
            const float4 b1 = Bs[(4 * k4 + 1) * kT + t.x];
            const float4 b2 = Bs[(4 * k4 + 2) * kT + t.x];
            const float4 b3 = Bs[(4 * k4 + 3) * kT + t.x];
            for (uint r = 0; r < kRI; ++r) {
                const float4 a = As[(t.y + r * kT) * kQ + k4];
                c[r] += a.x * b0;
                c[r] += a.y * b1;
                c[r] += a.z * b2;
                c[r] += a.w * b3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < kRI; ++r) C[(i0 + t.y + r * kT) * n4 + j4] = c[r];
}
