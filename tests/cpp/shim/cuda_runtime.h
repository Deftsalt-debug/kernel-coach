// A tiny CUDA stand-in that executes the real .cu files on the CPU, for correctness tests only.
//
// Every CUDA thread is a fiber. Blocks run one after another, and inside a block each fiber runs until
// it reaches a barrier or a shuffle. That makes `__shared__` a plain static, and it makes barrier bugs
// deterministic: the runner executes each kernel with lanes in ascending and then descending order,
// and a missing __syncthreads() gives a wrong answer in at least one of them.
//
// It says nothing about performance.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>

#define __global__ static
#define __device__
#define __host__
#define __shared__ static

struct dim3 {
    int x, y, z;
    dim3(int x_ = 1, int y_ = 1, int z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct alignas(16) float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

namespace shim {
struct Lane { dim3 block, thread; };
extern Lane* lane;             // the fiber that is running now
extern dim3 grid_dim, block_dim;
extern bool descending;        // order in which fibers are resumed
void block_barrier();
uint32_t shuffle(uint32_t bits, int source_lane);
int lane_id();
void launch(dim3 grid, dim3 block, const std::function<void()>& body);
}  // namespace shim

#define blockIdx (shim::lane->block)
#define threadIdx (shim::lane->thread)
#define blockDim (shim::block_dim)
#define gridDim (shim::grid_dim)

inline void __syncthreads() { shim::block_barrier(); }

template <class T>
T kc_shfl(T v, int src) {
    static_assert(sizeof(T) == 4, "the shim shuffles 32-bit values only");
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    bits = shim::shuffle(bits, src);
    std::memcpy(&v, &bits, 4);
    return v;
}
// Out-of-range sources return the caller's own value, as on real hardware.
template <class T>
T __shfl_down_sync(unsigned, T v, int d) { const int l = shim::lane_id(); return kc_shfl(v, l + d < 32 ? l + d : l); }
template <class T>
T __shfl_xor_sync(unsigned, T v, int d) { return kc_shfl(v, shim::lane_id() ^ d); }

// One fiber runs at a time, so a plain read-modify-write is atomic.
template <class T>
T atomicAdd(T* p, T v) { const T old = *p; *p = old + v; return old; }

using cudaError_t = int;
using cudaEvent_t = int;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
struct cudaDeviceProp { char name[256]; };
inline const char* cudaGetErrorString(cudaError_t) { return "shim error"; }
inline cudaError_t cudaGetLastError() { return 0; }
template <class T>
cudaError_t cudaMalloc(T** p, size_t bytes) {
    *p = static_cast<T*>(std::aligned_alloc(256, (bytes + 255) / 256 * 256));
    if (!*p) return 1;
    std::memset(static_cast<void*>(*p), 0xCD, bytes);  // poison, so unwritten output is caught
    return 0;
}
inline cudaError_t cudaFree(void* p) { std::free(p); return 0; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, int) { std::memcpy(d, s, n); return 0; }
inline cudaError_t cudaMemset(void* d, int v, size_t n) { std::memset(d, v, n); return 0; }
inline cudaError_t cudaEventCreate(cudaEvent_t*) { return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventRecord(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; return 0; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { std::strcpy(p->name, "cpu-shim"); return 0; }
