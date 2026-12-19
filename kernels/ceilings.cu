// The GPU's roofline ceilings, measured rather than looked up: peak float32 FMA rate and peak
// device-memory bandwidth (the better of a STREAM triad and a read-only scan).
#include "common/harness.h"

__global__ void peak_flops(float* out, int iterations) {
    float a[16];
    for (int i = 0; i < 16; ++i) a[i] = (threadIdx.x + i) * 1e-6f;
    for (int k = 0; k < iterations; ++k)
        for (int i = 0; i < 16; ++i) a[i] = fmaf(a[i], 0.999f, 1e-3f);
    float s = 0.0f;
    for (int i = 0; i < 16; ++i) s += a[i];
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;  // keeps the work alive
}

__global__ void triad(const float4* b, const float4* c, float4* a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    a[i] = make_float4(b[i].x + 3.0f * c[i].x, b[i].y + 3.0f * c[i].y, b[i].z + 3.0f * c[i].z, b[i].w + 3.0f * c[i].w);
}

__global__ void read_only(const float4* b, float4* sink) {
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int first = blockIdx.x * blockDim.x * 16 + threadIdx.x;
    for (int k = 0; k < 16; ++k) {
        const float4 v = b[first + k * blockDim.x];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    if (s.x + s.y + s.z + s.w == 12345.0f) sink[0] = s;  // never true for zeroed input
}

template <class Launch>
double median_ms(const kc::Options& opt, Launch launch) {
    cudaEvent_t start, stop;
    KC_CUDA(cudaEventCreate(&start));
    KC_CUDA(cudaEventCreate(&stop));
    std::vector<double> ms;
    for (int r = 0; r < opt.reps + opt.warmup; ++r) {
        KC_CUDA(cudaEventRecord(start));
        launch();
        KC_CUDA(cudaEventRecord(stop));
        KC_CUDA(cudaEventSynchronize(stop));
        KC_CUDA(cudaGetLastError());
        float t = 0.0f;
        KC_CUDA(cudaEventElapsedTime(&t, start, stop));
        if (r >= opt.warmup) ms.push_back(t);
    }
    KC_CUDA(cudaEventDestroy(start));
    KC_CUDA(cudaEventDestroy(stop));
    return kc::median(ms);
}

int main(int argc, char** argv) {
    kc::Options opt = kc::parse(argc, argv);
    const int n = opt.size > 0 ? kc::round_up(opt.size, 4096) : 1 << 24;  // float4s per array
    const int threads = opt.size > 0 ? 4096 : 1 << 20, iterations = opt.size > 0 ? 8 : 4096;
    float* out = kc::device_array<float>(threads);
    float4* a = kc::device_array<float4>(n);
    float4* b = kc::device_array<float4>(n);
    float4* c = kc::device_array<float4>(n);
    for (float4* p : {a, b, c}) KC_CUDA(cudaMemset(p, 0, size_t(n) * sizeof(float4)));

    const double compute = median_ms(opt, [&] { peak_flops<<<threads / 256, 256>>>(out, iterations); });
    const double stream = median_ms(opt, [&] { triad<<<n / 256, 256>>>(b, c, a); });
    const double scan = median_ms(opt, [&] { read_only<<<n / 4096, 256>>>(b, a); });
    cudaDeviceProp prop;
    KC_CUDA(cudaGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.name, "GPGPU-Sim", 9) == 0) {
        // Emulated event clocks can return elapsed host seconds or zero.
        std::printf("KC_JSON {\"kernel\":\"ceilings\",\"device\":\"%s\",\"reps\":%d}\n",
                    prop.name, opt.reps);
    } else {
        if (!(compute > 0 && stream > 0 && scan > 0)) {
            std::fprintf(stderr, "No measurable event duration for one or more ceilings\n");
            return 1;
        }
        std::printf("KC_JSON {\"kernel\":\"ceilings\",\"device\":\"%s\",\"reps\":%d,\"gflops\":%.9g,"
                    "\"triad_gbytes_per_s\":%.9g,\"read_gbytes_per_s\":%.9g}\n",
                    prop.name, opt.reps, 32.0 * threads * iterations / compute / 1e6, 48.0 * n / stream / 1e6,
                    16.0 * n / scan / 1e6);
    }
    for (float4* p : {a, b, c}) KC_CUDA(cudaFree(p));
    KC_CUDA(cudaFree(out));
    return 0;
}
