// Shared host harness for every kernel version.
//
// A version file defines its kernels and one `launch(problem)` function, then ends with
// KC_MAIN(Problem, "version_name", launch). The harness owns everything that must be identical
// across versions: input generation, the CPU reference, the tolerance check and the timing.
//
// Timing uses CUDA events, so it is GPU time and excludes host-side launch overhead.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define KC_CUDA(call)                                                                  \
    do {                                                                               \
        cudaError_t kc_err = (call);                                                   \
        if (kc_err != cudaSuccess) {                                                   \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(kc_err)); \
            std::exit(2);                                                              \
        }                                                                              \
    } while (0)

namespace kc {

// Unit roundoff of IEEE float32: the largest relative error of one correctly rounded operation.
constexpr double kUnitRoundoff = 1.0 / (1 << 24);

// Counter-based generator (the murmur3 finaliser). Element i depends only on (seed, i), so the
// C++, Python and Swift hosts all produce bit-identical inputs.
inline uint32_t mix32(uint32_t i, uint32_t seed) {
    uint32_t h = i + seed * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

// Uniform in [0, 1), exactly representable in float32.
inline float unit_float(uint32_t i, uint32_t seed) {
    return static_cast<float>(mix32(i, seed) >> 8) * (1.0f / 16777216.0f);
}

struct Check {
    bool ok = true;
    double worst = 0.0;  // largest error / tolerance ratio seen; <= 1 passes. 0 for exact kernels.
    std::string detail;

    // Compare one element. `tol` is an absolute tolerance that already accounts for scale.
    void expect(double got, double want, double tol, size_t where) {
        const double err = std::fabs(got - want);
        const double ratio = err == 0.0 ? 0.0 : (tol > 0.0 ? err / tol : INFINITY);
        if (!(ratio <= worst)) worst = ratio;  // written so that NaN is caught too
        if (!(ratio <= 1.0) && ok) {
            ok = false;
            char buf[160];
            std::snprintf(buf, sizeof buf, "element %zu: got %.9g want %.9g tol %.3g", where, got, want, tol);
            detail = buf;
        }
    }
};

struct Options {
    int size = 0;  // 0 means the kernel's default
    int reps = 20;
    int warmup = 3;
};

[[noreturn]] inline void usage_error(const char* message) {
    std::fprintf(stderr, "%s. Use --size N --reps N --warmup N (only warmup can be zero).\n", message);
    std::exit(2);
}

inline Options parse(int argc, char** argv) {
    Options o;
    if (argc % 2 == 0) usage_error("Missing option value");
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        const char* text = argv[i + 1];
        const char* end = text + std::strlen(text);
        int value = 0;
        const auto parsed = std::from_chars(text, end, value);
        if (parsed.ec != std::errc() || parsed.ptr != end || value < (key == "--warmup" ? 0 : 1))
            usage_error("Invalid integer");
        if (key == "--size") o.size = value;
        else if (key == "--reps") o.reps = value;
        else if (key == "--warmup") o.warmup = value;
        else usage_error("Unknown option");
    }
    // The largest launch rounds up to 4,096 elements. All device offsets use signed int.
    if (o.size > INT_MAX - 4095 || o.reps > INT_MAX - o.warmup) usage_error("Integer range exceeded");
    return o;
}

inline void check_extent(const std::string& kernel, int size) {
    // 46,336 is the largest multiple of 64 whose square fits a signed 32-bit index.
    if (((kernel == "sgemm" || kernel == "transpose") && size > 46336)
        || (kernel == "softmax" && size > (INT_MAX / 512 / 8) * 8))
        usage_error("Padded matrix exceeds 32-bit indices");
}

inline double median(std::vector<double> v) {
    if (v.empty()) usage_error("Missing timing samples");
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Run warm-up launches, then `reps` timed launches, check the final output, and print one JSON line.
template <class Problem>
int run(const char* version, void (*launch)(Problem&), const Options& opt, bool quiet = false) {
    check_extent(Problem::kName, opt.size);
    Problem p(opt.size > 0 ? opt.size : Problem::kDefaultSize);

    cudaEvent_t start, stop;
    KC_CUDA(cudaEventCreate(&start));
    KC_CUDA(cudaEventCreate(&stop));
    std::vector<double> ms;
    for (int r = 0; r < opt.warmup + opt.reps; ++r) {
        p.reset_output();
        KC_CUDA(cudaEventRecord(start));
        launch(p);
        KC_CUDA(cudaEventRecord(stop));
        KC_CUDA(cudaEventSynchronize(stop));
        KC_CUDA(cudaGetLastError());
        float t = 0.0f;
        KC_CUDA(cudaEventElapsedTime(&t, start, stop));
        if (r >= opt.warmup) ms.push_back(t);
    }
    KC_CUDA(cudaEventDestroy(start));
    KC_CUDA(cudaEventDestroy(stop));

    const Check c = p.check();
    if (!quiet) {
        cudaDeviceProp prop;
        KC_CUDA(cudaGetDeviceProperties(&prop, 0));
        std::printf("KC_JSON {\"kernel\":\"%s\",\"version\":\"%s\",\"size\":%d,\"device\":\"%s\","
                    "\"correct\":%s,\"error_over_tolerance\":%.4g,\"flops\":%.0f,\"reps\":%d,"
                    "\"median_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f}\n",
                    Problem::kName, version, p.size, prop.name, c.ok ? "true" : "false", std::isfinite(c.worst) ? c.worst : 1e30,
                    p.flops(), opt.reps, median(ms), *std::min_element(ms.begin(), ms.end()),
                    *std::max_element(ms.begin(), ms.end()));
        std::fflush(stdout);
    }
    if (!c.ok) std::fprintf(stderr, "FAIL %s/%s size %d: %s\n", Problem::kName, version, p.size, c.detail.c_str());
    return c.ok ? 0 : 1;
}

template <class T>
T* upload(const std::vector<T>& host) {
    T* dev = nullptr;
    KC_CUDA(cudaMalloc(&dev, host.size() * sizeof(T)));
    KC_CUDA(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

template <class T>
T* device_array(size_t count) {
    T* dev = nullptr;
    KC_CUDA(cudaMalloc(&dev, count * sizeof(T)));
    return dev;
}

template <class T>
std::vector<T> download(const T* dev, size_t count) {
    std::vector<T> host(count);
    KC_CUDA(cudaMemcpy(host.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

inline int round_up(int n, int multiple) { return (n + multiple - 1) / multiple * multiple; }

}  // namespace kc

// The C++ test runner links every version into one binary, so it registers them instead of
// defining main().
#ifdef KC_TEST_RUNNER
#include "registry.h"
#define KC_MAIN(Problem, version, launch) \
    static kc::Register kc_reg(Problem::kName, version, [](const kc::Options& o) { return kc::run<Problem>(version, launch, o, true); });
#else
#define KC_MAIN(Problem, version, launch) \
    int main(int argc, char** argv) { return kc::run<Problem>(version, launch, kc::parse(argc, argv)); }
#endif
