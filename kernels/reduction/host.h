// Reduction: out = sum(x[0..n)).
#pragma once
#include "../common/harness.h"

struct ReductionProblem {
    static constexpr const char* kName = "reduction";
    static constexpr int kDefaultSize = 1 << 24;

    int size;
    std::vector<float> x;
    float* d_x;
    float* d_out;

    explicit ReductionProblem(int n) : size(n), x(n) {
        for (int i = 0; i < n; ++i) x[i] = kc::unit_float(i, 1);
        d_x = kc::upload(x);
        d_out = kc::device_array<float>(1);
    }
    ~ReductionProblem() { cudaFree(d_x); cudaFree(d_out); }

    void reset_output() { KC_CUDA(cudaMemset(d_out, 0, sizeof(float))); }
    double flops() const { return size; }

    // Parallel summation order is not fixed, so bit-exact equality is the wrong test. The worst-case
    // bound (n-1)*u*sum|x| is too loose to catch bugs. Rounding errors behave like a random walk,
    // which gives sqrt(n)*u*sum|x|; the factor 4 is headroom.
    kc::Check check() const {
        double want = 0.0, scale = 0.0;
        for (float v : x) { want += v; scale += std::fabs(v); }
        kc::Check c;
        c.expect(kc::download(d_out, 1)[0], want, 4.0 * std::sqrt(double(size)) * kc::kUnitRoundoff * scale, 0);
        return c;
    }
};
