// SGEMM: C = A * B for n x n row-major matrices. n is rounded up to a multiple of 64, the largest
// tile any version computes per block.
#pragma once
#include "../common/harness.h"

struct SgemmProblem {
    static constexpr const char* kName = "sgemm";
    static constexpr int kDefaultSize = 1024;

    int size;
    std::vector<float> a, b;
    float *d_a, *d_b, *d_c;

    explicit SgemmProblem(int n) : size(kc::round_up(n, 64)), a(size_t(size) * size), b(a.size()) {
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = kc::unit_float(uint32_t(i), 31) - 0.5f;
            b[i] = kc::unit_float(uint32_t(i), 32) - 0.5f;
        }
        d_a = kc::upload(a);
        d_b = kc::upload(b);
        d_c = kc::device_array<float>(a.size());
    }
    ~SgemmProblem() { cudaFree(d_a); cudaFree(d_b); cudaFree(d_c); }

    void reset_output() { KC_CUDA(cudaMemset(d_c, 0, a.size() * sizeof(float))); }
    double flops() const { return 2.0 * size * double(size) * size; }

    // Each entry is a dot product, so the reduction policy applies with scale sum_k |a_ik * b_kj|.
    // The reference is double precision, in i-k-j order so it stays fast on a CPU.
    kc::Check check() const {
        const auto c = kc::download(d_c, a.size());
        std::vector<double> want(size), scale(size);
        kc::Check result;
        for (int i = 0; i < size; ++i) {
            std::fill(want.begin(), want.end(), 0.0);
            std::fill(scale.begin(), scale.end(), 0.0);
            for (int k = 0; k < size; ++k) {
                const double aik = a[size_t(i) * size + k];
                const float* bk = &b[size_t(k) * size];
                for (int j = 0; j < size; ++j) {
                    const double prod = aik * bk[j];
                    want[j] += prod;
                    scale[j] += std::fabs(prod);
                }
            }
            for (int j = 0; j < size; ++j)
                result.expect(c[size_t(i) * size + j], want[j],
                              4.0 * std::sqrt(double(size)) * kc::kUnitRoundoff * scale[j], size_t(i) * size + j);
        }
        return result;
    }
};
