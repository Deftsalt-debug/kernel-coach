// Histogram: count bytes into 256 bins.
#pragma once
#include "../common/harness.h"

constexpr int kBins = 256;

struct HistogramProblem {
    static constexpr const char* kName = "histogram";
    static constexpr int kDefaultSize = 1 << 24;

    int size;
    std::vector<unsigned char> x;
    unsigned char* d_x;
    unsigned int* d_hist;

    explicit HistogramProblem(int n) : size(n), x(n) {
        // The mean of two uniform bytes: a triangular distribution, so middle bins are contended.
        for (int i = 0; i < n; ++i) {
            const uint32_t r = kc::mix32(i, 5);
            x[i] = static_cast<unsigned char>(((r & 0xFF) + ((r >> 8) & 0xFF)) >> 1);
        }
        d_x = kc::upload(x);
        d_hist = kc::device_array<unsigned int>(kBins);
    }
    ~HistogramProblem() { cudaFree(d_x); cudaFree(d_hist); }

    void reset_output() { KC_CUDA(cudaMemset(d_hist, 0, kBins * sizeof(unsigned int))); }
    double flops() const { return 0.0; }

    // Integer counts: the result must be exact.
    kc::Check check() const {
        std::vector<unsigned int> want(kBins, 0);
        for (unsigned char v : x) ++want[v];
        const auto got = kc::download(d_hist, kBins);
        kc::Check c;
        for (int b = 0; b < kBins; ++b) c.expect(got[b], want[b], 0.0, b);
        return c;
    }
};
