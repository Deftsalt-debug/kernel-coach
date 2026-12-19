// Transpose: out[x][y] = in[y][x] for an n x n row-major matrix. n is rounded up to a multiple of 32.
#pragma once
#include "../common/harness.h"

struct TransposeProblem {
    static constexpr const char* kName = "transpose";
    static constexpr int kDefaultSize = 4096;

    int size;
    std::vector<float> in;
    float* d_in;
    float* d_out;

    explicit TransposeProblem(int n) : size(kc::round_up(n, 32)), in(size_t(size) * size) {
        for (size_t i = 0; i < in.size(); ++i) in[i] = kc::unit_float(uint32_t(i), 2);
        d_in = kc::upload(in);
        d_out = kc::device_array<float>(in.size());
    }
    ~TransposeProblem() { cudaFree(d_in); cudaFree(d_out); }

    void reset_output() { KC_CUDA(cudaMemset(d_out, 0, in.size() * sizeof(float))); }
    double flops() const { return 0.0; }

    // Pure data movement: the result must be exact.
    kc::Check check() const {
        const auto out = kc::download(d_out, in.size());
        kc::Check c;
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                c.expect(out[size_t(x) * size + y], in[size_t(y) * size + x], 0.0, size_t(x) * size + y);
        return c;
    }
};
