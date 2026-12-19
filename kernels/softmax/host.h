// Softmax over the rows of a rows x 512 matrix: y[r][c] = exp(x[r][c] - max_r) / sum_r.
// `size` is the number of rows, rounded up to a multiple of 8 (v3 puts 8 rows in a block).
#pragma once
#include "../common/harness.h"

constexpr int kCols = 512;

struct SoftmaxProblem {
    static constexpr const char* kName = "softmax";
    static constexpr int kDefaultSize = 16384;

    int size;
    std::vector<float> x;
    float* d_x;
    float* d_y;
    float* d_max;  // per-row scratch, used only by v1
    float* d_sum;
    bool writes_row_max = false;  // set by versions that fill d_max, so the check covers it

    explicit SoftmaxProblem(int rows) : size(kc::round_up(rows, 8)), x(size_t(size) * kCols) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = 16.0f * kc::unit_float(uint32_t(i), 4) - 8.0f;  // logits in [-8, 8)
        d_x = kc::upload(x);
        d_y = kc::device_array<float>(x.size());
        d_max = kc::device_array<float>(size);
        d_sum = kc::device_array<float>(size);
    }
    ~SoftmaxProblem() { cudaFree(d_x); cudaFree(d_y); cudaFree(d_max); cudaFree(d_sum); }

    void reset_output() { KC_CUDA(cudaMemset(d_y, 0, x.size() * sizeof(float))); }

    // Convention for throughput: max, subtract, exp, add and scale count as one operation each.
    double flops() const { return 5.0 * double(x.size()); }

    // exp(v - m) turns the absolute error of (v - m), about u*|v - m|, into a relative error. The sum
    // adds a random-walk sqrt(cols)*u. The tolerance is relative to each element; 8 is headroom for
    // the exp approximation and for the rescaling steps of the online version.
    kc::Check check() const {
        const auto y = kc::download(d_y, x.size());
        // Softmax is the same for any subtracted constant, so a wrong row max cancels out of y. It has
        // to be checked on its own.
        const auto maxes = writes_row_max ? kc::download(d_max, size) : std::vector<float>();
        kc::Check c;
        for (int r = 0; r < size; ++r) {
            const float* row = &x[size_t(r) * kCols];
            const double m = *std::max_element(row, row + kCols);
            double sum = 0.0, lowest = m;
            for (int j = 0; j < kCols; ++j) { sum += std::exp(row[j] - m); lowest = std::min(lowest, double(row[j])); }
            if (writes_row_max) c.expect(maxes[r], m, 0.0, r);
            const double rel = 8.0 * kc::kUnitRoundoff * ((m - lowest) + std::sqrt(double(kCols)));
            for (int j = 0; j < kCols; ++j) {
                const double want = std::exp(row[j] - m) / sum;
                c.expect(y[size_t(r) * kCols + j], want, rel * want, size_t(r) * kCols + j);
            }
        }
        return c;
    }
};
