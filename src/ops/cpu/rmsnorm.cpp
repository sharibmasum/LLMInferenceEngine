#include "ops/cpu/ops.hpp"

#include <cmath>
#include <stdexcept>

namespace llm::ops::cpu {

void rmsnorm(const float* x,
             const float* weight,
             float* out,
             int seq_len,
             int hidden_size,
             float eps) {
  if (seq_len < 0 || hidden_size <= 0 || eps <= 0.0f) {
    throw std::invalid_argument("rmsnorm: invalid dimensions or eps");
  }
  const double inv_n = 1.0 / static_cast<double>(hidden_size);
  for (int t = 0; t < seq_len; ++t) {
    const float* x_row =
        x + static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden_size);
    float* out_row =
        out + static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden_size);

    double sum_sq = 0.0;
    for (int i = 0; i < hidden_size; ++i) {
      const double v = static_cast<double>(x_row[i]);
      sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(
        1.0 / std::sqrt(sum_sq * inv_n + static_cast<double>(eps)));

    for (int i = 0; i < hidden_size; ++i) {
      out_row[i] = x_row[i] * inv_rms * weight[i];
    }
  }
}

}  // namespace llm::ops::cpu
