#include "ops/cpu/ops.hpp"

#include <cmath>
#include <stdexcept>

namespace llm::ops::cpu {

namespace {

void rotate_heads_at_pos(float* base,
                         int n_heads,
                         int head_dim,
                         int pos,
                         double theta) {
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    const double exponent =
        static_cast<double>(2 * i) / static_cast<double>(head_dim);
    const double inv_freq = 1.0 / std::pow(theta, exponent);
    const double angle = static_cast<double>(pos) * inv_freq;
    const float cos_val = static_cast<float>(std::cos(angle));
    const float sin_val = static_cast<float>(std::sin(angle));

    for (int h = 0; h < n_heads; ++h) {
      float* vec = base + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
      const float x0 = vec[i];
      const float x1 = vec[i + half];
      // HuggingFace half-split RoPE: x * cos + rotate_half(x) * sin
      vec[i] = x0 * cos_val - x1 * sin_val;
      vec[i + half] = x1 * cos_val + x0 * sin_val;
    }
  }
}

}  // namespace

void rope(float* q,
          float* k,
          int seq_len,
          int n_heads,
          int n_kv_heads,
          int head_dim,
          int pos_offset,
          float rope_theta) {
  if (seq_len < 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (head_dim % 2) != 0 || pos_offset < 0 || rope_theta <= 0.0f) {
    throw std::invalid_argument("rope: invalid dimensions or parameters");
  }

  const std::size_t q_stride =
      static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);
  const std::size_t k_stride =
      static_cast<std::size_t>(n_kv_heads) * static_cast<std::size_t>(head_dim);
  const double theta = static_cast<double>(rope_theta);

  for (int t = 0; t < seq_len; ++t) {
    const int pos = pos_offset + t;
    if (q != nullptr) {
      rotate_heads_at_pos(q + static_cast<std::size_t>(t) * q_stride,
                          n_heads,
                          head_dim,
                          pos,
                          theta);
    }
    if (k != nullptr) {
      rotate_heads_at_pos(k + static_cast<std::size_t>(t) * k_stride,
                          n_kv_heads,
                          head_dim,
                          pos,
                          theta);
    }
  }
}

}  // namespace llm::ops::cpu
