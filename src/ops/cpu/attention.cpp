#include "ops/cpu/ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llm::ops::cpu {

void causal_gqa_attention(const float* q,
                          const float* k,
                          const float* v,
                          float* out,
                          float* scores_buf,
                          int q_len,
                          int kv_len,
                          int n_heads,
                          int n_kv_heads,
                          int head_dim,
                          int pos_offset) {
  if (q_len < 0 || kv_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 ||
      head_dim <= 0 || pos_offset < 0 || (n_heads % n_kv_heads) != 0) {
    throw std::invalid_argument("causal_gqa_attention: invalid dimensions");
  }
  if (scores_buf == nullptr) {
    throw std::invalid_argument("causal_gqa_attention: scores_buf must not be null");
  }

  const int group_size = n_heads / n_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const std::size_t q_tok_stride =
      static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);
  const std::size_t kv_tok_stride =
      static_cast<std::size_t>(n_kv_heads) * static_cast<std::size_t>(head_dim);

  for (int qt = 0; qt < q_len; ++qt) {
    const int valid_kv = std::min(kv_len, pos_offset + qt + 1);
    for (int h = 0; h < n_heads; ++h) {
      const int kv_h = h / group_size;
      const float* q_vec =
          q + static_cast<std::size_t>(qt) * q_tok_stride +
          static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
      float* out_vec =
          out + static_cast<std::size_t>(qt) * q_tok_stride +
          static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);

      // 1. Compute scaled dot-product attention scores over causal prefix [0, valid_kv)
      float max_score = -std::numeric_limits<float>::infinity();
      for (int kt = 0; kt < valid_kv; ++kt) {
        const float* k_vec =
            k + static_cast<std::size_t>(kt) * kv_tok_stride +
            static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
          dot += q_vec[d] * k_vec[d];
        }
        const float score = dot * scale;
        scores_buf[kt] = score;
        if (score > max_score) {
          max_score = score;
        }
      }

      // 2. Numerically stable softmax over [0, valid_kv)
      double sum_exp = 0.0;
      for (int kt = 0; kt < valid_kv; ++kt) {
        const float e = std::exp(scores_buf[kt] - max_score);
        scores_buf[kt] = e;
        sum_exp += static_cast<double>(e);
      }
      const float inv_sum = static_cast<float>(1.0 / sum_exp);

      // 3. Weighted sum of V vectors
      for (int d = 0; d < head_dim; ++d) {
        out_vec[d] = 0.0f;
      }
      for (int kt = 0; kt < valid_kv; ++kt) {
        const float prob = scores_buf[kt] * inv_sum;
        const float* v_vec =
            v + static_cast<std::size_t>(kt) * kv_tok_stride +
            static_cast<std::size_t>(kv_h) * static_cast<std::size_t>(head_dim);
        for (int d = 0; d < head_dim; ++d) {
          out_vec[d] += prob * v_vec[d];
        }
      }
    }
  }
}

}  // namespace llm::ops::cpu
