#include "ops/cpu/ops.hpp"

#include <stdexcept>

namespace llm::ops::cpu {

void matmul(const float* x, const float* w, float* y, int M, int N, int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("matmul: negative dimensions");
  }
  for (int m = 0; m < M; ++m) {
    const float* x_row = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
    float* y_row = y + static_cast<std::size_t>(m) * static_cast<std::size_t>(N);
    for (int n = 0; n < N; ++n) {
      const float* w_row = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(K);
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += x_row[k] * w_row[k];
      }
      y_row[n] = acc;
    }
  }
}

}  // namespace llm::ops::cpu
