#include "ops/cpu/ops.hpp"

namespace llm::ops::cpu {

void residual_add(const float* x, const float* y, float* out, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = x[i] + y[i];
  }
}

}  // namespace llm::ops::cpu
