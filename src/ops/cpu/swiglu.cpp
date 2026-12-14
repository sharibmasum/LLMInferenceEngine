#include "ops/cpu/ops.hpp"

#include <cmath>

namespace llm::ops::cpu {

void swiglu(const float* gate, const float* up, float* out, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    const float g = gate[i];
    const float silu = g / (1.0f + std::exp(-g));
    out[i] = silu * up[i];
  }
}

}  // namespace llm::ops::cpu
