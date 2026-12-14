#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/ops.cuh"

#include <cmath>

namespace llm::ops::cuda {

namespace {

__global__ void swiglu_kernel(const float* gate,
                              const float* up,
                              float* out,
                              std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  const float g = gate[idx];
  const float silu = g / (1.0f + expf(-g));
  out[idx] = silu * up[idx];
}

}  // namespace

void swiglu(const float* d_gate, const float* d_up, float* d_out, std::size_t n) {
  if (n == 0) {
    return;
  }
  constexpr std::size_t kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>(ceil_div_size(n, kThreads));
  swiglu_kernel<<<blocks, kThreads>>>(d_gate, d_up, d_out, n);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
