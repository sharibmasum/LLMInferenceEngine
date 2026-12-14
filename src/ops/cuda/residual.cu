#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/ops.cuh"

namespace llm::ops::cuda {

namespace {

__global__ void residual_add_kernel(const float* x,
                                    const float* y,
                                    float* out,
                                    std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  out[idx] = x[idx] + y[idx];
}

}  // namespace

void residual_add(const float* d_x, const float* d_y, float* d_out, std::size_t n) {
  if (n == 0) {
    return;
  }
  constexpr std::size_t kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>(ceil_div_size(n, kThreads));
  residual_add_kernel<<<blocks, kThreads>>>(d_x, d_y, d_out, n);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
