#include "ops/cuda/cublas_ablation.cuh"
#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemm.cuh"
#include "ops/cuda/gemv.cuh"
#include "ops/cuda/ops.cuh"

#include <stdexcept>

namespace llm::ops::cuda {

namespace {

__global__ void naive_matmul_f32_kernel(const float* __restrict__ x,
                                        const float* __restrict__ w,
                                        float* __restrict__ y,
                                        int M,
                                        int N,
                                        int K) {
  const int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int m = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (m >= M || n >= N) {
    return;
  }

  const float* x_row = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
  const float* w_row = w + static_cast<std::size_t>(n) * static_cast<std::size_t>(K);

  float acc = 0.0f;
  for (int k = 0; k < K; ++k) {
    acc += x_row[k] * w_row[k];
  }
  y[static_cast<std::size_t>(m) * static_cast<std::size_t>(N) +
    static_cast<std::size_t>(n)] = acc;
}

}  // namespace

void matmul(const float* d_x, const float* d_w, float* d_y, int M, int N, int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::matmul: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  if (use_cublas_ablation()) {
    cublas_matmul_f32(d_x, d_w, d_y, M, N, K);
    return;
  }
  if (use_naive_matmul_ablation()) {
    const dim3 block(16, 16);
    const dim3 grid(static_cast<unsigned int>(ceil_div(N, 16)),
                    static_cast<unsigned int>(ceil_div(M, 16)));
    naive_matmul_f32_kernel<<<grid, block>>>(d_x, d_w, d_y, M, N, K);
    CUDA_CHECK_LAST();
    return;
  }
  if (M == 1) {
    gemv_f32(d_x, d_w, d_y, N, K);
    return;
  }
  gemm_f32(d_x, d_w, d_y, M, N, K);
}

}  // namespace llm::ops::cuda
