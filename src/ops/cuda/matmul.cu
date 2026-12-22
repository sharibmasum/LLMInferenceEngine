#include "ops/cuda/cublas_ablation.cuh"
#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemm.cuh"
#include "ops/cuda/gemv.cuh"
#include "ops/cuda/ops.cuh"

#include <stdexcept>

namespace llm::ops::cuda {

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
  if (M == 1) {
    gemv_f32(d_x, d_w, d_y, N, K);
    return;
  }
  gemm_f32(d_x, d_w, d_y, M, N, K);
}

}  // namespace llm::ops::cuda
