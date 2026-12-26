#include "ops/cuda/cublas_ablation.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <atomic>
#include <stdexcept>
#include <string>

namespace llm::ops::cuda {

namespace {

std::atomic<bool> g_use_cublas{false};
std::atomic<bool> g_use_naive_matmul{false};

void check_cublas(cublasStatus_t status, const char* expr) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLAS error (") + std::to_string(status) +
                             ") in " + expr);
  }
}

class CublasHandleHolder {
 public:
  CublasHandleHolder() { check_cublas(cublasCreate(&handle_), "cublasCreate"); }
  ~CublasHandleHolder() {
    if (handle_ != nullptr) {
      cublasDestroy(handle_);
      handle_ = nullptr;
    }
  }
  CublasHandleHolder(const CublasHandleHolder&) = delete;
  CublasHandleHolder& operator=(const CublasHandleHolder&) = delete;

  cublasHandle_t get() const { return handle_; }

 private:
  cublasHandle_t handle_ = nullptr;
};

cublasHandle_t get_cublas_handle() {
  static CublasHandleHolder holder;
  return holder.get();
}

}  // namespace

void set_use_cublas_ablation(bool enabled) noexcept {
  g_use_cublas.store(enabled, std::memory_order_relaxed);
}

bool use_cublas_ablation() noexcept {
  return g_use_cublas.load(std::memory_order_relaxed);
}

void set_use_naive_matmul_ablation(bool enabled) noexcept {
  g_use_naive_matmul.store(enabled, std::memory_order_relaxed);
}

bool use_naive_matmul_ablation() noexcept {
  return g_use_naive_matmul.load(std::memory_order_relaxed);
}

void cublas_matmul_f32(const float* d_x,
                       const float* d_w,
                       float* d_y,
                       int M,
                       int N,
                       int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::cublas_matmul_f32: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  // Row-major Y[M, N] = X[M, K] @ W[N, K]^T <=>
  // Column-major Y_col[N, M] = W_col[K, N]^T @ X_col[K, M].
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_cublas(cublasSgemm(get_cublas_handle(),
                           CUBLAS_OP_T,
                           CUBLAS_OP_N,
                           N,
                           M,
                           K,
                           &alpha,
                           d_w,
                           K,
                           d_x,
                           K,
                           &beta,
                           d_y,
                           N),
               "cublasSgemm");
}

void cublas_matmul_f16(const std::uint16_t* d_x,
                       const std::uint16_t* d_w,
                       std::uint16_t* d_y,
                       int M,
                       int N,
                       int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::cublas_matmul_f16: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_cublas(cublasGemmEx(get_cublas_handle(),
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            N,
                            M,
                            K,
                            &alpha,
                            d_w,
                            CUDA_R_16F,
                            K,
                            d_x,
                            CUDA_R_16F,
                            K,
                            &beta,
                            d_y,
                            CUDA_R_16F,
                            N,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "cublasGemmEx(F16->F16)");
}

void cublas_matmul_f16_to_f32(const std::uint16_t* d_x,
                              const std::uint16_t* d_w,
                              float* d_y,
                              int M,
                              int N,
                              int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::cublas_matmul_f16_to_f32: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_cublas(cublasGemmEx(get_cublas_handle(),
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            N,
                            M,
                            K,
                            &alpha,
                            d_w,
                            CUDA_R_16F,
                            K,
                            d_x,
                            CUDA_R_16F,
                            K,
                            &beta,
                            d_y,
                            CUDA_R_32F,
                            N,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "cublasGemmEx(F16->F32)");
}

}  // namespace llm::ops::cuda
