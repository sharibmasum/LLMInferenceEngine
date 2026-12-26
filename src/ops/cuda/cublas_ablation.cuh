#pragma once

#include <cstdint>

namespace llm::ops::cuda {

// Optional cuBLAS dispatch toggle strictly for ablation benchmarking against
// our custom GEMV/GEMM kernels (--use-cublas). Disabled by default.
void set_use_cublas_ablation(bool enabled) noexcept;
bool use_cublas_ablation() noexcept;

// Optional naive 16x16 FP32 matmul toggle for Phase 2 baseline comparison.
// Disabled by default.
void set_use_naive_matmul_ablation(bool enabled) noexcept;
bool use_naive_matmul_ablation() noexcept;

// cuBLAS row-major linear projections Y[M, N] = X[M, K] @ W[N, K]^T with FP32 compute.
void cublas_matmul_f32(const float* d_x, const float* d_w, float* d_y, int M, int N, int K);

void cublas_matmul_f16(const std::uint16_t* d_x,
                       const std::uint16_t* d_w,
                       std::uint16_t* d_y,
                       int M,
                       int N,
                       int K);

void cublas_matmul_f16_to_f32(const std::uint16_t* d_x,
                              const std::uint16_t* d_w,
                              float* d_y,
                              int M,
                              int N,
                              int K);

}  // namespace llm::ops::cuda
