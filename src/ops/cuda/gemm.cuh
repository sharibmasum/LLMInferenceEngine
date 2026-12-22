#pragma once

#include <cstdint>

namespace llm::ops::cuda {

// Shared-memory + 4x4 register-tiled prefill GEMM: Y[M, N] = X[M, K] @ W[N, K]^T.
// Uses FP32 accumulation for all precisions; dispatches M == 1 to vectorized GEMV.

void gemm_f32(const float* d_x, const float* d_w, float* d_y, int M, int N, int K);

void gemm_f16(const std::uint16_t* d_x,
              const std::uint16_t* d_w,
              std::uint16_t* d_y,
              int M,
              int N,
              int K);

void gemm_f16_to_f32(const std::uint16_t* d_x,
                     const std::uint16_t* d_w,
                     float* d_y,
                     int M,
                     int N,
                     int K);

}  // namespace llm::ops::cuda
