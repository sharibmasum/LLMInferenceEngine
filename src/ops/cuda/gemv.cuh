#pragma once

#include <cstdint>

namespace llm::ops::cuda {

// Optimized vectorized decode GEMV (M = 1): y[N] = W[N, K] @ x[K].
// Uses 128-bit float4 coalesced loads along K, warp-shuffle FP32 reductions,
// and adaptive multi-row / multi-warp occupancy tuning for Tesla T4 (sm_75).

void gemv_f32(const float* d_x, const float* d_w, float* d_y, int N, int K);

void gemv_f16(const std::uint16_t* d_x,
              const std::uint16_t* d_w,
              std::uint16_t* d_y,
              int N,
              int K);

void gemv_f16_to_f32(const std::uint16_t* d_x,
                     const std::uint16_t* d_w,
                     float* d_y,
                     int N,
                     int K);

}  // namespace llm::ops::cuda
