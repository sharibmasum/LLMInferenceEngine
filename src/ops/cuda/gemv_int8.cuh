#pragma once

#include <cstdint>

namespace llm::ops::cuda {

// Custom CUDA INT8 (per-row symmetric Q8_0_ROW) matrix-vector and matrix-matrix ops.
// All FP16 pointers use host-safe uint16_t IEEE-754 half bit representations so
// non-CUDA translation units can include this header cleanly.

// W8A16 decode GEMV (M = 1): y[N] = (W_q[N, K] * scales[N]) @ x[K].
// Uses 128-bit int4 (16x int8) weight loads, on-the-fly FP32 dequantization,
// warp-shuffle reductions, and single per-row scale multiply before storing.
void gemv_w8a16_f16(const std::uint16_t* d_x,
                    const std::int8_t* d_w_q,
                    const float* d_w_scales,
                    std::uint16_t* d_y,
                    int N,
                    int K);

void gemv_w8a16_f16_to_f32(const std::uint16_t* d_x,
                           const std::int8_t* d_w_q,
                           const float* d_w_scales,
                           float* d_y,
                           int N,
                           int K);

// Dynamic per-row symmetric INT8 activation quantization helper for W8A8 __dp4a:
// Computes d_x_scale[0] = max(|x|) / 127.0f and d_x_q[k] = clamp(round(x[k] / scale), -127, 127).
void quantize_row_f16_to_i8(const std::uint16_t* d_x,
                            std::int8_t* d_x_q,
                            float* d_x_scale,
                            int K);

// W8A8 sm_75 __dp4a decode GEMV (M = 1): quantizes FP16 activation vector x into
// caller-provided pre-allocated scratch (d_x_q[K], d_x_scale[1]) and executes
// packed 128-bit int4 __dp4a integer dot products with FP32 rescaling.
void gemv_w8a8_dp4a_f16(const std::uint16_t* d_x,
                        const std::int8_t* d_w_q,
                        const float* d_w_scales,
                        std::uint16_t* d_y,
                        std::int8_t* d_x_q_scratch,
                        float* d_x_scale_scratch,
                        int N,
                        int K);

void gemv_w8a8_dp4a_f16_to_f32(const std::uint16_t* d_x,
                               const std::int8_t* d_w_q,
                               const float* d_w_scales,
                               float* d_y,
                               std::int8_t* d_x_q_scratch,
                               float* d_x_scale_scratch,
                               int N,
                               int K);

// W8A16 matmul: dispatches M == 1 to gemv_w8a16 (or W8A8 dp4a when use_dp4a is
// true and scratch buffers are supplied), and M > 1 to 64x64x16 tiled GEMM with
// on-the-fly shared-memory dequantization and zero dynamic allocations.
void matmul_w8a16_f16(const std::uint16_t* d_x,
                      const std::int8_t* d_w_q,
                      const float* d_w_scales,
                      std::uint16_t* d_y,
                      int M,
                      int N,
                      int K,
                      bool use_dp4a = false,
                      std::int8_t* d_x_q_scratch = nullptr,
                      float* d_x_scale_scratch = nullptr);

void matmul_w8a16_f16_to_f32(const std::uint16_t* d_x,
                             const std::int8_t* d_w_q,
                             const float* d_w_scales,
                             float* d_y,
                             int M,
                             int N,
                             int K,
                             bool use_dp4a = false,
                             std::int8_t* d_x_q_scratch = nullptr,
                             float* d_x_scale_scratch = nullptr);

}  // namespace llm::ops::cuda
