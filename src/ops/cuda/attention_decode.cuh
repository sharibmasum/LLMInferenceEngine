#pragma once

#include <cstdint>

namespace llm::ops::cuda {

// Warp-parallel single-query (T = 1) Grouped-Query Attention decode kernel.
// Uses online FlashDecoding-style per-warp softmax over [0, kv_len), eliminating
// global attn_scores scratch traffic completely. Supports head_dim <= 256.

void gqa_decode_attention_f32(const float* d_q,
                              const float* d_k_cache,
                              const float* d_v_cache,
                              float* d_out,
                              int kv_len,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim);

void gqa_decode_attention_f16(const std::uint16_t* d_q,
                              const std::uint16_t* d_k_cache,
                              const std::uint16_t* d_v_cache,
                              std::uint16_t* d_out,
                              int kv_len,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim);

}  // namespace llm::ops::cuda
