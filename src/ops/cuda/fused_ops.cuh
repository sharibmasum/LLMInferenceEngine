#pragma once

#include <cstddef>
#include <cstdint>

namespace llm::ops::cuda {

// Fused residual addition + RMSNorm:
//   d_x_inout[t, i] = d_x_inout[t, i] + d_residual[t, i]
//   d_norm_out[t, i] = rmsnorm(d_x_inout[t, :], d_weight, eps)[i]
// Eliminates one full hidden-state DRAM round-trip and one kernel launch per sub-block.
void fused_residual_rmsnorm_f32(float* d_x_inout,
                                const float* d_residual,
                                const float* d_weight,
                                float* d_norm_out,
                                int seq_len,
                                int hidden_size,
                                float eps);

void fused_residual_rmsnorm_f16(std::uint16_t* d_x_inout,
                                const std::uint16_t* d_residual,
                                const std::uint16_t* d_weight,
                                std::uint16_t* d_norm_out,
                                int seq_len,
                                int hidden_size,
                                float eps);

// Fused HuggingFace half-split RoPE + KV-Cache Append:
//   - Applies RoPE in-place to d_q [seq_len, n_heads, head_dim]
//   - Applies RoPE to d_k_in [seq_len, n_kv_heads, head_dim] and writes directly
//     into d_k_cache_layer[pos_offset : pos_offset + seq_len]
//   - Copies d_v_in [seq_len, n_kv_heads, head_dim] directly into
//     d_v_cache_layer[pos_offset : pos_offset + seq_len]
// Replaces 3 separate launches (rope Q, rope K, kv_cache_append) with 1 launch.
void fused_rope_kv_append_f32(float* d_q,
                              const float* d_k_in,
                              const float* d_v_in,
                              float* d_k_cache_layer,
                              float* d_v_cache_layer,
                              int seq_len,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim,
                              int pos_offset,
                              float rope_theta);

void fused_rope_kv_append_f16(std::uint16_t* d_q,
                              const std::uint16_t* d_k_in,
                              const std::uint16_t* d_v_in,
                              std::uint16_t* d_k_cache_layer,
                              std::uint16_t* d_v_cache_layer,
                              int seq_len,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim,
                              int pos_offset,
                              float rope_theta);

// Vectorized 128-bit SwiGLU: d_out[i] = silu(d_gate[i]) * d_up[i]. May alias gate/up.
void fused_swiglu_f32(const float* d_gate,
                      const float* d_up,
                      float* d_out,
                      std::size_t n);

void fused_swiglu_f16(const std::uint16_t* d_gate,
                      const std::uint16_t* d_up,
                      std::uint16_t* d_out,
                      std::size_t n);

}  // namespace llm::ops::cuda
