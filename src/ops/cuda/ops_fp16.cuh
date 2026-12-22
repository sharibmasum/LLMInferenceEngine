#pragma once

#include <cstddef>
#include <cstdint>

namespace llm::ops::cuda {

// FP16 CUDA operators operating on IEEE-754 binary16 tensors (uint16_t storage)
// while maintaining FP32 accumulation inside RMSNorm, Softmax, RoPE, and GEMM/GEMV.

void embedding_lookup_f16(const std::int32_t* d_token_ids,
                          const std::uint16_t* d_embed_table,
                          std::uint16_t* d_out,
                          int seq_len,
                          int vocab_size,
                          int hidden_size);

void rmsnorm_f16(const std::uint16_t* d_x,
                 const std::uint16_t* d_weight,
                 std::uint16_t* d_out,
                 int seq_len,
                 int hidden_size,
                 float eps);

// Linear projection Y = X @ W^T with FP16 inputs/weights, FP32 accumulation, FP16 output.
void matmul_f16(const std::uint16_t* d_x,
                const std::uint16_t* d_w,
                std::uint16_t* d_y,
                int M,
                int N,
                int K);

// Linear projection Y = X @ W^T with FP16 inputs/weights, FP32 accumulation, FP32 output (LM head).
void matmul_f16_to_f32(const std::uint16_t* d_x,
                       const std::uint16_t* d_w,
                       float* d_y,
                       int M,
                       int N,
                       int K);

// In-place HuggingFace half-split RoPE on FP16 Q/K with FP32/FP64 trigonometric math.
void rope_f16(std::uint16_t* d_q,
              std::uint16_t* d_k,
              int seq_len,
              int n_heads,
              int n_kv_heads,
              int head_dim,
              int pos_offset,
              float rope_theta);

// Causal GQA attention on FP16 Q/K/V with FP32 score scratch and FP32 softmax accumulation.
void causal_gqa_attention_f16(const std::uint16_t* d_q,
                              const std::uint16_t* d_k,
                              const std::uint16_t* d_v,
                              std::uint16_t* d_out,
                              float* d_scores,
                              int q_len,
                              int kv_len,
                              int max_kv_stride,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim,
                              int pos_offset);

// Elementwise SwiGLU on FP16: out = silu(gate) * up (FP32 intermediate). May alias gate/up.
void swiglu_f16(const std::uint16_t* d_gate,
                const std::uint16_t* d_up,
                std::uint16_t* d_out,
                std::size_t n);

// Elementwise residual add on FP16: out = x + y (FP32 intermediate). May alias x/y.
void residual_add_f16(const std::uint16_t* d_x,
                      const std::uint16_t* d_y,
                      std::uint16_t* d_out,
                      std::size_t n);

}  // namespace llm::ops::cuda
