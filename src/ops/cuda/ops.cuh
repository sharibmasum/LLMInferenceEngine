#pragma once

#include <cstddef>
#include <cstdint>

namespace llm::ops::cuda {

// Gather token embeddings on GPU: out[t, :] = embed_table[token_ids[t], :].
// Caller validates 0 <= token_ids[t] < vocab_size prior to upload.
void embedding_lookup(const std::int32_t* d_token_ids,
                      const float* d_embed_table,
                      float* d_out,
                      int seq_len,
                      int vocab_size,
                      int hidden_size);

// Row-wise RMSNorm on GPU with FP64 variance accumulation.
void rmsnorm(const float* d_x,
             const float* d_weight,
             float* d_out,
             int seq_len,
             int hidden_size,
             float eps);

// Naive linear projection Y = X @ W^T on GPU: X [M, K], W [N, K], Y [M, N].
void matmul(const float* d_x, const float* d_w, float* d_y, int M, int N, int K);

// In-place HuggingFace half-split RoPE on GPU:
// pairs (x[i], x[i + head_dim / 2]) for i in [0, head_dim / 2).
void rope(float* d_q,
          float* d_k,
          int seq_len,
          int n_heads,
          int n_kv_heads,
          int head_dim,
          int pos_offset,
          float rope_theta);

// Causal Grouped-Query Attention on GPU with numerically stable softmax.
// d_q: [q_len, n_heads, head_dim]
// d_k, d_v: [kv_len, n_kv_heads, head_dim]
// d_out: [q_len, n_heads, head_dim]
// d_scores: scratch buffer of shape [q_len, n_heads, max_kv_stride] (max_kv_stride >= kv_len)
void causal_gqa_attention(const float* d_q,
                          const float* d_k,
                          const float* d_v,
                          float* d_out,
                          float* d_scores,
                          int q_len,
                          int kv_len,
                          int max_kv_stride,
                          int n_heads,
                          int n_kv_heads,
                          int head_dim,
                          int pos_offset);

// Elementwise SwiGLU on GPU: out[i] = silu(gate[i]) * up[i]. May alias gate or up.
void swiglu(const float* d_gate, const float* d_up, float* d_out, std::size_t n);

// Elementwise residual addition on GPU: out[i] = x[i] + y[i]. May alias x or y.
void residual_add(const float* d_x, const float* d_y, float* d_out, std::size_t n);

}  // namespace llm::ops::cuda
