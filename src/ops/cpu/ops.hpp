#pragma once

#include <cstddef>
#include <cstdint>

namespace llm::ops::cpu {

// Gather token embeddings: out[t, :] = embed_table[token_ids[t], :].
void embedding_lookup(const std::int32_t* token_ids,
                      const float* embed_table,
                      float* out,
                      int seq_len,
                      int vocab_size,
                      int hidden_size);

// Row-wise RMSNorm: out[t, i] = (x[t, i] / sqrt(mean(x[t]^2) + eps)) * weight[i].
void rmsnorm(const float* x,
             const float* weight,
             float* out,
             int seq_len,
             int hidden_size,
             float eps);

// Linear projection Y = X @ W^T where X is [M, K], W is [N, K], Y is [M, N].
void matmul(const float* x, const float* w, float* y, int M, int N, int K);

// In-place Rotary Position Embeddings using HuggingFace half-split convention:
// pairs (x[i], x[i + head_dim / 2]) for i in [0, head_dim / 2).
void rope(float* q,
          float* k,
          int seq_len,
          int n_heads,
          int n_kv_heads,
          int head_dim,
          int pos_offset,
          float rope_theta);

// Causal Grouped-Query Attention with numerically stable softmax.
// q: [q_len, n_heads, head_dim]
// k, v: [kv_len, n_kv_heads, head_dim]
// out: [q_len, n_heads, head_dim]
// scores_buf: caller-provided scratch buffer of at least kv_len floats.
void causal_gqa_attention(const float* q,
                          const float* k,
                          const float* v,
                          float* out,
                          float* scores_buf,
                          int q_len,
                          int kv_len,
                          int n_heads,
                          int n_kv_heads,
                          int head_dim,
                          int pos_offset);

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i]. May alias gate or up.
void swiglu(const float* gate, const float* up, float* out, std::size_t n);

// Elementwise residual addition: out[i] = x[i] + y[i]. May alias x or y.
void residual_add(const float* x, const float* y, float* out, std::size_t n);

}  // namespace llm::ops::cpu
