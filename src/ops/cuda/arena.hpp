#pragma once

#include "core/config.hpp"
#include "core/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace llm::ops::cuda {

constexpr std::size_t kGpuArenaAlignmentBytes = 256;

struct GpuLlamaLayerWeights {
  const float* input_layernorm = nullptr;           // [hidden_size]
  const float* q_proj = nullptr;                    // [hidden_size, hidden_size]
  const float* k_proj = nullptr;                    // [kv_dim, hidden_size]
  const float* v_proj = nullptr;                    // [kv_dim, hidden_size]
  const float* o_proj = nullptr;                    // [hidden_size, hidden_size]
  const float* post_attention_layernorm = nullptr;  // [hidden_size]
  const float* gate_proj = nullptr;                 // [intermediate_size, hidden_size]
  const float* up_proj = nullptr;                   // [intermediate_size, hidden_size]
  const float* down_proj = nullptr;                 // [hidden_size, intermediate_size]
};

// Move-only RAII container holding all FP32 Llama weights in a single
// 256-byte-aligned contiguous CUDA allocation.
class GpuLlamaWeights {
 public:
  GpuLlamaWeights() = default;
  ~GpuLlamaWeights();

  GpuLlamaWeights(const GpuLlamaWeights&) = delete;
  GpuLlamaWeights& operator=(const GpuLlamaWeights&) = delete;

  GpuLlamaWeights(GpuLlamaWeights&& other) noexcept;
  GpuLlamaWeights& operator=(GpuLlamaWeights&& other) noexcept;

  // Validates and uploads all Llama weights from an mmap'd .safetensors file
  // (converting F16/BF16 weights to FP32 per tensor without duplicating the
  // entire checkpoint in host RAM).
  static GpuLlamaWeights upload_from_safetensors(const ModelConfig& cfg,
                                                 const SafetensorsFile& st);

  void reset() noexcept;
  std::size_t total_bytes() const { return total_bytes_; }
  bool empty() const { return device_blob_ == nullptr; }

  const float* embed_tokens = nullptr;
  std::vector<GpuLlamaLayerWeights> layers;
  const float* final_norm = nullptr;
  const float* lm_head = nullptr;

 private:
  void* device_blob_ = nullptr;
  std::size_t total_bytes_ = 0;
};

// Single pre-allocated contiguous GPU scratchpad partitioned into
// 256-byte-aligned sub-buffers for zero-allocation forward passes (NFR-04).
class GpuActivationArena {
 public:
  GpuActivationArena() = default;
  ~GpuActivationArena();

  GpuActivationArena(const GpuActivationArena&) = delete;
  GpuActivationArena& operator=(const GpuActivationArena&) = delete;

  GpuActivationArena(GpuActivationArena&& other) noexcept;
  GpuActivationArena& operator=(GpuActivationArena&& other) noexcept;

  void allocate(const ModelConfig& cfg, int max_seq);
  void reset() noexcept;

  int max_seq_len() const { return max_seq_len_; }
  std::size_t total_bytes() const { return total_bytes_; }
  bool empty() const { return device_blob_ == nullptr; }

  void upload_tokens(const std::int32_t* host_tokens, int seq_len);
  void copy_to_host(const float* d_src, float* h_dst, std::size_t count) const;
  void synchronize() const;

  std::int32_t* d_tokens = nullptr;  // [max_seq_len]
  float* x = nullptr;                // [max_seq_len, hidden_size]
  float* h = nullptr;                // [max_seq_len, hidden_size]
  float* q = nullptr;                // [max_seq_len, hidden_size]
  float* k = nullptr;                // [max_seq_len, kv_dim]
  float* v = nullptr;                // [max_seq_len, kv_dim]
  float* attn_scores = nullptr;      // [max_seq_len, num_attention_heads, max_seq_len]
  float* attn_out = nullptr;         // [max_seq_len, hidden_size]
  float* proj_out = nullptr;         // [max_seq_len, hidden_size]
  float* gate = nullptr;             // [max_seq_len, intermediate_size]
  float* up = nullptr;               // [max_seq_len, intermediate_size]
  float* logits = nullptr;           // [max_seq_len, vocab_size]

 private:
  void clear_pointers() noexcept;

  void* device_blob_ = nullptr;
  std::size_t total_bytes_ = 0;
  int max_seq_len_ = 0;
};

}  // namespace llm::ops::cuda
