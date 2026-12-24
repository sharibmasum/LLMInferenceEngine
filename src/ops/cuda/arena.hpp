#pragma once

#include "core/config.hpp"
#include "core/q8_loader.hpp"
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

// -----------------------------------------------------------------------------
// FP16 Weight Slab & Activation Arena (IEEE-754 half bits stored as uint16_t)
// -----------------------------------------------------------------------------

struct GpuLlamaLayerWeightsF16 {
  const std::uint16_t* input_layernorm = nullptr;           // [hidden_size]
  const std::uint16_t* q_proj = nullptr;                    // [hidden_size, hidden_size]
  const std::uint16_t* k_proj = nullptr;                    // [kv_dim, hidden_size]
  const std::uint16_t* v_proj = nullptr;                    // [kv_dim, hidden_size]
  const std::uint16_t* o_proj = nullptr;                    // [hidden_size, hidden_size]
  const std::uint16_t* post_attention_layernorm = nullptr;  // [hidden_size]
  const std::uint16_t* gate_proj = nullptr;                 // [intermediate_size, hidden_size]
  const std::uint16_t* up_proj = nullptr;                   // [intermediate_size, hidden_size]
  const std::uint16_t* down_proj = nullptr;                 // [hidden_size, intermediate_size]
};

// Move-only RAII container holding all FP16 Llama weights in a single
// 256-byte-aligned contiguous CUDA allocation (~2.1 GB for TinyLlama-1.1B).
class GpuLlamaWeightsF16 {
 public:
  GpuLlamaWeightsF16() = default;
  ~GpuLlamaWeightsF16();

  GpuLlamaWeightsF16(const GpuLlamaWeightsF16&) = delete;
  GpuLlamaWeightsF16& operator=(const GpuLlamaWeightsF16&) = delete;

  GpuLlamaWeightsF16(GpuLlamaWeightsF16&& other) noexcept;
  GpuLlamaWeightsF16& operator=(GpuLlamaWeightsF16&& other) noexcept;

  static GpuLlamaWeightsF16 upload_from_safetensors(const ModelConfig& cfg,
                                                    const SafetensorsFile& st);

  void reset() noexcept;
  std::size_t total_bytes() const { return total_bytes_; }
  bool empty() const { return device_blob_ == nullptr; }

  const std::uint16_t* embed_tokens = nullptr;
  std::vector<GpuLlamaLayerWeightsF16> layers;
  const std::uint16_t* final_norm = nullptr;
  const std::uint16_t* lm_head = nullptr;

 private:
  void* device_blob_ = nullptr;
  std::size_t total_bytes_ = 0;
};

// Single pre-allocated contiguous GPU scratchpad holding FP16 activations
// alongside FP32 attention score scratch and FP32 output logits.
class GpuActivationArenaF16 {
 public:
  GpuActivationArenaF16() = default;
  ~GpuActivationArenaF16();

  GpuActivationArenaF16(const GpuActivationArenaF16&) = delete;
  GpuActivationArenaF16& operator=(const GpuActivationArenaF16&) = delete;

  GpuActivationArenaF16(GpuActivationArenaF16&& other) noexcept;
  GpuActivationArenaF16& operator=(GpuActivationArenaF16&& other) noexcept;

  void allocate(const ModelConfig& cfg, int max_seq);
  void reset() noexcept;

  int max_seq_len() const { return max_seq_len_; }
  std::size_t total_bytes() const { return total_bytes_; }
  bool empty() const { return device_blob_ == nullptr; }

  void upload_tokens(const std::int32_t* host_tokens, int seq_len);
  void copy_to_host(const float* d_src, float* h_dst, std::size_t count) const;
  void copy_f16_to_host(const std::uint16_t* d_src,
                        std::uint16_t* h_dst,
                        std::size_t count) const;
  void synchronize() const;

  std::int32_t* d_tokens = nullptr;   // [max_seq_len]
  std::uint16_t* x = nullptr;         // [max_seq_len, hidden_size]
  std::uint16_t* h = nullptr;         // [max_seq_len, hidden_size]
  std::uint16_t* q = nullptr;         // [max_seq_len, hidden_size]
  std::uint16_t* k = nullptr;         // [max_seq_len, kv_dim]
  std::uint16_t* v = nullptr;         // [max_seq_len, kv_dim]
  float* attn_scores = nullptr;       // [max_seq_len, num_attention_heads, max_seq_len] (FP32)
  std::uint16_t* attn_out = nullptr;  // [max_seq_len, hidden_size]
  std::uint16_t* proj_out = nullptr;  // [max_seq_len, hidden_size]
  std::uint16_t* gate = nullptr;      // [max_seq_len, intermediate_size]
  std::uint16_t* up = nullptr;        // [max_seq_len, intermediate_size]
  float* logits = nullptr;            // [max_seq_len, vocab_size] (FP32)
  std::int8_t* x_q = nullptr;         // [max(hidden_size, intermediate_size)] (W8A8 dp4a scratch)
  float* x_scale = nullptr;           // [1] (W8A8 dp4a row scale scratch)

 private:
  void clear_pointers() noexcept;

  void* device_blob_ = nullptr;
  std::size_t total_bytes_ = 0;
  int max_seq_len_ = 0;
};

// -----------------------------------------------------------------------------
// Per-Row INT8 (Q8_0_ROW) Weight Slab (linear weights in INT8 + FP32 scales,
// embeddings/norms/default lm_head in FP16)
// -----------------------------------------------------------------------------

struct GpuQ8LinearWeight {
  const std::int8_t* data = nullptr;
  const float* scales = nullptr;
};

struct GpuLlamaLayerWeightsQ8 {
  const std::uint16_t* input_layernorm = nullptr;           // [hidden_size] (FP16)
  GpuQ8LinearWeight q_proj;                                 // [hidden_size, hidden_size]
  GpuQ8LinearWeight k_proj;                                 // [kv_dim, hidden_size]
  GpuQ8LinearWeight v_proj;                                 // [kv_dim, hidden_size]
  GpuQ8LinearWeight o_proj;                                 // [hidden_size, hidden_size]
  const std::uint16_t* post_attention_layernorm = nullptr;  // [hidden_size] (FP16)
  GpuQ8LinearWeight gate_proj;                              // [intermediate_size, hidden_size]
  GpuQ8LinearWeight up_proj;                                // [intermediate_size, hidden_size]
  GpuQ8LinearWeight down_proj;                              // [hidden_size, intermediate_size]
};

// Move-only RAII container holding all Q8_0_ROW + FP16 Llama weights in a single
// 256-byte-aligned contiguous CUDA allocation (~1.1-1.2 GB for TinyLlama-1.1B).
class GpuLlamaWeightsQ8 {
 public:
  GpuLlamaWeightsQ8() = default;
  ~GpuLlamaWeightsQ8();

  GpuLlamaWeightsQ8(const GpuLlamaWeightsQ8&) = delete;
  GpuLlamaWeightsQ8& operator=(const GpuLlamaWeightsQ8&) = delete;

  GpuLlamaWeightsQ8(GpuLlamaWeightsQ8&& other) noexcept;
  GpuLlamaWeightsQ8& operator=(GpuLlamaWeightsQ8&& other) noexcept;

  static GpuLlamaWeightsQ8 upload_from_q8(const Q8File& q8);

  void reset() noexcept;
  std::size_t total_bytes() const { return total_bytes_; }
  bool empty() const { return device_blob_ == nullptr; }
  bool lm_head_quantized() const { return lm_head_quantized_; }

  const std::uint16_t* embed_tokens = nullptr;
  std::vector<GpuLlamaLayerWeightsQ8> layers;
  const std::uint16_t* final_norm = nullptr;
  const std::uint16_t* lm_head_f16 = nullptr;
  GpuQ8LinearWeight lm_head_q8;

 private:
  bool lm_head_quantized_ = false;
  void* device_blob_ = nullptr;
  std::size_t total_bytes_ = 0;
};

}  // namespace llm::ops::cuda
