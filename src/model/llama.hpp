#pragma once

#include "core/config.hpp"
#include "core/q8_loader.hpp"
#include "core/safetensors.hpp"
#include "core/tensor.hpp"
#include "model/kv_cache.hpp"

#if LLM_CUDA_ENABLED
#include "ops/cuda/arena.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llm {

enum class Backend : std::uint8_t {
  CPU = 0,
  CUDA = 1,
};

enum class Precision : std::uint8_t {
  FP32 = 0,
  FP16 = 1,
  INT8 = 2,
};

// Single contiguous pre-allocated FP32 scratchpad partitioned into 64-byte-aligned
// slices. Eliminates dynamic allocations during the forward pass (NFR-04).
struct CpuActivationArena {
  std::vector<float> storage;
  int max_seq_len = 0;

  float* x = nullptr;         // [max_seq_len, hidden_size]
  float* h = nullptr;         // [max_seq_len, hidden_size]
  float* q = nullptr;         // [max_seq_len, hidden_size]
  float* k = nullptr;         // [max_seq_len, kv_dim]
  float* v = nullptr;         // [max_seq_len, kv_dim]
  float* attn_out = nullptr;  // [max_seq_len, hidden_size]
  float* proj_out = nullptr;  // [max_seq_len, hidden_size]
  float* gate = nullptr;      // [max_seq_len, intermediate_size]
  float* up = nullptr;        // [max_seq_len, intermediate_size]
  float* scores = nullptr;    // [max_seq_len]
  float* logits = nullptr;    // [max_seq_len, vocab_size]

  void allocate(const ModelConfig& cfg, int max_seq);
  std::size_t total_bytes() const { return storage.size() * sizeof(float); }
};

struct ForwardOptions {
  // Compute LM head only for the final token position (returns [vocab_size]
  // instead of [seq_len, vocab_size]).
  bool last_token_only = false;

  // Optional output directory for layer activation dumps matching golden_ref.py:
  // embed.bin, layer_{i}_post_attn.bin, layer_{i}_out.bin, final_norm.bin.
  std::string dump_layers_dir;
};

struct LlamaLayerF32Weights {
  const float* input_layernorm = nullptr;
  const float* q_proj = nullptr;
  const float* k_proj = nullptr;
  const float* v_proj = nullptr;
  const float* o_proj = nullptr;
  const float* post_attention_layernorm = nullptr;
  const float* gate_proj = nullptr;
  const float* up_proj = nullptr;
  const float* down_proj = nullptr;
};

// Standalone Llama-2 / GQA model executing FP32 forward passes on CPU or CUDA.
class LlamaModel {
 public:
  // Loads config.json and model.safetensors from model_dir, pre-allocating
  // the activation arena for sequences up to max_seq_len (0 => config default).
  static LlamaModel load(const std::string& model_dir,
                         int max_seq_len = 0,
                         Backend backend = Backend::CPU,
                         Precision precision = Precision::FP32);

  const ModelConfig& config() const { return config_; }
  Backend backend() const { return backend_; }
  Precision precision() const { return precision_; }
  int max_seq_len() const;
  std::size_t arena_bytes() const;
  std::size_t gpu_weight_bytes() const;
  bool lm_head_quantized() const noexcept;
  std::size_t kv_cache_bytes() const { return kv_cache_.total_bytes(); }
  int cache_pos() const { return kv_cache_.pos(); }
  void reset_cache() noexcept { kv_cache_.reset(); }

  // Optional cuBLAS ablation toggle (CUDA only; disabled by default).
  static void set_use_cublas(bool enabled);
  static bool use_cublas() noexcept;

  // Optional naive 16x16 FP32 matmul toggle (CUDA only; disabled by default).
  static void set_use_naive_matmul(bool enabled);
  static bool use_naive_matmul() noexcept;

  // Toggle fused CUDA decode kernels (enabled by default; disable with --no-fusion for ablation).
  void set_use_fusion(bool enabled) noexcept { use_fusion_ = enabled; }
  bool use_fusion() const noexcept { return use_fusion_; }

  // Toggle sm_75 __dp4a W8A8 decode GEMV when running Precision::INT8 (default: W8A16).
  void set_use_dp4a(bool enabled) noexcept { use_dp4a_ = enabled; }
  bool use_dp4a() const noexcept { return use_dp4a_; }

  // Dispatches one full uncached FP32 forward pass to the configured backend.
  const float* forward(const std::vector<std::int32_t>& tokens,
                       const ForwardOptions& opts = {});

  // Resets the KV cache, runs prefill over prompt tokens [0..P-1], populates
  // the KV cache, advances pos to P, and returns last-token logits [vocab_size].
  const float* prefill(const std::vector<std::int32_t>& tokens);

  // Runs a single-token decode step (T = 1) at the current KV cache position,
  // appends K/V at pos, attends over [0..pos], advances pos by 1, and returns
  // next-token logits [vocab_size]. Zero dynamic allocations.
  const float* decode_step(std::int32_t token_id);

  // Executes one full uncached FP32 forward pass on CPU.
  const float* forward_cpu(const std::vector<std::int32_t>& tokens,
                           const ForwardOptions& opts = {});

  // Executes one full uncached FP32 forward pass on CUDA (returns host buffer).
  const float* forward_cuda(const std::vector<std::int32_t>& tokens,
                            const ForwardOptions& opts = {});

 private:
  const float* resolve_f32_weight(const std::string& name);
  const float* forward_cached_cpu(const std::int32_t* tokens, int seq_len, int pos);
  const float* forward_cached_cuda(const std::int32_t* tokens, int seq_len, int pos);
  const float* forward_cuda_f16(const std::vector<std::int32_t>& tokens,
                                const ForwardOptions& opts);
  const float* forward_cached_cuda_f16(const std::int32_t* tokens, int seq_len, int pos);
  const float* forward_cuda_q8(const std::vector<std::int32_t>& tokens,
                               const ForwardOptions& opts);
  const float* forward_cached_cuda_q8(const std::int32_t* tokens, int seq_len, int pos);

  Backend backend_ = Backend::CPU;
  Precision precision_ = Precision::FP32;
  bool use_fusion_ = true;
  bool use_dp4a_ = false;
  ModelConfig config_;
  SafetensorsFile safetensors_;
  // Materialized FP32 buffers for F16/BF16 or unaligned mmap tensors on CPU.
  std::vector<Tensor> converted_weights_;

  const float* embed_tokens_ = nullptr;
  std::vector<LlamaLayerF32Weights> layers_;
  const float* final_norm_ = nullptr;
  const float* lm_head_ = nullptr;

  CpuActivationArena arena_;
  KVCache kv_cache_;

#if LLM_CUDA_ENABLED
  ops::cuda::GpuLlamaWeights gpu_weights_;
  ops::cuda::GpuActivationArena gpu_arena_;
  ops::cuda::GpuLlamaWeightsF16 gpu_weights_f16_;
  ops::cuda::GpuLlamaWeightsQ8 gpu_weights_q8_;
  ops::cuda::GpuActivationArenaF16 gpu_arena_f16_;
  std::vector<float> host_logits_;
#endif
};

}  // namespace llm
