#include "ops/cuda/arena.hpp"
#include "ops/cuda/cuda_utils.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llm::ops::cuda {

namespace {

std::size_t align_up_bytes(std::size_t nbytes) {
  return ((nbytes + kGpuArenaAlignmentBytes - 1) / kGpuArenaAlignmentBytes) *
         kGpuArenaAlignmentBytes;
}

}  // namespace

// -----------------------------------------------------------------------------
// GpuLlamaWeights
// -----------------------------------------------------------------------------

GpuLlamaWeights::~GpuLlamaWeights() {
  reset();
}

GpuLlamaWeights::GpuLlamaWeights(GpuLlamaWeights&& other) noexcept
    : embed_tokens(std::exchange(other.embed_tokens, nullptr)),
      layers(std::move(other.layers)),
      final_norm(std::exchange(other.final_norm, nullptr)),
      lm_head(std::exchange(other.lm_head, nullptr)),
      device_blob_(std::exchange(other.device_blob_, nullptr)),
      total_bytes_(std::exchange(other.total_bytes_, 0)) {}

GpuLlamaWeights& GpuLlamaWeights::operator=(GpuLlamaWeights&& other) noexcept {
  if (this != &other) {
    reset();
    embed_tokens = std::exchange(other.embed_tokens, nullptr);
    layers = std::move(other.layers);
    final_norm = std::exchange(other.final_norm, nullptr);
    lm_head = std::exchange(other.lm_head, nullptr);
    device_blob_ = std::exchange(other.device_blob_, nullptr);
    total_bytes_ = std::exchange(other.total_bytes_, 0);
  }
  return *this;
}

void GpuLlamaWeights::reset() noexcept {
  if (device_blob_ != nullptr) {
    cudaFree(device_blob_);
    device_blob_ = nullptr;
  }
  total_bytes_ = 0;
  embed_tokens = nullptr;
  layers.clear();
  final_norm = nullptr;
  lm_head = nullptr;
}

GpuLlamaWeights GpuLlamaWeights::upload_from_safetensors(const ModelConfig& cfg,
                                                         const SafetensorsFile& st) {
  // Validate full Llama tensor inventory and shapes upfront.
  (void)st.extract_llama_weights(cfg);

  struct UploadSlot {
    std::string name;
    const float** dst_ptr;
    std::size_t numel;
    std::size_t offset;
  };

  GpuLlamaWeights weights;
  const int n_layers = cfg.num_hidden_layers;
  weights.layers.resize(static_cast<std::size_t>(n_layers));

  std::vector<UploadSlot> slots;
  slots.reserve(static_cast<std::size_t>(3 + 9 * n_layers));

  auto add_slot = [&](const std::string& name, const float** dst_ptr) {
    const TensorView view = st.tensor_view(name);
    slots.push_back(UploadSlot{name, dst_ptr, view.numel(), 0});
  };

  add_slot("model.embed_tokens.weight", &weights.embed_tokens);
  for (int i = 0; i < n_layers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".";
    auto& lw = weights.layers[static_cast<std::size_t>(i)];
    add_slot(prefix + "input_layernorm.weight", &lw.input_layernorm);
    add_slot(prefix + "self_attn.q_proj.weight", &lw.q_proj);
    add_slot(prefix + "self_attn.k_proj.weight", &lw.k_proj);
    add_slot(prefix + "self_attn.v_proj.weight", &lw.v_proj);
    add_slot(prefix + "self_attn.o_proj.weight", &lw.o_proj);
    add_slot(prefix + "post_attention_layernorm.weight", &lw.post_attention_layernorm);
    add_slot(prefix + "mlp.gate_proj.weight", &lw.gate_proj);
    add_slot(prefix + "mlp.up_proj.weight", &lw.up_proj);
    add_slot(prefix + "mlp.down_proj.weight", &lw.down_proj);
  }
  add_slot("model.norm.weight", &weights.final_norm);

  const bool has_separate_lm_head = st.contains("lm_head.weight");
  if (has_separate_lm_head) {
    add_slot("lm_head.weight", &weights.lm_head);
  }

  std::size_t cursor = 0;
  for (auto& slot : slots) {
    slot.offset = cursor;
    cursor = align_up_bytes(cursor + slot.numel * sizeof(float));
  }

  CUDA_CHECK(cudaMalloc(&weights.device_blob_, cursor));
  weights.total_bytes_ = cursor;

  auto* base = static_cast<std::uint8_t*>(weights.device_blob_);
  std::vector<float> staging;

  for (const auto& slot : slots) {
    const TensorView view = st.tensor_view(slot.name);
    void* dst = base + slot.offset;
    const std::size_t nbytes = slot.numel * sizeof(float);

    if (view.dtype() == DType::F32) {
      CUDA_CHECK(cudaMemcpy(dst, view.data(), nbytes, cudaMemcpyHostToDevice));
    } else {
      staging.resize(slot.numel);
      st.copy_to_f32(slot.name, staging.data(), slot.numel);
      CUDA_CHECK(cudaMemcpy(dst, staging.data(), nbytes, cudaMemcpyHostToDevice));
    }
    *(slot.dst_ptr) = static_cast<const float*>(dst);
  }

  if (!has_separate_lm_head) {
    weights.lm_head = weights.embed_tokens;
  }

  return weights;
}

// -----------------------------------------------------------------------------
// GpuActivationArena
// -----------------------------------------------------------------------------

GpuActivationArena::~GpuActivationArena() {
  reset();
}

GpuActivationArena::GpuActivationArena(GpuActivationArena&& other) noexcept
    : d_tokens(std::exchange(other.d_tokens, nullptr)),
      x(std::exchange(other.x, nullptr)),
      h(std::exchange(other.h, nullptr)),
      q(std::exchange(other.q, nullptr)),
      k(std::exchange(other.k, nullptr)),
      v(std::exchange(other.v, nullptr)),
      attn_scores(std::exchange(other.attn_scores, nullptr)),
      attn_out(std::exchange(other.attn_out, nullptr)),
      proj_out(std::exchange(other.proj_out, nullptr)),
      gate(std::exchange(other.gate, nullptr)),
      up(std::exchange(other.up, nullptr)),
      logits(std::exchange(other.logits, nullptr)),
      x_q(std::exchange(other.x_q, nullptr)),
      x_scale(std::exchange(other.x_scale, nullptr)),
      device_blob_(std::exchange(other.device_blob_, nullptr)),
      total_bytes_(std::exchange(other.total_bytes_, 0)),
      max_seq_len_(std::exchange(other.max_seq_len_, 0)) {}

GpuActivationArena& GpuActivationArena::operator=(GpuActivationArena&& other) noexcept {
  if (this != &other) {
    reset();
    d_tokens = std::exchange(other.d_tokens, nullptr);
    x = std::exchange(other.x, nullptr);
    h = std::exchange(other.h, nullptr);
    q = std::exchange(other.q, nullptr);
    k = std::exchange(other.k, nullptr);
    v = std::exchange(other.v, nullptr);
    attn_scores = std::exchange(other.attn_scores, nullptr);
    attn_out = std::exchange(other.attn_out, nullptr);
    proj_out = std::exchange(other.proj_out, nullptr);
    gate = std::exchange(other.gate, nullptr);
    up = std::exchange(other.up, nullptr);
    logits = std::exchange(other.logits, nullptr);
    x_q = std::exchange(other.x_q, nullptr);
    x_scale = std::exchange(other.x_scale, nullptr);
    device_blob_ = std::exchange(other.device_blob_, nullptr);
    total_bytes_ = std::exchange(other.total_bytes_, 0);
    max_seq_len_ = std::exchange(other.max_seq_len_, 0);
  }
  return *this;
}

void GpuActivationArena::clear_pointers() noexcept {
  d_tokens = nullptr;
  x = nullptr;
  h = nullptr;
  q = nullptr;
  k = nullptr;
  v = nullptr;
  attn_scores = nullptr;
  attn_out = nullptr;
  proj_out = nullptr;
  gate = nullptr;
  up = nullptr;
  logits = nullptr;
  x_q = nullptr;
  x_scale = nullptr;
}

void GpuActivationArena::reset() noexcept {
  if (device_blob_ != nullptr) {
    cudaFree(device_blob_);
    device_blob_ = nullptr;
  }
  total_bytes_ = 0;
  max_seq_len_ = 0;
  clear_pointers();
}

void GpuActivationArena::allocate(const ModelConfig& cfg, int max_seq) {
  cfg.validate();
  if (max_seq <= 0 || max_seq > cfg.max_position_embeddings) {
    throw std::invalid_argument("GpuActivationArena: invalid max_seq_len");
  }
  reset();

  const std::size_t T = static_cast<std::size_t>(max_seq);
  const std::size_t H = static_cast<std::size_t>(cfg.hidden_size);
  const std::size_t KV = static_cast<std::size_t>(cfg.kv_dim());
  const std::size_t I = static_cast<std::size_t>(cfg.intermediate_size);
  const std::size_t V = static_cast<std::size_t>(cfg.vocab_size);
  const std::size_t NH = static_cast<std::size_t>(cfg.num_attention_heads);

  std::size_t cursor = 0;
  auto reserve = [&](std::size_t bytes) -> std::size_t {
    const std::size_t off = cursor;
    cursor = align_up_bytes(cursor + bytes);
    return off;
  };

  const std::size_t off_tokens = reserve(T * sizeof(std::int32_t));
  const std::size_t off_x = reserve(T * H * sizeof(float));
  const std::size_t off_h = reserve(T * H * sizeof(float));
  const std::size_t off_q = reserve(T * H * sizeof(float));
  const std::size_t off_k = reserve(T * KV * sizeof(float));
  const std::size_t off_v = reserve(T * KV * sizeof(float));
  const std::size_t off_scores = reserve(T * NH * T * sizeof(float));
  const std::size_t off_attn = reserve(T * H * sizeof(float));
  const std::size_t off_proj = reserve(T * H * sizeof(float));
  const std::size_t off_gate = reserve(T * I * sizeof(float));
  const std::size_t off_up = reserve(T * I * sizeof(float));
  const std::size_t off_logits = reserve(T * V * sizeof(float));

  CUDA_CHECK(cudaMalloc(&device_blob_, cursor));
  CUDA_CHECK(cudaMemset(device_blob_, 0, cursor));
  total_bytes_ = cursor;
  max_seq_len_ = max_seq;

  auto* base = static_cast<std::uint8_t*>(device_blob_);
  d_tokens = reinterpret_cast<std::int32_t*>(base + off_tokens);
  x = reinterpret_cast<float*>(base + off_x);
  h = reinterpret_cast<float*>(base + off_h);
  q = reinterpret_cast<float*>(base + off_q);
  k = reinterpret_cast<float*>(base + off_k);
  v = reinterpret_cast<float*>(base + off_v);
  attn_scores = reinterpret_cast<float*>(base + off_scores);
  attn_out = reinterpret_cast<float*>(base + off_attn);
  proj_out = reinterpret_cast<float*>(base + off_proj);
  gate = reinterpret_cast<float*>(base + off_gate);
  up = reinterpret_cast<float*>(base + off_up);
  logits = reinterpret_cast<float*>(base + off_logits);
}

void GpuActivationArena::upload_tokens(const std::int32_t* host_tokens, int seq_len) {
  if (seq_len <= 0 || seq_len > max_seq_len_) {
    throw std::invalid_argument("GpuActivationArena::upload_tokens: invalid seq_len");
  }
  CUDA_CHECK(cudaMemcpy(d_tokens,
                        host_tokens,
                        static_cast<std::size_t>(seq_len) * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice));
}

void GpuActivationArena::copy_to_host(const float* d_src,
                                      float* h_dst,
                                      std::size_t count) const {
  if (count > 0) {
    CUDA_CHECK(cudaMemcpy(
        h_dst, d_src, count * sizeof(float), cudaMemcpyDeviceToHost));
  }
}

void GpuActivationArena::synchronize() const {
  CUDA_CHECK(cudaDeviceSynchronize());
}

// -----------------------------------------------------------------------------
// GpuLlamaWeightsF16
// -----------------------------------------------------------------------------

GpuLlamaWeightsF16::~GpuLlamaWeightsF16() {
  reset();
}

GpuLlamaWeightsF16::GpuLlamaWeightsF16(GpuLlamaWeightsF16&& other) noexcept
    : embed_tokens(std::exchange(other.embed_tokens, nullptr)),
      layers(std::move(other.layers)),
      final_norm(std::exchange(other.final_norm, nullptr)),
      lm_head(std::exchange(other.lm_head, nullptr)),
      device_blob_(std::exchange(other.device_blob_, nullptr)),
      total_bytes_(std::exchange(other.total_bytes_, 0)) {}

GpuLlamaWeightsF16& GpuLlamaWeightsF16::operator=(GpuLlamaWeightsF16&& other) noexcept {
  if (this != &other) {
    reset();
    embed_tokens = std::exchange(other.embed_tokens, nullptr);
    layers = std::move(other.layers);
    final_norm = std::exchange(other.final_norm, nullptr);
    lm_head = std::exchange(other.lm_head, nullptr);
    device_blob_ = std::exchange(other.device_blob_, nullptr);
    total_bytes_ = std::exchange(other.total_bytes_, 0);
  }
  return *this;
}

void GpuLlamaWeightsF16::reset() noexcept {
  if (device_blob_ != nullptr) {
    cudaFree(device_blob_);
    device_blob_ = nullptr;
  }
  total_bytes_ = 0;
  embed_tokens = nullptr;
  layers.clear();
  final_norm = nullptr;
  lm_head = nullptr;
}

GpuLlamaWeightsF16 GpuLlamaWeightsF16::upload_from_safetensors(
    const ModelConfig& cfg, const SafetensorsFile& st) {
  (void)st.extract_llama_weights(cfg);

  struct UploadSlot {
    std::string name;
    const std::uint16_t** dst_ptr;
    std::size_t numel;
    std::size_t offset;
  };

  GpuLlamaWeightsF16 weights;
  const int n_layers = cfg.num_hidden_layers;
  weights.layers.resize(static_cast<std::size_t>(n_layers));

  std::vector<UploadSlot> slots;
  slots.reserve(static_cast<std::size_t>(3 + 9 * n_layers));

  auto add_slot = [&](const std::string& name, const std::uint16_t** dst_ptr) {
    const TensorView view = st.tensor_view(name);
    slots.push_back(UploadSlot{name, dst_ptr, view.numel(), 0});
  };

  add_slot("model.embed_tokens.weight", &weights.embed_tokens);
  for (int i = 0; i < n_layers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".";
    auto& lw = weights.layers[static_cast<std::size_t>(i)];
    add_slot(prefix + "input_layernorm.weight", &lw.input_layernorm);
    add_slot(prefix + "self_attn.q_proj.weight", &lw.q_proj);
    add_slot(prefix + "self_attn.k_proj.weight", &lw.k_proj);
    add_slot(prefix + "self_attn.v_proj.weight", &lw.v_proj);
    add_slot(prefix + "self_attn.o_proj.weight", &lw.o_proj);
    add_slot(prefix + "post_attention_layernorm.weight", &lw.post_attention_layernorm);
    add_slot(prefix + "mlp.gate_proj.weight", &lw.gate_proj);
    add_slot(prefix + "mlp.up_proj.weight", &lw.up_proj);
    add_slot(prefix + "mlp.down_proj.weight", &lw.down_proj);
  }
  add_slot("model.norm.weight", &weights.final_norm);

  const bool has_separate_lm_head = st.contains("lm_head.weight");
  if (has_separate_lm_head) {
    add_slot("lm_head.weight", &weights.lm_head);
  }

  std::size_t cursor = 0;
  for (auto& slot : slots) {
    slot.offset = cursor;
    cursor = align_up_bytes(cursor + slot.numel * sizeof(std::uint16_t));
  }

  CUDA_CHECK(cudaMalloc(&weights.device_blob_, cursor));
  weights.total_bytes_ = cursor;

  auto* base = static_cast<std::uint8_t*>(weights.device_blob_);
  std::vector<std::uint16_t> staging;

  for (const auto& slot : slots) {
    const TensorView view = st.tensor_view(slot.name);
    void* dst = base + slot.offset;
    const std::size_t nbytes = slot.numel * sizeof(std::uint16_t);

    if (view.dtype() == DType::F16) {
      CUDA_CHECK(cudaMemcpy(dst, view.data(), nbytes, cudaMemcpyHostToDevice));
    } else {
      staging.resize(slot.numel);
      st.copy_to_f16(slot.name, staging.data(), slot.numel);
      CUDA_CHECK(cudaMemcpy(dst, staging.data(), nbytes, cudaMemcpyHostToDevice));
    }
    *(slot.dst_ptr) = static_cast<const std::uint16_t*>(dst);
  }

  if (!has_separate_lm_head) {
    weights.lm_head = weights.embed_tokens;
  }

  return weights;
}

// -----------------------------------------------------------------------------
// GpuActivationArenaF16
// -----------------------------------------------------------------------------

GpuActivationArenaF16::~GpuActivationArenaF16() {
  reset();
}

GpuActivationArenaF16::GpuActivationArenaF16(GpuActivationArenaF16&& other) noexcept
    : d_tokens(std::exchange(other.d_tokens, nullptr)),
      x(std::exchange(other.x, nullptr)),
      h(std::exchange(other.h, nullptr)),
      q(std::exchange(other.q, nullptr)),
      k(std::exchange(other.k, nullptr)),
      v(std::exchange(other.v, nullptr)),
      attn_scores(std::exchange(other.attn_scores, nullptr)),
      attn_out(std::exchange(other.attn_out, nullptr)),
      proj_out(std::exchange(other.proj_out, nullptr)),
      gate(std::exchange(other.gate, nullptr)),
      up(std::exchange(other.up, nullptr)),
      logits(std::exchange(other.logits, nullptr)),
      x_q(std::exchange(other.x_q, nullptr)),
      x_scale(std::exchange(other.x_scale, nullptr)),
      device_blob_(std::exchange(other.device_blob_, nullptr)),
      total_bytes_(std::exchange(other.total_bytes_, 0)),
      max_seq_len_(std::exchange(other.max_seq_len_, 0)) {}

GpuActivationArenaF16& GpuActivationArenaF16::operator=(
    GpuActivationArenaF16&& other) noexcept {
  if (this != &other) {
    reset();
    d_tokens = std::exchange(other.d_tokens, nullptr);
    x = std::exchange(other.x, nullptr);
    h = std::exchange(other.h, nullptr);
    q = std::exchange(other.q, nullptr);
    k = std::exchange(other.k, nullptr);
    v = std::exchange(other.v, nullptr);
    attn_scores = std::exchange(other.attn_scores, nullptr);
    attn_out = std::exchange(other.attn_out, nullptr);
    proj_out = std::exchange(other.proj_out, nullptr);
    gate = std::exchange(other.gate, nullptr);
    up = std::exchange(other.up, nullptr);
    logits = std::exchange(other.logits, nullptr);
    x_q = std::exchange(other.x_q, nullptr);
    x_scale = std::exchange(other.x_scale, nullptr);
    device_blob_ = std::exchange(other.device_blob_, nullptr);
    total_bytes_ = std::exchange(other.total_bytes_, 0);
    max_seq_len_ = std::exchange(other.max_seq_len_, 0);
  }
  return *this;
}

void GpuActivationArenaF16::clear_pointers() noexcept {
  d_tokens = nullptr;
  x = nullptr;
  h = nullptr;
  q = nullptr;
  k = nullptr;
  v = nullptr;
  attn_scores = nullptr;
  attn_out = nullptr;
  proj_out = nullptr;
  gate = nullptr;
  up = nullptr;
  logits = nullptr;
  x_q = nullptr;
  x_scale = nullptr;
}

void GpuActivationArenaF16::reset() noexcept {
  if (device_blob_ != nullptr) {
    cudaFree(device_blob_);
    device_blob_ = nullptr;
  }
  total_bytes_ = 0;
  max_seq_len_ = 0;
  clear_pointers();
}

void GpuActivationArenaF16::allocate(const ModelConfig& cfg, int max_seq) {
  cfg.validate();
  if (max_seq <= 0 || max_seq > cfg.max_position_embeddings) {
    throw std::invalid_argument("GpuActivationArenaF16: invalid max_seq_len");
  }
  reset();

  const std::size_t T = static_cast<std::size_t>(max_seq);
  const std::size_t H = static_cast<std::size_t>(cfg.hidden_size);
  const std::size_t KV = static_cast<std::size_t>(cfg.kv_dim());
  const std::size_t I = static_cast<std::size_t>(cfg.intermediate_size);
  const std::size_t V = static_cast<std::size_t>(cfg.vocab_size);
  const std::size_t NH = static_cast<std::size_t>(cfg.num_attention_heads);

  std::size_t cursor = 0;
  auto reserve = [&](std::size_t bytes) -> std::size_t {
    const std::size_t off = cursor;
    cursor = align_up_bytes(cursor + bytes);
    return off;
  };

  const std::size_t off_tokens = reserve(T * sizeof(std::int32_t));
  const std::size_t off_x = reserve(T * H * sizeof(std::uint16_t));
  const std::size_t off_h = reserve(T * H * sizeof(std::uint16_t));
  const std::size_t off_q = reserve(T * H * sizeof(std::uint16_t));
  const std::size_t off_k = reserve(T * KV * sizeof(std::uint16_t));
  const std::size_t off_v = reserve(T * KV * sizeof(std::uint16_t));
  const std::size_t off_scores = reserve(T * NH * T * sizeof(float));
  const std::size_t off_attn = reserve(T * H * sizeof(std::uint16_t));
  const std::size_t off_proj = reserve(T * H * sizeof(std::uint16_t));
  const std::size_t off_gate = reserve(T * I * sizeof(std::uint16_t));
  const std::size_t off_up = reserve(T * I * sizeof(std::uint16_t));
  const std::size_t off_logits = reserve(T * V * sizeof(float));
  const std::size_t max_k = (H > I) ? H : I;
  const std::size_t off_x_q = reserve(max_k * sizeof(std::int8_t));
  const std::size_t off_x_scale = reserve(sizeof(float));

  CUDA_CHECK(cudaMalloc(&device_blob_, cursor));
  CUDA_CHECK(cudaMemset(device_blob_, 0, cursor));
  total_bytes_ = cursor;
  max_seq_len_ = max_seq;

  auto* base = static_cast<std::uint8_t*>(device_blob_);
  d_tokens = reinterpret_cast<std::int32_t*>(base + off_tokens);
  x = reinterpret_cast<std::uint16_t*>(base + off_x);
  h = reinterpret_cast<std::uint16_t*>(base + off_h);
  q = reinterpret_cast<std::uint16_t*>(base + off_q);
  k = reinterpret_cast<std::uint16_t*>(base + off_k);
  v = reinterpret_cast<std::uint16_t*>(base + off_v);
  attn_scores = reinterpret_cast<float*>(base + off_scores);
  attn_out = reinterpret_cast<std::uint16_t*>(base + off_attn);
  proj_out = reinterpret_cast<std::uint16_t*>(base + off_proj);
  gate = reinterpret_cast<std::uint16_t*>(base + off_gate);
  up = reinterpret_cast<std::uint16_t*>(base + off_up);
  logits = reinterpret_cast<float*>(base + off_logits);
  x_q = reinterpret_cast<std::int8_t*>(base + off_x_q);
  x_scale = reinterpret_cast<float*>(base + off_x_scale);
}

void GpuActivationArenaF16::upload_tokens(const std::int32_t* host_tokens, int seq_len) {
  if (seq_len <= 0 || seq_len > max_seq_len_) {
    throw std::invalid_argument("GpuActivationArenaF16::upload_tokens: invalid seq_len");
  }
  CUDA_CHECK(cudaMemcpy(d_tokens,
                        host_tokens,
                        static_cast<std::size_t>(seq_len) * sizeof(std::int32_t),
                        cudaMemcpyHostToDevice));
}

void GpuActivationArenaF16::copy_to_host(const float* d_src,
                                         float* h_dst,
                                         std::size_t count) const {
  if (count > 0) {
    CUDA_CHECK(cudaMemcpy(
        h_dst, d_src, count * sizeof(float), cudaMemcpyDeviceToHost));
  }
}

void GpuActivationArenaF16::copy_f16_to_host(const std::uint16_t* d_src,
                                             std::uint16_t* h_dst,
                                             std::size_t count) const {
  if (count > 0) {
    CUDA_CHECK(cudaMemcpy(
        h_dst, d_src, count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
  }
}

void GpuActivationArenaF16::synchronize() const {
  CUDA_CHECK(cudaDeviceSynchronize());
}

// -----------------------------------------------------------------------------
// GpuLlamaWeightsQ8
// -----------------------------------------------------------------------------

GpuLlamaWeightsQ8::~GpuLlamaWeightsQ8() {
  reset();
}

GpuLlamaWeightsQ8::GpuLlamaWeightsQ8(GpuLlamaWeightsQ8&& other) noexcept
    : embed_tokens(std::exchange(other.embed_tokens, nullptr)),
      layers(std::move(other.layers)),
      final_norm(std::exchange(other.final_norm, nullptr)),
      lm_head_f16(std::exchange(other.lm_head_f16, nullptr)),
      lm_head_q8(std::exchange(other.lm_head_q8, GpuQ8LinearWeight{})),
      lm_head_quantized_(std::exchange(other.lm_head_quantized_, false)),
      device_blob_(std::exchange(other.device_blob_, nullptr)),
      total_bytes_(std::exchange(other.total_bytes_, 0)) {}

GpuLlamaWeightsQ8& GpuLlamaWeightsQ8::operator=(GpuLlamaWeightsQ8&& other) noexcept {
  if (this != &other) {
    reset();
    embed_tokens = std::exchange(other.embed_tokens, nullptr);
    layers = std::move(other.layers);
    final_norm = std::exchange(other.final_norm, nullptr);
    lm_head_f16 = std::exchange(other.lm_head_f16, nullptr);
    lm_head_q8 = std::exchange(other.lm_head_q8, GpuQ8LinearWeight{});
    lm_head_quantized_ = std::exchange(other.lm_head_quantized_, false);
    device_blob_ = std::exchange(other.device_blob_, nullptr);
    total_bytes_ = std::exchange(other.total_bytes_, 0);
  }
  return *this;
}

void GpuLlamaWeightsQ8::reset() noexcept {
  if (device_blob_ != nullptr) {
    cudaFree(device_blob_);
    device_blob_ = nullptr;
  }
  total_bytes_ = 0;
  lm_head_quantized_ = false;
  embed_tokens = nullptr;
  layers.clear();
  final_norm = nullptr;
  lm_head_f16 = nullptr;
  lm_head_q8 = GpuQ8LinearWeight{};
}

GpuLlamaWeightsQ8 GpuLlamaWeightsQ8::upload_from_q8(const Q8File& q8) {
  (void)q8.extract_llama_weights();
  const ModelConfig& cfg = q8.config();

  GpuLlamaWeightsQ8 weights;
  const int n_layers = cfg.num_hidden_layers;
  weights.layers.resize(static_cast<std::size_t>(n_layers));

  struct F16Slot {
    std::string name;
    const std::uint16_t** dst_ptr;
    std::size_t numel;
    std::size_t offset;
  };
  struct Q8Slot {
    std::string name;
    GpuQ8LinearWeight* dst;
    std::size_t data_bytes;
    std::size_t scale_bytes;
    std::size_t data_offset;
    std::size_t scale_offset;
  };

  std::vector<F16Slot> f16_slots;
  std::vector<Q8Slot> q8_slots;
  f16_slots.reserve(static_cast<std::size_t>(3 + 2 * n_layers));
  q8_slots.reserve(static_cast<std::size_t>(1 + 7 * n_layers));

  auto add_f16 = [&](const std::string& name, const std::uint16_t** dst_ptr) {
    const Q8TensorView v = q8.tensor_view(name);
    f16_slots.push_back(F16Slot{name, dst_ptr, v.numel(), 0});
  };
  auto add_q8 = [&](const std::string& name, GpuQ8LinearWeight* dst) {
    const Q8TensorView v = q8.tensor_view(name);
    q8_slots.push_back(Q8Slot{name, dst, v.data_bytes, v.scale_bytes, 0, 0});
  };

  add_f16("model.embed_tokens.weight", &weights.embed_tokens);
  for (int i = 0; i < n_layers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".";
    auto& lw = weights.layers[static_cast<std::size_t>(i)];
    add_f16(prefix + "input_layernorm.weight", &lw.input_layernorm);
    add_q8(prefix + "self_attn.q_proj.weight", &lw.q_proj);
    add_q8(prefix + "self_attn.k_proj.weight", &lw.k_proj);
    add_q8(prefix + "self_attn.v_proj.weight", &lw.v_proj);
    add_q8(prefix + "self_attn.o_proj.weight", &lw.o_proj);
    add_f16(prefix + "post_attention_layernorm.weight", &lw.post_attention_layernorm);
    add_q8(prefix + "mlp.gate_proj.weight", &lw.gate_proj);
    add_q8(prefix + "mlp.up_proj.weight", &lw.up_proj);
    add_q8(prefix + "mlp.down_proj.weight", &lw.down_proj);
  }
  add_f16("model.norm.weight", &weights.final_norm);

  const bool has_separate_lm_head = q8.contains("lm_head.weight");
  if (has_separate_lm_head) {
    const Q8TensorView lm = q8.tensor_view("lm_head.weight");
    if (lm.dtype == Q8DType::Q8_0_ROW) {
      weights.lm_head_quantized_ = true;
      add_q8("lm_head.weight", &weights.lm_head_q8);
    } else {
      weights.lm_head_quantized_ = false;
      add_f16("lm_head.weight", &weights.lm_head_f16);
    }
  } else {
    weights.lm_head_quantized_ = false;
  }

  std::size_t cursor = 0;
  for (auto& s : f16_slots) {
    s.offset = cursor;
    cursor = align_up_bytes(cursor + s.numel * sizeof(std::uint16_t));
  }
  for (auto& s : q8_slots) {
    s.data_offset = cursor;
    cursor = align_up_bytes(cursor + s.data_bytes);
    s.scale_offset = cursor;
    cursor = align_up_bytes(cursor + s.scale_bytes);
  }

  CUDA_CHECK(cudaMalloc(&weights.device_blob_, cursor));
  weights.total_bytes_ = cursor;

  auto* base = static_cast<std::uint8_t*>(weights.device_blob_);
  std::vector<std::uint16_t> staging;

  for (const auto& s : f16_slots) {
    const Q8TensorView view = q8.tensor_view(s.name);
    void* dst = base + s.offset;
    const std::size_t nbytes = s.numel * sizeof(std::uint16_t);
    if (view.dtype == Q8DType::F16) {
      CUDA_CHECK(cudaMemcpy(dst, view.data, nbytes, cudaMemcpyHostToDevice));
    } else {
      staging.resize(s.numel);
      q8.copy_unquantized_to_f16(s.name, staging.data(), s.numel);
      CUDA_CHECK(cudaMemcpy(dst, staging.data(), nbytes, cudaMemcpyHostToDevice));
    }
    *(s.dst_ptr) = static_cast<const std::uint16_t*>(dst);
  }

  for (const auto& s : q8_slots) {
    const Q8TensorView view = q8.tensor_view(s.name);
    void* dst_data = base + s.data_offset;
    void* dst_scales = base + s.scale_offset;
    CUDA_CHECK(cudaMemcpy(dst_data, view.data, s.data_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dst_scales, view.scales, s.scale_bytes, cudaMemcpyHostToDevice));
    s.dst->data = static_cast<const std::int8_t*>(dst_data);
    s.dst->scales = static_cast<const float*>(dst_scales);
  }

  if (!has_separate_lm_head) {
    weights.lm_head_f16 = weights.embed_tokens;
  }

  return weights;
}

}  // namespace llm::ops::cuda
