#include "model/kv_cache.hpp"

#if LLM_CUDA_ENABLED
#include "ops/cuda/kv_cache.cuh"
#endif

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace llm {

KVCache::~KVCache() {
  release();
}

KVCache::KVCache(KVCache&& other) noexcept
    : device_(other.device_),
      n_layers_(std::exchange(other.n_layers_, 0)),
      max_seq_len_(std::exchange(other.max_seq_len_, 0)),
      n_kv_heads_(std::exchange(other.n_kv_heads_, 0)),
      head_dim_(std::exchange(other.head_dim_, 0)),
      pos_(std::exchange(other.pos_, 0)),
      total_floats_(std::exchange(other.total_floats_, 0)),
      host_storage_(std::move(other.host_storage_)),
      data_(std::exchange(other.data_, nullptr)) {}

KVCache& KVCache::operator=(KVCache&& other) noexcept {
  if (this != &other) {
    release();
    device_ = other.device_;
    n_layers_ = std::exchange(other.n_layers_, 0);
    max_seq_len_ = std::exchange(other.max_seq_len_, 0);
    n_kv_heads_ = std::exchange(other.n_kv_heads_, 0);
    head_dim_ = std::exchange(other.head_dim_, 0);
    pos_ = std::exchange(other.pos_, 0);
    total_floats_ = std::exchange(other.total_floats_, 0);
    host_storage_ = std::move(other.host_storage_);
    data_ = std::exchange(other.data_, nullptr);
  }
  return *this;
}

void KVCache::release() noexcept {
  if (device_ == Device::CUDA && data_ != nullptr) {
#if LLM_CUDA_ENABLED
    ops::cuda::kv_cache_free(data_);
#endif
  }
  host_storage_.clear();
  data_ = nullptr;
  n_layers_ = 0;
  max_seq_len_ = 0;
  n_kv_heads_ = 0;
  head_dim_ = 0;
  pos_ = 0;
  total_floats_ = 0;
}

void KVCache::allocate(const ModelConfig& cfg, int max_seq_len, Device device) {
  cfg.validate();
  if (max_seq_len <= 0 || max_seq_len > cfg.max_position_embeddings) {
    throw std::invalid_argument("KVCache::allocate: invalid max_seq_len " +
                                std::to_string(max_seq_len));
  }
  release();

  const std::size_t num_floats =
      static_cast<std::size_t>(cfg.num_hidden_layers) * 2u *
      static_cast<std::size_t>(max_seq_len) *
      static_cast<std::size_t>(cfg.num_key_value_heads) *
      static_cast<std::size_t>(cfg.head_dim());

  if (device == Device::CUDA) {
#if LLM_CUDA_ENABLED
    data_ = ops::cuda::kv_cache_alloc(num_floats);
#else
    throw std::runtime_error(
        "KVCache::allocate(CUDA): CUDA backend is disabled; rebuild with -DENABLE_CUDA=ON");
#endif
  } else {
    host_storage_.assign(num_floats, 0.0f);
    data_ = host_storage_.data();
  }

  device_ = device;
  n_layers_ = cfg.num_hidden_layers;
  max_seq_len_ = max_seq_len;
  n_kv_heads_ = cfg.num_key_value_heads;
  head_dim_ = cfg.head_dim();
  pos_ = 0;
  total_floats_ = num_floats;
}

void KVCache::validate_layer(int layer) const {
  if (empty()) {
    throw std::logic_error("KVCache is not allocated");
  }
  if (layer < 0 || layer >= n_layers_) {
    throw std::out_of_range("KVCache layer index " + std::to_string(layer) +
                            " out of range [0, " + std::to_string(n_layers_) + ")");
  }
}

void KVCache::validate_range(int pos, int seq_len) const {
  if (pos < 0 || seq_len < 0 || pos + seq_len > max_seq_len_) {
    throw std::out_of_range("KVCache range [" + std::to_string(pos) + ", " +
                            std::to_string(pos + seq_len) +
                            ") exceeds max_seq_len " +
                            std::to_string(max_seq_len_));
  }
}

std::size_t KVCache::layer_offset(int layer, int is_v) const {
  return (static_cast<std::size_t>(layer) * 2u + static_cast<std::size_t>(is_v)) *
         static_cast<std::size_t>(max_seq_len_) * static_cast<std::size_t>(kv_dim());
}

void KVCache::advance(int delta) {
  if (delta < 0 || pos_ + delta > max_seq_len_) {
    throw std::out_of_range("KVCache::advance: new pos " +
                            std::to_string(pos_ + delta) +
                            " out of range [0, " + std::to_string(max_seq_len_) + "]");
  }
  pos_ += delta;
}

float* KVCache::k_layer(int layer) {
  validate_layer(layer);
  return data_ + layer_offset(layer, 0);
}

float* KVCache::v_layer(int layer) {
  validate_layer(layer);
  return data_ + layer_offset(layer, 1);
}

const float* KVCache::k_layer(int layer) const {
  validate_layer(layer);
  return data_ + layer_offset(layer, 0);
}

const float* KVCache::v_layer(int layer) const {
  validate_layer(layer);
  return data_ + layer_offset(layer, 1);
}

float* KVCache::k_slice(int layer, int pos) {
  validate_layer(layer);
  validate_range(pos, 1);
  return k_layer(layer) +
         static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim());
}

float* KVCache::v_slice(int layer, int pos) {
  validate_layer(layer);
  validate_range(pos, 1);
  return v_layer(layer) +
         static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim());
}

const float* KVCache::k_slice(int layer, int pos) const {
  validate_layer(layer);
  validate_range(pos, 1);
  return k_layer(layer) +
         static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim());
}

const float* KVCache::v_slice(int layer, int pos) const {
  validate_layer(layer);
  validate_range(pos, 1);
  return v_layer(layer) +
         static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim());
}

void KVCache::append(int layer,
                     const float* k_src,
                     const float* v_src,
                     int pos,
                     int seq_len) {
  validate_layer(layer);
  validate_range(pos, seq_len);
  if (seq_len == 0) {
    return;
  }

  if (device_ == Device::CUDA) {
#if LLM_CUDA_ENABLED
    ops::cuda::kv_cache_append(
        k_src, v_src, k_layer(layer), v_layer(layer), pos, seq_len, kv_dim());
#else
    throw std::runtime_error("KVCache::append: CUDA backend disabled");
#endif
  } else {
    const std::size_t bytes =
        static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_dim()) *
        sizeof(float);
    std::memcpy(k_slice(layer, pos), k_src, bytes);
    std::memcpy(v_slice(layer, pos), v_src, bytes);
  }
}

}  // namespace llm
