#pragma once

#include "core/config.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <vector>

namespace llm {

// Pre-allocated contiguous KV cache of layout:
//   [n_layers, 2, max_seq_len, n_kv_heads, head_dim]
// where index 0 is K and index 1 is V.
// Supports both CPU and CUDA backends with zero dynamic allocations after init.
class KVCache {
 public:
  KVCache() = default;
  ~KVCache();

  KVCache(const KVCache&) = delete;
  KVCache& operator=(const KVCache&) = delete;

  KVCache(KVCache&& other) noexcept;
  KVCache& operator=(KVCache&& other) noexcept;

  void allocate(const ModelConfig& cfg, int max_seq_len, Device device);
  void release() noexcept;

  // Resets sequence offset to 0 without freeing or reallocating memory.
  void reset() noexcept { pos_ = 0; }

  // Advances current sequence offset after appending `delta` tokens.
  void advance(int delta);

  // Writes [seq_len, kv_dim] K and V slices into [layer, 0/1, pos : pos + seq_len, :, :].
  void append(int layer, const float* k_src, const float* v_src, int pos, int seq_len);

  // Base pointers for [max_seq_len, n_kv_heads, head_dim] at `layer`.
  float* k_layer(int layer);
  float* v_layer(int layer);
  const float* k_layer(int layer) const;
  const float* v_layer(int layer) const;

  // Pointers to position `pos` within `layer` ([n_kv_heads, head_dim]).
  float* k_slice(int layer, int pos);
  float* v_slice(int layer, int pos);
  const float* k_slice(int layer, int pos) const;
  const float* v_slice(int layer, int pos) const;

  int pos() const { return pos_; }
  int max_seq_len() const { return max_seq_len_; }
  int n_layers() const { return n_layers_; }
  int n_kv_heads() const { return n_kv_heads_; }
  int head_dim() const { return head_dim_; }
  int kv_dim() const { return n_kv_heads_ * head_dim_; }
  Device device() const { return device_; }
  std::size_t total_bytes() const { return total_floats_ * sizeof(float); }
  bool empty() const { return data_ == nullptr; }

 private:
  void validate_layer(int layer) const;
  void validate_range(int pos, int seq_len) const;
  std::size_t layer_offset(int layer, int is_v) const;

  Device device_ = Device::CPU;
  int n_layers_ = 0;
  int max_seq_len_ = 0;
  int n_kv_heads_ = 0;
  int head_dim_ = 0;
  int pos_ = 0;
  std::size_t total_floats_ = 0;

  std::vector<float> host_storage_;
  float* data_ = nullptr;
};

}  // namespace llm
