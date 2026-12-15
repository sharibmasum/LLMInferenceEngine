#pragma once

#include <cstddef>

namespace llm::ops::cuda {

// Allocates a single zero-initialized contiguous FP32 KV cache buffer on GPU.
float* kv_cache_alloc(std::size_t num_floats);

// Frees a GPU KV cache buffer allocated with kv_cache_alloc.
void kv_cache_free(float* d_ptr) noexcept;

// Copies rotated K and V of shape [seq_len, kv_dim] into the contiguous layer
// cache slices starting at sequence position `pos`.
void kv_cache_append(const float* d_k_in,
                     const float* d_v_in,
                     float* d_k_layer_base,
                     float* d_v_layer_base,
                     int pos,
                     int seq_len,
                     int kv_dim);

}  // namespace llm::ops::cuda
