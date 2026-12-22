#pragma once

#include <cstddef>
#include <cstdint>

namespace llm::ops::cuda {

// Allocates a single zero-initialized contiguous KV cache buffer on GPU.
void* kv_cache_alloc_bytes(std::size_t nbytes);

// Frees a GPU KV cache buffer allocated with kv_cache_alloc_bytes / kv_cache_alloc.
void kv_cache_free_raw(void* d_ptr) noexcept;

// Convenience FP32 wrappers (preserved for Phase 2 callers/tests).
float* kv_cache_alloc(std::size_t num_floats);
void kv_cache_free(float* d_ptr) noexcept;

// Copies rotated FP32 K and V of shape [seq_len, kv_dim] into the contiguous layer
// cache slices starting at sequence position `pos`.
void kv_cache_append(const float* d_k_in,
                     const float* d_v_in,
                     float* d_k_layer_base,
                     float* d_v_layer_base,
                     int pos,
                     int seq_len,
                     int kv_dim);

// Copies rotated FP16 K and V (uint16_t IEEE-754 half bits) of shape [seq_len, kv_dim]
// into the contiguous FP16 layer cache slices starting at sequence position `pos`.
void kv_cache_append_f16(const std::uint16_t* d_k_in,
                         const std::uint16_t* d_v_in,
                         std::uint16_t* d_k_layer_base,
                         std::uint16_t* d_v_layer_base,
                         int pos,
                         int seq_len,
                         int kv_dim);

}  // namespace llm::ops::cuda
