#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/kv_cache.cuh"

#include <cuda_runtime.h>

#include <stdexcept>

namespace llm::ops::cuda {

namespace {

template <typename T>
__global__ void kv_cache_append_kernel(const T* __restrict__ k_in,
                                       const T* __restrict__ v_in,
                                       T* __restrict__ k_dst,
                                       T* __restrict__ v_dst,
                                       std::size_t total_elems) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) {
    return;
  }
  k_dst[idx] = k_in[idx];
  v_dst[idx] = v_in[idx];
}

}  // namespace

void* kv_cache_alloc_bytes(std::size_t nbytes) {
  if (nbytes == 0) {
    return nullptr;
  }
  void* d_ptr = nullptr;
  CUDA_CHECK(cudaMalloc(&d_ptr, nbytes));
  CUDA_CHECK(cudaMemset(d_ptr, 0, nbytes));
  return d_ptr;
}

void kv_cache_free_raw(void* d_ptr) noexcept {
  if (d_ptr != nullptr) {
    cudaFree(d_ptr);
  }
}

float* kv_cache_alloc(std::size_t num_floats) {
  return static_cast<float*>(kv_cache_alloc_bytes(num_floats * sizeof(float)));
}

void kv_cache_free(float* d_ptr) noexcept {
  kv_cache_free_raw(d_ptr);
}

void kv_cache_append(const float* d_k_in,
                     const float* d_v_in,
                     float* d_k_layer_base,
                     float* d_v_layer_base,
                     int pos,
                     int seq_len,
                     int kv_dim) {
  if (pos < 0 || seq_len < 0 || kv_dim <= 0) {
    throw std::invalid_argument("cuda::kv_cache_append: invalid dimensions");
  }
  if (seq_len == 0) {
    return;
  }

  const std::size_t offset =
      static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim);
  const std::size_t total_elems =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_dim);

  constexpr std::size_t kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>(ceil_div_size(total_elems, kThreads));
  kv_cache_append_kernel<float><<<blocks, kThreads>>>(
      d_k_in, d_v_in, d_k_layer_base + offset, d_v_layer_base + offset, total_elems);
  CUDA_CHECK_LAST();
}

void kv_cache_append_f16(const std::uint16_t* d_k_in,
                         const std::uint16_t* d_v_in,
                         std::uint16_t* d_k_layer_base,
                         std::uint16_t* d_v_layer_base,
                         int pos,
                         int seq_len,
                         int kv_dim) {
  if (pos < 0 || seq_len < 0 || kv_dim <= 0) {
    throw std::invalid_argument("cuda::kv_cache_append_f16: invalid dimensions");
  }
  if (seq_len == 0) {
    return;
  }

  const std::size_t offset =
      static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim);
  const std::size_t total_elems =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(kv_dim);

  constexpr std::size_t kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>(ceil_div_size(total_elems, kThreads));
  kv_cache_append_kernel<std::uint16_t><<<blocks, kThreads>>>(
      d_k_in, d_v_in, d_k_layer_base + offset, d_v_layer_base + offset, total_elems);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
