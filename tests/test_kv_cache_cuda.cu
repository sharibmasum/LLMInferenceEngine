#include <gtest/gtest.h>

#include "core/config.hpp"
#include "model/kv_cache.hpp"
#include "ops/cuda/cuda_utils.cuh"

#include <stdexcept>
#include <vector>

namespace llm {
namespace {

TEST(KVCacheCudaTest, ContiguousLayoutAndAppendKernelOnGpu) {
  ModelConfig cfg;
  cfg.vocab_size = 256;
  cfg.hidden_size = 64;
  cfg.intermediate_size = 128;
  cfg.num_hidden_layers = 2;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 2;
  cfg.max_position_embeddings = 64;

  KVCache cache;
  cache.allocate(cfg, /*max_seq_len=*/32, Device::CUDA);
  EXPECT_FALSE(cache.empty());
  EXPECT_EQ(cache.device(), Device::CUDA);

  const int kv_dim = cfg.kv_dim();
  const std::ptrdiff_t half_stride = static_cast<std::ptrdiff_t>(32) * kv_dim;
  EXPECT_EQ(cache.v_layer(0) - cache.k_layer(0), half_stride);
  EXPECT_EQ(cache.k_layer(1) - cache.v_layer(0), half_stride);

  // Append 3 tokens at pos 0, then 1 token at pos 3 on layer 1
  std::vector<float> k_pre(static_cast<std::size_t>(3 * kv_dim));
  std::vector<float> v_pre(static_cast<std::size_t>(3 * kv_dim));
  for (std::size_t i = 0; i < k_pre.size(); ++i) {
    k_pre[i] = static_cast<float>(i + 1) * 0.1f;
    v_pre[i] = -static_cast<float>(i + 1) * 0.2f;
  }

  ops::cuda::DeviceBuffer d_k(k_pre.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_v(v_pre.size() * sizeof(float));
  d_k.copy_from_host(k_pre.data(), d_k.nbytes());
  d_v.copy_from_host(v_pre.data(), d_v.nbytes());

  cache.append(/*layer=*/1, d_k.as<float>(), d_v.as<float>(), /*pos=*/0, /*seq_len=*/3);
  cache.advance(3);

  std::vector<float> k_dec(static_cast<std::size_t>(kv_dim), 4.25f);
  std::vector<float> v_dec(static_cast<std::size_t>(kv_dim), -9.5f);
  d_k.copy_from_host(k_dec.data(), k_dec.size() * sizeof(float));
  d_v.copy_from_host(v_dec.data(), v_dec.size() * sizeof(float));

  cache.append(/*layer=*/1, d_k.as<float>(), d_v.as<float>(), /*pos=*/3, /*seq_len=*/1);
  cache.advance(1);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> host_k(static_cast<std::size_t>(4 * kv_dim), 0.0f);
  std::vector<float> host_v(static_cast<std::size_t>(4 * kv_dim), 0.0f);
  CUDA_CHECK(cudaMemcpy(
      host_k.data(), cache.k_layer(1), host_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(
      host_v.data(), cache.v_layer(1), host_v.size() * sizeof(float), cudaMemcpyDeviceToHost));

  for (std::size_t i = 0; i < k_pre.size(); ++i) {
    EXPECT_FLOAT_EQ(host_k[i], k_pre[i]);
    EXPECT_FLOAT_EQ(host_v[i], v_pre[i]);
  }
  for (int d = 0; d < kv_dim; ++d) {
    EXPECT_FLOAT_EQ(host_k[static_cast<std::size_t>(3 * kv_dim + d)], 4.25f);
    EXPECT_FLOAT_EQ(host_v[static_cast<std::size_t>(3 * kv_dim + d)], -9.5f);
  }

  EXPECT_THROW(cache.advance(29), std::out_of_range);
}

}  // namespace
}  // namespace llm
