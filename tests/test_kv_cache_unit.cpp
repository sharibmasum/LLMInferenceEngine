#include <gtest/gtest.h>

#include "core/config.hpp"
#include "model/kv_cache.hpp"

#include <stdexcept>
#include <vector>

namespace llm {
namespace {

ModelConfig make_test_config() {
  ModelConfig cfg;
  cfg.vocab_size = 256;
  cfg.hidden_size = 64;
  cfg.intermediate_size = 128;
  cfg.num_hidden_layers = 2;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 2;
  cfg.max_position_embeddings = 2048;
  return cfg;
}

TEST(KVCacheUnitTest, ContiguousLayoutOffsetsAndAppendOnCpu) {
  const ModelConfig cfg = make_test_config();
  KVCache cache;
  cache.allocate(cfg, /*max_seq_len=*/2048, Device::CPU);

  const std::size_t expected_bytes =
      static_cast<std::size_t>(cfg.num_hidden_layers) * 2u * 2048u *
      static_cast<std::size_t>(cfg.kv_dim()) * sizeof(float);
  EXPECT_EQ(cache.total_bytes(), expected_bytes);
  EXPECT_EQ(cache.pos(), 0);
  EXPECT_EQ(cache.max_seq_len(), 2048);

  // Verify contiguous [n_layers, 2, max_seq_len, kv_dim] layout spacing
  const std::ptrdiff_t layer_half_stride =
      static_cast<std::ptrdiff_t>(2048) * cfg.kv_dim();
  EXPECT_EQ(cache.v_layer(0) - cache.k_layer(0), layer_half_stride);
  EXPECT_EQ(cache.k_layer(1) - cache.v_layer(0), layer_half_stride);
  EXPECT_EQ(cache.v_layer(1) - cache.k_layer(1), layer_half_stride);

  // Append 3 tokens at pos 0 and 1 token at pos 3 in layer 1
  const int kv_dim = cfg.kv_dim();
  std::vector<float> k_prefill(static_cast<std::size_t>(3 * kv_dim));
  std::vector<float> v_prefill(static_cast<std::size_t>(3 * kv_dim));
  for (std::size_t i = 0; i < k_prefill.size(); ++i) {
    k_prefill[i] = static_cast<float>(i) * 0.5f;
    v_prefill[i] = -static_cast<float>(i) * 0.25f;
  }
  cache.append(/*layer=*/1, k_prefill.data(), v_prefill.data(), /*pos=*/0, /*seq_len=*/3);
  cache.advance(3);
  EXPECT_EQ(cache.pos(), 3);

  std::vector<float> k_dec(static_cast<std::size_t>(kv_dim), 7.5f);
  std::vector<float> v_dec(static_cast<std::size_t>(kv_dim), -3.25f);
  cache.append(/*layer=*/1, k_dec.data(), v_dec.data(), /*pos=*/3, /*seq_len=*/1);
  cache.advance(1);
  EXPECT_EQ(cache.pos(), 4);

  for (int d = 0; d < kv_dim; ++d) {
    EXPECT_FLOAT_EQ(cache.k_slice(1, 2)[d], k_prefill[static_cast<std::size_t>(2 * kv_dim + d)]);
    EXPECT_FLOAT_EQ(cache.v_slice(1, 2)[d], v_prefill[static_cast<std::size_t>(2 * kv_dim + d)]);
    EXPECT_FLOAT_EQ(cache.k_slice(1, 3)[d], 7.5f);
    EXPECT_FLOAT_EQ(cache.v_slice(1, 3)[d], -3.25f);
  }

  // Verify zero reallocation across reset + advancing up to 2048
  const float* base_before = cache.k_layer(0);
  cache.reset();
  EXPECT_EQ(cache.pos(), 0);
  cache.advance(2048);
  EXPECT_EQ(cache.pos(), 2048);
  EXPECT_EQ(cache.k_layer(0), base_before);
}

TEST(KVCacheUnitTest, EnforcesBoundsChecksAndMoveSemantics) {
  const ModelConfig cfg = make_test_config();
  KVCache c1;
  c1.allocate(cfg, /*max_seq_len=*/16, Device::CPU);

  EXPECT_THROW(c1.k_layer(-1), std::out_of_range);
  EXPECT_THROW(c1.k_layer(2), std::out_of_range);
  EXPECT_THROW(c1.k_slice(0, 16), std::out_of_range);
  EXPECT_THROW(c1.advance(17), std::out_of_range);

  std::vector<float> dummy(static_cast<std::size_t>(4 * cfg.kv_dim()), 1.0f);
  EXPECT_THROW(c1.append(0, dummy.data(), dummy.data(), 14, 4), std::out_of_range);

  KVCache c2(std::move(c1));
  EXPECT_TRUE(c1.empty());
  EXPECT_FALSE(c2.empty());
  EXPECT_EQ(c2.max_seq_len(), 16);
}

TEST(KVCacheUnitTest, SupportsFP16StorageHalvingMemoryFootprint) {
  const ModelConfig cfg = make_test_config();
  KVCache f32_cache;
  f32_cache.allocate(cfg, /*max_seq_len=*/64, Device::CPU, DType::F32);

  KVCache f16_cache;
  f16_cache.allocate(cfg, /*max_seq_len=*/64, Device::CPU, DType::F16);

  EXPECT_EQ(f16_cache.dtype(), DType::F16);
  EXPECT_EQ(f16_cache.total_bytes() * 2u, f32_cache.total_bytes());
  EXPECT_THROW(f16_cache.k_layer(0), std::logic_error);

  const int kv_dim = cfg.kv_dim();
  std::vector<std::uint16_t> k_in(static_cast<std::size_t>(2 * kv_dim), 0x3C00u);
  std::vector<std::uint16_t> v_in(static_cast<std::size_t>(2 * kv_dim), 0xC000u);
  f16_cache.append_f16(/*layer=*/1, k_in.data(), v_in.data(), /*pos=*/0, /*seq_len=*/2);
  f16_cache.advance(2);

  for (int d = 0; d < kv_dim; ++d) {
    EXPECT_EQ(f16_cache.k_slice_f16(1, 1)[d], 0x3C00u);
    EXPECT_EQ(f16_cache.v_slice_f16(1, 1)[d], 0xC000u);
  }
}

}  // namespace
}  // namespace llm
