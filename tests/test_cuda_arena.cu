#include <gtest/gtest.h>

#include "core/config.hpp"
#include "core/safetensors.hpp"
#include "ops/cuda/arena.hpp"
#include "ops/cuda/cuda_utils.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace llm::ops::cuda {
namespace {

bool is_256b_aligned(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) % kGpuArenaAlignmentBytes) == 0;
}

TEST(CudaArenaTest, DeviceBufferRoundTripAndMoveSemantics) {
  const std::vector<float> src = {1.5f, -2.25f, 3.75f, 0.0f, 42.0f};
  DeviceBuffer buf(src.size() * sizeof(float));
  EXPECT_FALSE(buf.empty());
  EXPECT_EQ(buf.nbytes(), src.size() * sizeof(float));

  buf.copy_from_host(src.data(), src.size() * sizeof(float));

  DeviceBuffer moved(std::move(buf));
  EXPECT_TRUE(buf.empty());
  EXPECT_FALSE(moved.empty());

  std::vector<float> dst(src.size(), -1.0f);
  moved.copy_to_host(dst.data(), dst.size() * sizeof(float));
  for (std::size_t i = 0; i < src.size(); ++i) {
    EXPECT_FLOAT_EQ(dst[i], src[i]);
  }

  moved.zero();
  moved.copy_to_host(dst.data(), dst.size() * sizeof(float));
  for (float v : dst) {
    EXPECT_FLOAT_EQ(v, 0.0f);
  }
}

TEST(CudaArenaTest, ActivationArenaSubBuffersAre256ByteAligned) {
  const std::string cfg_path =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama/config.json";
  const ModelConfig cfg = ModelConfig::from_file(cfg_path);

  GpuActivationArena arena;
  arena.allocate(cfg, /*max_seq=*/16);
  EXPECT_FALSE(arena.empty());
  EXPECT_EQ(arena.max_seq_len(), 16);
  EXPECT_GT(arena.total_bytes(), 0u);

  EXPECT_TRUE(is_256b_aligned(arena.d_tokens));
  EXPECT_TRUE(is_256b_aligned(arena.x));
  EXPECT_TRUE(is_256b_aligned(arena.h));
  EXPECT_TRUE(is_256b_aligned(arena.q));
  EXPECT_TRUE(is_256b_aligned(arena.k));
  EXPECT_TRUE(is_256b_aligned(arena.v));
  EXPECT_TRUE(is_256b_aligned(arena.attn_scores));
  EXPECT_TRUE(is_256b_aligned(arena.attn_out));
  EXPECT_TRUE(is_256b_aligned(arena.proj_out));
  EXPECT_TRUE(is_256b_aligned(arena.gate));
  EXPECT_TRUE(is_256b_aligned(arena.up));
  EXPECT_TRUE(is_256b_aligned(arena.logits));

  const std::vector<std::int32_t> tokens = {1, 5, 17, 42};
  arena.upload_tokens(tokens.data(), static_cast<int>(tokens.size()));
  std::vector<std::int32_t> readback(tokens.size(), 0);
  CUDA_CHECK(cudaMemcpy(readback.data(),
                        arena.d_tokens,
                        tokens.size() * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost));
  EXPECT_EQ(readback, tokens);
}

TEST(CudaArenaTest, UploadsTinyLlamaWeightsExactBitMatch) {
  const std::string base =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const ModelConfig cfg = ModelConfig::from_file(base + "/config.json");
  const SafetensorsFile st = SafetensorsFile::open(base + "/model.safetensors");

  GpuLlamaWeights gpu_w = GpuLlamaWeights::upload_from_safetensors(cfg, st);
  EXPECT_FALSE(gpu_w.empty());
  ASSERT_EQ(gpu_w.layers.size(), 2u);
  EXPECT_TRUE(is_256b_aligned(gpu_w.embed_tokens));
  EXPECT_TRUE(is_256b_aligned(gpu_w.final_norm));
  EXPECT_TRUE(is_256b_aligned(gpu_w.lm_head));
  for (const auto& lw : gpu_w.layers) {
    EXPECT_TRUE(is_256b_aligned(lw.input_layernorm));
    EXPECT_TRUE(is_256b_aligned(lw.q_proj));
    EXPECT_TRUE(is_256b_aligned(lw.k_proj));
    EXPECT_TRUE(is_256b_aligned(lw.v_proj));
    EXPECT_TRUE(is_256b_aligned(lw.o_proj));
    EXPECT_TRUE(is_256b_aligned(lw.post_attention_layernorm));
    EXPECT_TRUE(is_256b_aligned(lw.gate_proj));
    EXPECT_TRUE(is_256b_aligned(lw.up_proj));
    EXPECT_TRUE(is_256b_aligned(lw.down_proj));
  }

  const Tensor host_embed = st.load_as_f32("model.embed_tokens.weight");
  std::vector<float> gpu_embed(host_embed.numel(), 0.0f);
  CUDA_CHECK(cudaMemcpy(gpu_embed.data(),
                        gpu_w.embed_tokens,
                        host_embed.nbytes(),
                        cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < host_embed.numel(); ++i) {
    EXPECT_FLOAT_EQ(gpu_embed[i], host_embed.data_as<float>()[i]);
  }
}

}  // namespace
}  // namespace llm::ops::cuda
