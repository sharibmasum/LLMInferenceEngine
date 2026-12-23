#include <gtest/gtest.h>

#include "core/safetensors.hpp"
#include "model/llama.hpp"
#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/ops.cuh"
#include "ops/cuda/ops_fp16.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llm {
namespace {

std::vector<std::uint16_t> to_f16_vec(const std::vector<float>& src) {
  std::vector<std::uint16_t> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    out[i] = f32_to_f16(src[i]);
  }
  return out;
}

std::vector<float> from_f16_vec(const std::vector<std::uint16_t>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    out[i] = f16_to_f32(src[i]);
  }
  return out;
}

std::int32_t argmax(const float* logits, int vocab_size) {
  std::int32_t best_id = 0;
  float best_val = logits[0];
  for (int i = 1; i < vocab_size; ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best_id = i;
    }
  }
  return best_id;
}

TEST(Fp16ParityTest, CoreOpsMatchFp32WithinTolerance) {
  const int T = 4;
  const int H = 64;
  const int N = 48;

  std::vector<float> h_x(static_cast<std::size_t>(T * H));
  std::vector<float> h_w(static_cast<std::size_t>(N * H));
  std::vector<float> h_norm(static_cast<std::size_t>(H));
  for (std::size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.5f;
  }
  for (std::size_t i = 0; i < h_w.size(); ++i) {
    h_w[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.25f;
  }
  for (int i = 0; i < H; ++i) {
    h_norm[static_cast<std::size_t>(i)] = 0.8f + 0.4f * std::sin(static_cast<float>(i));
  }

  const auto h_x_f16 = to_f16_vec(h_x);
  const auto h_w_f16 = to_f16_vec(h_w);
  const auto h_norm_f16 = to_f16_vec(h_norm);

  const std::size_t tn = static_cast<std::size_t>(T * N);
  ops::cuda::DeviceBuffer d_x32(h_x.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_w32(h_w.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_norm32(h_norm.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_out32(h_x.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_y32(tn * sizeof(float));

  ops::cuda::DeviceBuffer d_x16(h_x_f16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_w16(h_w_f16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_norm16(h_norm_f16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_out16(h_x_f16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_y16(tn * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_y16_f32(tn * sizeof(float));

  d_x32.copy_from_host(h_x.data(), d_x32.nbytes());
  d_w32.copy_from_host(h_w.data(), d_w32.nbytes());
  d_norm32.copy_from_host(h_norm.data(), d_norm32.nbytes());
  d_x16.copy_from_host(h_x_f16.data(), d_x16.nbytes());
  d_w16.copy_from_host(h_w_f16.data(), d_w16.nbytes());
  d_norm16.copy_from_host(h_norm_f16.data(), d_norm16.nbytes());

  // RMSNorm parity
  ops::cuda::rmsnorm(
      d_x32.as<float>(), d_norm32.as<float>(), d_out32.as<float>(), T, H, 1e-5f);
  ops::cuda::rmsnorm_f16(d_x16.as<std::uint16_t>(),
                         d_norm16.as<std::uint16_t>(),
                         d_out16.as<std::uint16_t>(),
                         T,
                         H,
                         1e-5f);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> ref_norm(h_x.size());
  std::vector<std::uint16_t> act_norm_bits(h_x.size());
  d_out32.copy_to_host(ref_norm.data(), d_out32.nbytes());
  d_out16.copy_to_host(act_norm_bits.data(), d_out16.nbytes());
  const auto act_norm = from_f16_vec(act_norm_bits);
  float max_norm_err = 0.0f;
  for (std::size_t i = 0; i < ref_norm.size(); ++i) {
    max_norm_err = std::max(max_norm_err, std::fabs(ref_norm[i] - act_norm[i]));
  }
  EXPECT_LE(max_norm_err, 5e-3f);

  // MatMul FP16->FP16 and FP16->FP32 parity
  ops::cuda::matmul(
      d_out32.as<float>(), d_w32.as<float>(), d_y32.as<float>(), T, N, H);
  ops::cuda::matmul_f16(d_out16.as<std::uint16_t>(),
                        d_w16.as<std::uint16_t>(),
                        d_y16.as<std::uint16_t>(),
                        T,
                        N,
                        H);
  ops::cuda::matmul_f16_to_f32(d_out16.as<std::uint16_t>(),
                               d_w16.as<std::uint16_t>(),
                               d_y16_f32.as<float>(),
                               T,
                               N,
                               H);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> ref_y(tn);
  std::vector<std::uint16_t> act_y16_bits(tn);
  std::vector<float> act_y32(tn);
  d_y32.copy_to_host(ref_y.data(), d_y32.nbytes());
  d_y16.copy_to_host(act_y16_bits.data(), d_y16.nbytes());
  d_y16_f32.copy_to_host(act_y32.data(), d_y16_f32.nbytes());
  const auto act_y16 = from_f16_vec(act_y16_bits);

  float max_y16_err = 0.0f;
  float max_y32_err = 0.0f;
  for (std::size_t i = 0; i < ref_y.size(); ++i) {
    max_y16_err = std::max(max_y16_err, std::fabs(ref_y[i] - act_y16[i]));
    max_y32_err = std::max(max_y32_err, std::fabs(ref_y[i] - act_y32[i]));
  }
  EXPECT_LE(max_y16_err, 5e-3f);
  EXPECT_LE(max_y32_err, 5e-3f);
}

TEST(Fp16ParityTest, TinyLlamaForwardAndKvCacheMatchFp32AndHalveVram) {
  const std::string model_dir =
      std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";

  LlamaModel fp32_model =
      LlamaModel::load(model_dir, /*max_seq_len=*/64, Backend::CUDA, Precision::FP32);
  LlamaModel fp16_model =
      LlamaModel::load(model_dir, /*max_seq_len=*/64, Backend::CUDA, Precision::FP16);

  EXPECT_EQ(fp16_model.precision(), Precision::FP16);
  EXPECT_LT(fp16_model.gpu_weight_bytes(), fp32_model.gpu_weight_bytes() * 6 / 10);
  EXPECT_EQ(fp16_model.kv_cache_bytes() * 2u, fp32_model.kv_cache_bytes());

  const std::vector<std::int32_t> prompt = {1, 42, 17, 103, 8, 255, 19, 64};
  const int V = fp32_model.config().vocab_size;

  ForwardOptions opts;
  opts.last_token_only = true;
  const float* fp32_logits = fp32_model.forward(prompt, opts);
  const float* fp16_logits = fp16_model.forward(prompt, opts);

  float max_err = 0.0f;
  for (int i = 0; i < V; ++i) {
    max_err = std::max(max_err, std::fabs(fp32_logits[i] - fp16_logits[i]));
  }
  EXPECT_LE(max_err, 5e-3f);
  EXPECT_EQ(argmax(fp16_logits, V), argmax(fp32_logits, V));

  // Verify FP16 KV-cached prefill + decode matches FP16 uncached over 48 steps (within max_pos=64)
  const int steps = 48;
  std::vector<std::int32_t> cached_ids;
  const float* cur_logits = fp16_model.prefill(prompt);
  std::int32_t tok = argmax(cur_logits, V);
  cached_ids.push_back(tok);
  for (int s = 1; s < steps; ++s) {
    cur_logits = fp16_model.decode_step(tok);
    tok = argmax(cur_logits, V);
    cached_ids.push_back(tok);
  }

  std::vector<std::int32_t> seq = prompt;
  for (int s = 0; s < steps; ++s) {
    const float* uncached_logits = fp16_model.forward(seq, opts);
    const std::int32_t uncached_tok = argmax(uncached_logits, V);
    EXPECT_EQ(cached_ids[static_cast<std::size_t>(s)], uncached_tok) << "step=" << s;
    seq.push_back(uncached_tok);
  }
}

}  // namespace
}  // namespace llm
