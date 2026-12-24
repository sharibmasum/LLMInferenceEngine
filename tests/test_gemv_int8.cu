#include <gtest/gtest.h>

#include "core/safetensors.hpp"
#include "model/llama.hpp"
#include "ops/cpu/ops.hpp"
#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemv_int8.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llm {
namespace {

struct ShapeCase {
  int N;
  int K;
};

void quantize_rows_host(const std::vector<float>& w_f32,
                        int N,
                        int K,
                        std::vector<std::int8_t>& w_q,
                        std::vector<float>& scales,
                        std::vector<float>& w_dequant) {
  w_q.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
  scales.resize(static_cast<std::size_t>(N));
  w_dequant.resize(w_q.size());

  for (int r = 0; r < N; ++r) {
    const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
    float max_abs = 0.0f;
    for (int c = 0; c < K; ++c) {
      max_abs = std::max(max_abs, std::fabs(w_f32[row_off + static_cast<std::size_t>(c)]));
    }
    const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
    const float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
    scales[static_cast<std::size_t>(r)] = scale;
    for (int c = 0; c < K; ++c) {
      const float v = w_f32[row_off + static_cast<std::size_t>(c)] * inv_scale;
      const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(v))));
      w_q[row_off + static_cast<std::size_t>(c)] = static_cast<std::int8_t>(q);
      w_dequant[row_off + static_cast<std::size_t>(c)] = static_cast<float>(q) * scale;
    }
  }
}

void check_w8a16_gemv_shape(int N, int K) {
  std::vector<float> h_x_raw(static_cast<std::size_t>(K));
  std::vector<std::uint16_t> h_x16(static_cast<std::size_t>(K));
  std::vector<float> h_x_f16_exact(static_cast<std::size_t>(K));
  for (int k = 0; k < K; ++k) {
    h_x_raw[static_cast<std::size_t>(k)] = std::sin(static_cast<float>(k) * 0.19f) * 0.5f;
    h_x16[static_cast<std::size_t>(k)] = f32_to_f16(h_x_raw[static_cast<std::size_t>(k)]);
    h_x_f16_exact[static_cast<std::size_t>(k)] =
        f16_to_f32(h_x16[static_cast<std::size_t>(k)]);
  }

  std::vector<float> h_w_raw(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
  for (std::size_t i = 0; i < h_w_raw.size(); ++i) {
    h_w_raw[i] = std::cos(static_cast<float>(i % 997u) * 0.037f) * 0.05f;
  }

  std::vector<std::int8_t> h_w_q;
  std::vector<float> h_scales;
  std::vector<float> h_w_dequant;
  quantize_rows_host(h_w_raw, N, K, h_w_q, h_scales, h_w_dequant);

  std::vector<float> ref_f32(static_cast<std::size_t>(N), 0.0f);
  ops::cpu::matmul(h_x_f16_exact.data(), h_w_dequant.data(), ref_f32.data(), 1, N, K);

  ops::cuda::DeviceBuffer d_x(h_x16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_w(h_w_q.size() * sizeof(std::int8_t));
  ops::cuda::DeviceBuffer d_s(h_scales.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_y16(static_cast<std::size_t>(N) * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_y32(static_cast<std::size_t>(N) * sizeof(float));

  d_x.copy_from_host(h_x16.data(), d_x.nbytes());
  d_w.copy_from_host(h_w_q.data(), d_w.nbytes());
  d_s.copy_from_host(h_scales.data(), d_s.nbytes());

  ops::cuda::gemv_w8a16_f16(d_x.as<std::uint16_t>(),
                            d_w.as<std::int8_t>(),
                            d_s.as<float>(),
                            d_y16.as<std::uint16_t>(),
                            N,
                            K);
  ops::cuda::gemv_w8a16_f16_to_f32(d_x.as<std::uint16_t>(),
                                   d_w.as<std::int8_t>(),
                                   d_s.as<float>(),
                                   d_y32.as<float>(),
                                   N,
                                   K);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<std::uint16_t> act_y16(static_cast<std::size_t>(N));
  std::vector<float> act_y32(static_cast<std::size_t>(N));
  d_y16.copy_to_host(act_y16.data(), d_y16.nbytes());
  d_y32.copy_to_host(act_y32.data(), d_y32.nbytes());

  float max_err_f32 = 0.0f;
  float max_err_f16 = 0.0f;
  for (int n = 0; n < N; ++n) {
    const float r = ref_f32[static_cast<std::size_t>(n)];
    max_err_f32 =
        std::max(max_err_f32, std::fabs(act_y32[static_cast<std::size_t>(n)] - r));
    const float r_f16 = f16_to_f32(f32_to_f16(r));
    max_err_f16 = std::max(
        max_err_f16,
        std::fabs(f16_to_f32(act_y16[static_cast<std::size_t>(n)]) - r_f16));
  }
  EXPECT_LE(max_err_f32, 1e-4f) << "W8A16->FP32 GEMV shape N=" << N << " K=" << K;
  EXPECT_LE(max_err_f16, 1e-3f) << "W8A16->FP16 GEMV shape N=" << N << " K=" << K;
}

void check_w8a8_dp4a_shape(int N, int K) {
  std::vector<std::uint16_t> h_x16(static_cast<std::size_t>(K));
  std::vector<float> h_x_f16_exact(static_cast<std::size_t>(K));
  for (int k = 0; k < K; ++k) {
    const float v = std::sin(static_cast<float>(k) * 0.23f) * 0.5f;
    h_x16[static_cast<std::size_t>(k)] = f32_to_f16(v);
    h_x_f16_exact[static_cast<std::size_t>(k)] = f16_to_f32(h_x16[static_cast<std::size_t>(k)]);
  }

  std::vector<float> h_w_raw(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
  for (std::size_t i = 0; i < h_w_raw.size(); ++i) {
    h_w_raw[i] = std::cos(static_cast<float>(i % 787u) * 0.041f) * 0.05f;
  }

  std::vector<std::int8_t> h_w_q;
  std::vector<float> h_scales;
  std::vector<float> h_w_dequant;
  quantize_rows_host(h_w_raw, N, K, h_w_q, h_scales, h_w_dequant);

  // Exact CPU W8A8 integer dot reference.
  float x_max = 0.0f;
  for (float v : h_x_f16_exact) {
    x_max = std::max(x_max, std::fabs(v));
  }
  const float x_scale = (x_max > 0.0f) ? (x_max / 127.0f) : 1.0f;
  const float x_inv_scale = (x_max > 0.0f) ? (127.0f / x_max) : 0.0f;
  std::vector<std::int8_t> h_x_q(static_cast<std::size_t>(K));
  for (int k = 0; k < K; ++k) {
    const int q = std::max(
        -127, std::min(127, static_cast<int>(std::nearbyint(h_x_f16_exact[static_cast<std::size_t>(k)] * x_inv_scale))));
    h_x_q[static_cast<std::size_t>(k)] = static_cast<std::int8_t>(q);
  }

  std::vector<float> ref_i8(static_cast<std::size_t>(N), 0.0f);
  for (int n = 0; n < N; ++n) {
    int acc = 0;
    const std::size_t row_off = static_cast<std::size_t>(n) * static_cast<std::size_t>(K);
    for (int k = 0; k < K; ++k) {
      acc += static_cast<int>(h_x_q[static_cast<std::size_t>(k)]) *
             static_cast<int>(h_w_q[row_off + static_cast<std::size_t>(k)]);
    }
    ref_i8[static_cast<std::size_t>(n)] =
        static_cast<float>(acc) * (h_scales[static_cast<std::size_t>(n)] * x_scale);
  }

  ops::cuda::DeviceBuffer d_x(h_x16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_w(h_w_q.size() * sizeof(std::int8_t));
  ops::cuda::DeviceBuffer d_s(h_scales.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_x_q(static_cast<std::size_t>(K) * sizeof(std::int8_t));
  ops::cuda::DeviceBuffer d_x_scale(sizeof(float));
  ops::cuda::DeviceBuffer d_y32(static_cast<std::size_t>(N) * sizeof(float));

  d_x.copy_from_host(h_x16.data(), d_x.nbytes());
  d_w.copy_from_host(h_w_q.data(), d_w.nbytes());
  d_s.copy_from_host(h_scales.data(), d_s.nbytes());

  ops::cuda::gemv_w8a8_dp4a_f16_to_f32(d_x.as<std::uint16_t>(),
                                       d_w.as<std::int8_t>(),
                                       d_s.as<float>(),
                                       d_y32.as<float>(),
                                       d_x_q.as<std::int8_t>(),
                                       d_x_scale.as<float>(),
                                       N,
                                       K);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> act_y32(static_cast<std::size_t>(N));
  d_y32.copy_to_host(act_y32.data(), d_y32.nbytes());

  float max_err = 0.0f;
  for (int n = 0; n < N; ++n) {
    max_err = std::max(max_err, std::fabs(act_y32[static_cast<std::size_t>(n)] -
                                          ref_i8[static_cast<std::size_t>(n)]));
  }
  EXPECT_LE(max_err, 1e-4f) << "W8A8 dp4a GEMV shape N=" << N << " K=" << K;
}

TEST(GemvInt8CudaTest, W8A16MatchesExactDequantizedCpuAcrossTinyLlamaShapes) {
  const ShapeCase cases[] = {
      {256, 2048},    // k_proj, v_proj
      {2048, 2048},   // q_proj, o_proj
      {5632, 2048},   // gate_proj, up_proj
      {2048, 5632},   // down_proj
      {32000, 2048},  // lm_head
  };
  for (const auto& c : cases) {
    check_w8a16_gemv_shape(c.N, c.K);
  }
}

TEST(GemvInt8CudaTest, W8A16HandlesOddAndNonMultipleOfSixteenEdgeShapes) {
  const ShapeCase cases[] = {
      {1, 1},
      {13, 67},
      {257, 131},
      {1025, 256},
  };
  for (const auto& c : cases) {
    check_w8a16_gemv_shape(c.N, c.K);
  }
}

TEST(GemvInt8CudaTest, W8A8Dp4aMatchesExactIntegerReference) {
  const ShapeCase cases[] = {
      {13, 67},
      {257, 131},
      {256, 2048},
      {2048, 2048},
      {5632, 2048},
  };
  for (const auto& c : cases) {
    check_w8a8_dp4a_shape(c.N, c.K);
  }
}

TEST(GemvInt8CudaTest, W8A8Dp4aHandlesAllZeroActivationSafely) {
  constexpr int N = 64;
  constexpr int K = 128;
  ops::cuda::DeviceBuffer d_x(K * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_w(N * K * sizeof(std::int8_t));
  ops::cuda::DeviceBuffer d_s(N * sizeof(float));
  ops::cuda::DeviceBuffer d_x_q(K * sizeof(std::int8_t));
  ops::cuda::DeviceBuffer d_x_scale(sizeof(float));
  ops::cuda::DeviceBuffer d_y(N * sizeof(float));
  d_x.zero();
  d_w.zero();
  std::vector<float> ones(N, 1.0f);
  d_s.copy_from_host(ones.data(), d_s.nbytes());

  ops::cuda::gemv_w8a8_dp4a_f16_to_f32(d_x.as<std::uint16_t>(),
                                       d_w.as<std::int8_t>(),
                                       d_s.as<float>(),
                                       d_y.as<float>(),
                                       d_x_q.as<std::int8_t>(),
                                       d_x_scale.as<float>(),
                                       N,
                                       K);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> act_y(N, 1.0f);
  d_y.copy_to_host(act_y.data(), d_y.nbytes());
  for (float v : act_y) {
    EXPECT_FLOAT_EQ(v, 0.0f);
  }
}

TEST(GemvInt8CudaTest, W8A16PrefillGemmMatchesExactDequantizedCpu) {
  const int m_cases[] = {1, 7, 32, 65};
  const ShapeCase shapes[] = {
      {256, 128},
      {64, 131},
  };
  for (const auto& s : shapes) {
    std::vector<float> h_w_raw(static_cast<std::size_t>(s.N) * static_cast<std::size_t>(s.K));
    for (std::size_t i = 0; i < h_w_raw.size(); ++i) {
      h_w_raw[i] = std::cos(static_cast<float>(i % 521u) * 0.029f) * 0.05f;
    }
    std::vector<std::int8_t> h_w_q;
    std::vector<float> h_scales;
    std::vector<float> h_w_dequant;
    quantize_rows_host(h_w_raw, s.N, s.K, h_w_q, h_scales, h_w_dequant);

    ops::cuda::DeviceBuffer d_w(h_w_q.size() * sizeof(std::int8_t));
    ops::cuda::DeviceBuffer d_s(h_scales.size() * sizeof(float));
    d_w.copy_from_host(h_w_q.data(), d_w.nbytes());
    d_s.copy_from_host(h_scales.data(), d_s.nbytes());

    for (int M : m_cases) {
      std::vector<std::uint16_t> h_x16(static_cast<std::size_t>(M) *
                                       static_cast<std::size_t>(s.K));
      std::vector<float> h_x_exact(h_x16.size());
      for (std::size_t i = 0; i < h_x16.size(); ++i) {
        h_x16[i] = f32_to_f16(std::sin(static_cast<float>(i % 311u) * 0.13f) * 0.5f);
        h_x_exact[i] = f16_to_f32(h_x16[i]);
      }

      std::vector<float> ref(static_cast<std::size_t>(M) * static_cast<std::size_t>(s.N));
      ops::cpu::matmul(h_x_exact.data(), h_w_dequant.data(), ref.data(), M, s.N, s.K);

      ops::cuda::DeviceBuffer d_x(h_x16.size() * sizeof(std::uint16_t));
      ops::cuda::DeviceBuffer d_y32(ref.size() * sizeof(float));
      d_x.copy_from_host(h_x16.data(), d_x.nbytes());

      ops::cuda::matmul_w8a16_f16_to_f32(d_x.as<std::uint16_t>(),
                                         d_w.as<std::int8_t>(),
                                         d_s.as<float>(),
                                         d_y32.as<float>(),
                                         M,
                                         s.N,
                                         s.K);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<float> act(ref.size());
      d_y32.copy_to_host(act.data(), d_y32.nbytes());

      float max_err = 0.0f;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(act[i] - ref[i]));
      }
      EXPECT_LE(max_err, 1e-4f)
          << "W8A16 GEMM M=" << M << " N=" << s.N << " K=" << s.K;
    }
  }
}

TEST(GemvInt8CudaTest, TinyLlamaQ8ForwardAndKvCacheParity) {
  const std::string fixture_dir = std::string(LLM_SOURCE_DIR) + "/tests/fixtures/tiny_llama";
  const std::vector<std::int32_t> prompt = {1, 42, 7, 13, 99, 200, 15, 3};

  LlamaModel model_f32 =
      LlamaModel::load(fixture_dir, /*max_seq_len=*/64, Backend::CUDA, Precision::FP32);
  LlamaModel model_f16 =
      LlamaModel::load(fixture_dir, /*max_seq_len=*/64, Backend::CUDA, Precision::FP16);
  LlamaModel model_q8 =
      LlamaModel::load(fixture_dir, /*max_seq_len=*/64, Backend::CUDA, Precision::INT8);

  EXPECT_LT(model_q8.gpu_weight_bytes(), model_f16.gpu_weight_bytes());

  ForwardOptions opts;
  opts.last_token_only = true;
  const int V = model_q8.config().vocab_size;

  const float* logits_f32 = model_f32.forward(prompt, opts);
  const float* logits_q8 = model_q8.forward(prompt, opts);

  double dot = 0.0;
  double norm_a = 0.0;
  double norm_b = 0.0;
  for (int i = 0; i < V; ++i) {
    ASSERT_TRUE(std::isfinite(logits_q8[i]));
    dot += static_cast<double>(logits_f32[i]) * static_cast<double>(logits_q8[i]);
    norm_a += static_cast<double>(logits_f32[i]) * static_cast<double>(logits_f32[i]);
    norm_b += static_cast<double>(logits_q8[i]) * static_cast<double>(logits_q8[i]);
  }
  const double cos_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
  EXPECT_GE(cos_sim, 0.995) << "TinyLlama q8 vs FP32 cosine similarity too low";

  // Verify 32-token KV-cached greedy decode matches uncached forward identically.
  constexpr int kSteps = 32;
  std::vector<std::int32_t> cached_ids;
  std::vector<std::int32_t> uncached_ids;
  cached_ids.reserve(kSteps);
  uncached_ids.reserve(kSteps);

  auto argmax = [V](const float* p) -> std::int32_t {
    return static_cast<std::int32_t>(std::max_element(p, p + V) - p);
  };

  std::int32_t cur = argmax(model_q8.prefill(prompt));
  cached_ids.push_back(cur);
  for (int step = 1; step < kSteps; ++step) {
    cur = argmax(model_q8.decode_step(cur));
    cached_ids.push_back(cur);
  }

  std::vector<std::int32_t> seq = prompt;
  for (int step = 0; step < kSteps; ++step) {
    const std::int32_t next_id = argmax(model_q8.forward(seq, opts));
    uncached_ids.push_back(next_id);
    seq.push_back(next_id);
  }
  EXPECT_EQ(cached_ids, uncached_ids);

  // Also verify W8A8 dp4a decode mode executes cleanly with finite logits.
  model_q8.set_use_dp4a(true);
  const std::int32_t dp4a_tok0 = argmax(model_q8.prefill(prompt));
  const float* dp4a_logits = model_q8.decode_step(dp4a_tok0);
  for (int i = 0; i < V; ++i) {
    ASSERT_TRUE(std::isfinite(dp4a_logits[i]));
  }
}

}  // namespace
}  // namespace llm
