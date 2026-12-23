#include <gtest/gtest.h>

#include "core/safetensors.hpp"
#include "ops/cpu/ops.hpp"
#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemv.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace llm {
namespace {

struct ShapeCase {
  int N;
  int K;
};

void check_gemv_shape(int N, int K) {
  std::vector<float> h_x(static_cast<std::size_t>(K));
  std::vector<float> h_w(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
  for (int k = 0; k < K; ++k) {
    h_x[static_cast<std::size_t>(k)] = std::sin(static_cast<float>(k) * 0.17f) * 0.5f;
  }
  for (std::size_t i = 0; i < h_w.size(); ++i) {
    h_w[i] = std::cos(static_cast<float>(i % 997u) * 0.031f) * 0.05f;
  }

  std::vector<float> ref_f32(static_cast<std::size_t>(N), 0.0f);
  ops::cpu::matmul(h_x.data(), h_w.data(), ref_f32.data(), 1, N, K);

  // FP32 GEMV
  ops::cuda::DeviceBuffer d_x32(h_x.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_w32(h_w.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_y32(static_cast<std::size_t>(N) * sizeof(float));
  d_x32.copy_from_host(h_x.data(), d_x32.nbytes());
  d_w32.copy_from_host(h_w.data(), d_w32.nbytes());

  ops::cuda::gemv_f32(d_x32.as<float>(), d_w32.as<float>(), d_y32.as<float>(), N, K);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> act_f32(static_cast<std::size_t>(N));
  d_y32.copy_to_host(act_f32.data(), d_y32.nbytes());

  const float tol_f32 = (K >= 1024) ? 1e-4f : 1e-5f;
  float max_err_f32 = 0.0f;
  for (int n = 0; n < N; ++n) {
    max_err_f32 =
        std::max(max_err_f32, std::fabs(act_f32[static_cast<std::size_t>(n)] -
                                        ref_f32[static_cast<std::size_t>(n)]));
  }
  EXPECT_LE(max_err_f32, tol_f32) << "FP32 GEMV shape N=" << N << " K=" << K;

  // FP16 GEMV (both FP16 output and FP32 output)
  std::vector<std::uint16_t> h_x16(h_x.size());
  std::vector<std::uint16_t> h_w16(h_w.size());
  for (std::size_t i = 0; i < h_x.size(); ++i) {
    h_x16[i] = f32_to_f16(h_x[i]);
  }
  for (std::size_t i = 0; i < h_w.size(); ++i) {
    h_w16[i] = f32_to_f16(h_w[i]);
  }

  ops::cuda::DeviceBuffer d_x16(h_x16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_w16(h_w16.size() * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_y16(static_cast<std::size_t>(N) * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_y16_f32(static_cast<std::size_t>(N) * sizeof(float));
  d_x16.copy_from_host(h_x16.data(), d_x16.nbytes());
  d_w16.copy_from_host(h_w16.data(), d_w16.nbytes());

  ops::cuda::gemv_f16(
      d_x16.as<std::uint16_t>(), d_w16.as<std::uint16_t>(), d_y16.as<std::uint16_t>(), N, K);
  ops::cuda::gemv_f16_to_f32(
      d_x16.as<std::uint16_t>(), d_w16.as<std::uint16_t>(), d_y16_f32.as<float>(), N, K);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<std::uint16_t> act_y16_bits(static_cast<std::size_t>(N));
  std::vector<float> act_y16_f32(static_cast<std::size_t>(N));
  d_y16.copy_to_host(act_y16_bits.data(), d_y16.nbytes());
  d_y16_f32.copy_to_host(act_y16_f32.data(), d_y16_f32.nbytes());

  float max_err_f16 = 0.0f;
  float max_err_f16_f32 = 0.0f;
  for (int n = 0; n < N; ++n) {
    const float r = ref_f32[static_cast<std::size_t>(n)];
    max_err_f16 = std::max(
        max_err_f16, std::fabs(f16_to_f32(act_y16_bits[static_cast<std::size_t>(n)]) - r));
    max_err_f16_f32 =
        std::max(max_err_f16_f32, std::fabs(act_y16_f32[static_cast<std::size_t>(n)] - r));
  }
  EXPECT_LE(max_err_f16, 5e-3f) << "FP16->FP16 GEMV shape N=" << N << " K=" << K;
  EXPECT_LE(max_err_f16_f32, 5e-3f) << "FP16->FP32 GEMV shape N=" << N << " K=" << K;
}

TEST(GemvCudaTest, MatchesCpuAcrossTinyLlamaProjectionShapes) {
  const ShapeCase cases[] = {
      {256, 2048},    // k_proj, v_proj
      {2048, 2048},   // q_proj, o_proj
      {5632, 2048},   // gate_proj, up_proj
      {2048, 5632},   // down_proj
      {32000, 2048},  // lm_head
  };
  for (const auto& c : cases) {
    check_gemv_shape(c.N, c.K);
  }
}

TEST(GemvCudaTest, HandlesOddAndNonMultipleOfEightEdgeShapes) {
  const ShapeCase cases[] = {
      {1, 1},
      {13, 67},
      {257, 131},
      {1025, 256},
  };
  for (const auto& c : cases) {
    check_gemv_shape(c.N, c.K);
  }
}

}  // namespace
}  // namespace llm
