#include <gtest/gtest.h>

#include "core/safetensors.hpp"
#include "ops/cpu/ops.hpp"
#include "ops/cuda/cublas_ablation.cuh"
#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemm.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace llm {
namespace {

void check_gemm_shape(int M, int N, int K, bool check_cpu) {
  const std::size_t mn = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
  std::vector<float> h_x(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
  std::vector<float> h_w(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
  for (std::size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = std::sin(static_cast<float>(i % 1021u) * 0.09f) * 0.25f;
  }
  for (std::size_t i = 0; i < h_w.size(); ++i) {
    h_w[i] = std::cos(static_cast<float>(i % 997u) * 0.05f) * 0.125f;
  }

  ops::cuda::DeviceBuffer d_x32(h_x.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_w32(h_w.size() * sizeof(float));
  ops::cuda::DeviceBuffer d_y32_custom(mn * sizeof(float));
  ops::cuda::DeviceBuffer d_y32_cublas(mn * sizeof(float));
  d_x32.copy_from_host(h_x.data(), d_x32.nbytes());
  d_w32.copy_from_host(h_w.data(), d_w32.nbytes());

  ops::cuda::gemm_f32(
      d_x32.as<float>(), d_w32.as<float>(), d_y32_custom.as<float>(), M, N, K);
  ops::cuda::cublas_matmul_f32(
      d_x32.as<float>(), d_w32.as<float>(), d_y32_cublas.as<float>(), M, N, K);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> custom_f32(mn);
  std::vector<float> cublas_f32(mn);
  d_y32_custom.copy_to_host(custom_f32.data(), d_y32_custom.nbytes());
  d_y32_cublas.copy_to_host(cublas_f32.data(), d_y32_cublas.nbytes());

  float max_err_vs_cublas = 0.0f;
  for (std::size_t i = 0; i < custom_f32.size(); ++i) {
    max_err_vs_cublas =
        std::max(max_err_vs_cublas, std::fabs(custom_f32[i] - cublas_f32[i]));
  }
  EXPECT_LE(max_err_vs_cublas, 1e-4f)
      << "FP32 GEMM vs cuBLAS shape M=" << M << " N=" << N << " K=" << K;

  if (check_cpu) {
    std::vector<float> ref_cpu(mn, 0.0f);
    ops::cpu::matmul(h_x.data(), h_w.data(), ref_cpu.data(), M, N, K);
    float max_err_cpu = 0.0f;
    for (std::size_t i = 0; i < custom_f32.size(); ++i) {
      max_err_cpu = std::max(max_err_cpu, std::fabs(custom_f32[i] - ref_cpu[i]));
    }
    EXPECT_LE(max_err_cpu, 1e-4f)
        << "FP32 GEMM vs CPU shape M=" << M << " N=" << N << " K=" << K;
  }

  // FP16 GEMM (FP16->FP16 and FP16->FP32) vs FP32 cuBLAS reference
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
  ops::cuda::DeviceBuffer d_y16_custom(mn * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_y16_cublas(mn * sizeof(std::uint16_t));
  ops::cuda::DeviceBuffer d_y16_f32(mn * sizeof(float));
  d_x16.copy_from_host(h_x16.data(), d_x16.nbytes());
  d_w16.copy_from_host(h_w16.data(), d_w16.nbytes());

  ops::cuda::gemm_f16(d_x16.as<std::uint16_t>(),
                      d_w16.as<std::uint16_t>(),
                      d_y16_custom.as<std::uint16_t>(),
                      M,
                      N,
                      K);
  ops::cuda::cublas_matmul_f16(d_x16.as<std::uint16_t>(),
                               d_w16.as<std::uint16_t>(),
                               d_y16_cublas.as<std::uint16_t>(),
                               M,
                               N,
                               K);
  ops::cuda::gemm_f16_to_f32(d_x16.as<std::uint16_t>(),
                             d_w16.as<std::uint16_t>(),
                             d_y16_f32.as<float>(),
                             M,
                             N,
                             K);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<std::uint16_t> y16_custom_bits(mn);
  std::vector<std::uint16_t> y16_cublas_bits(mn);
  std::vector<float> y16_f32(mn);
  d_y16_custom.copy_to_host(y16_custom_bits.data(), d_y16_custom.nbytes());
  d_y16_cublas.copy_to_host(y16_cublas_bits.data(), d_y16_cublas.nbytes());
  d_y16_f32.copy_to_host(y16_f32.data(), d_y16_f32.nbytes());

  float max_err_f16 = 0.0f;
  float max_err_f16_f32 = 0.0f;
  float max_err_f16_cublas = 0.0f;
  for (std::size_t i = 0; i < cublas_f32.size(); ++i) {
    const float c16 = f16_to_f32(y16_custom_bits[i]);
    const float b16 = f16_to_f32(y16_cublas_bits[i]);
    max_err_f16 = std::max(max_err_f16, std::fabs(c16 - cublas_f32[i]));
    max_err_f16_f32 = std::max(max_err_f16_f32, std::fabs(y16_f32[i] - cublas_f32[i]));
    max_err_f16_cublas = std::max(max_err_f16_cublas, std::fabs(c16 - b16));
  }
  EXPECT_LE(max_err_f16, 5e-3f) << "FP16->FP16 GEMM shape M=" << M << " N=" << N << " K=" << K;
  EXPECT_LE(max_err_f16_f32, 5e-3f)
      << "FP16->FP32 GEMM shape M=" << M << " N=" << N << " K=" << K;
  EXPECT_LE(max_err_f16_cublas, 5e-3f)
      << "FP16 custom vs cuBLAS shape M=" << M << " N=" << N << " K=" << K;
}

TEST(GemmCudaTest, MatchesCpuAndCublasAcrossPrefillLengths) {
  const int prompt_lens[] = {1, 7, 32, 64, 128, 512};
  for (int M : prompt_lens) {
    check_gemm_shape(M, 131, 67, /*check_cpu=*/(M <= 64));
    check_gemm_shape(M, 256, 256, /*check_cpu=*/false);
  }
}

TEST(GemmCudaTest, CublasAblationToggleWorksCleanly) {
  EXPECT_FALSE(ops::cuda::use_cublas_ablation());
  ops::cuda::set_use_cublas_ablation(true);
  EXPECT_TRUE(ops::cuda::use_cublas_ablation());
  ops::cuda::set_use_cublas_ablation(false);
  EXPECT_FALSE(ops::cuda::use_cublas_ablation());
}

}  // namespace
}  // namespace llm
