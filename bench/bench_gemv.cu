#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemv.cuh"
#include "ops/cuda/gemv_int8.cuh"
#include "ops/cuda/timer.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kTeslaT4PeakBwGbS = 320.0;

struct BenchShape {
  const char* name;
  int N;
  int K;
};

void bench_shape_f32(const BenchShape& s, int warmup, int iters) {
  llm::ops::cuda::DeviceBuffer d_x(static_cast<std::size_t>(s.K) * sizeof(float));
  llm::ops::cuda::DeviceBuffer d_w(static_cast<std::size_t>(s.N) *
                                   static_cast<std::size_t>(s.K) * sizeof(float));
  llm::ops::cuda::DeviceBuffer d_y(static_cast<std::size_t>(s.N) * sizeof(float));
  d_x.zero();
  d_w.zero();

  for (int i = 0; i < warmup; ++i) {
    llm::ops::cuda::gemv_f32(
        d_x.as<float>(), d_w.as<float>(), d_y.as<float>(), s.N, s.K);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  llm::ops::cuda::GpuEventTimer timer;
  timer.start();
  for (int i = 0; i < iters; ++i) {
    llm::ops::cuda::gemv_f32(
        d_x.as<float>(), d_w.as<float>(), d_y.as<float>(), s.N, s.K);
  }
  const double avg_ms = static_cast<double>(timer.stop_ms()) / static_cast<double>(iters);

  const double bytes =
      (static_cast<double>(s.N) * static_cast<double>(s.K) + static_cast<double>(s.K) +
       static_cast<double>(s.N)) *
      sizeof(float);
  const double gb_s = bytes / (avg_ms * 1e-3) / 1e9;
  const double pct = (gb_s / kTeslaT4PeakBwGbS) * 100.0;

  std::cout << std::left << std::setw(14) << s.name << "FP32  [" << std::setw(5) << s.N
            << ", " << std::setw(4) << s.K << "]  " << std::right << std::fixed
            << std::setprecision(4) << std::setw(8) << avg_ms << " ms  "
            << std::setprecision(2) << std::setw(7) << gb_s << " GB/s (" << std::setw(5)
            << pct << "% T4 peak)\n";
}

void bench_shape_f16(const BenchShape& s, int warmup, int iters) {
  llm::ops::cuda::DeviceBuffer d_x(static_cast<std::size_t>(s.K) *
                                   sizeof(std::uint16_t));
  llm::ops::cuda::DeviceBuffer d_w(static_cast<std::size_t>(s.N) *
                                   static_cast<std::size_t>(s.K) *
                                   sizeof(std::uint16_t));
  llm::ops::cuda::DeviceBuffer d_y(static_cast<std::size_t>(s.N) *
                                   sizeof(std::uint16_t));
  d_x.zero();
  d_w.zero();

  for (int i = 0; i < warmup; ++i) {
    llm::ops::cuda::gemv_f16(d_x.as<std::uint16_t>(),
                             d_w.as<std::uint16_t>(),
                             d_y.as<std::uint16_t>(),
                             s.N,
                             s.K);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  llm::ops::cuda::GpuEventTimer timer;
  timer.start();
  for (int i = 0; i < iters; ++i) {
    llm::ops::cuda::gemv_f16(d_x.as<std::uint16_t>(),
                             d_w.as<std::uint16_t>(),
                             d_y.as<std::uint16_t>(),
                             s.N,
                             s.K);
  }
  const double avg_ms = static_cast<double>(timer.stop_ms()) / static_cast<double>(iters);

  const double bytes =
      (static_cast<double>(s.N) * static_cast<double>(s.K) + static_cast<double>(s.K) +
       static_cast<double>(s.N)) *
      sizeof(std::uint16_t);
  const double gb_s = bytes / (avg_ms * 1e-3) / 1e9;
  const double pct = (gb_s / kTeslaT4PeakBwGbS) * 100.0;

  std::cout << std::left << std::setw(14) << s.name << "FP16  [" << std::setw(5) << s.N
            << ", " << std::setw(4) << s.K << "]  " << std::right << std::fixed
            << std::setprecision(4) << std::setw(8) << avg_ms << " ms  "
            << std::setprecision(2) << std::setw(7) << gb_s << " GB/s (" << std::setw(5)
            << pct << "% T4 peak)\n";
}

void bench_shape_w8a16(const BenchShape& s, int warmup, int iters) {
  llm::ops::cuda::DeviceBuffer d_x(static_cast<std::size_t>(s.K) *
                                   sizeof(std::uint16_t));
  llm::ops::cuda::DeviceBuffer d_w(static_cast<std::size_t>(s.N) *
                                   static_cast<std::size_t>(s.K) * sizeof(std::int8_t));
  llm::ops::cuda::DeviceBuffer d_s(static_cast<std::size_t>(s.N) * sizeof(float));
  llm::ops::cuda::DeviceBuffer d_y(static_cast<std::size_t>(s.N) *
                                   sizeof(std::uint16_t));
  d_x.zero();
  d_w.zero();
  d_s.zero();

  for (int i = 0; i < warmup; ++i) {
    llm::ops::cuda::gemv_w8a16_f16(d_x.as<std::uint16_t>(),
                                   d_w.as<std::int8_t>(),
                                   d_s.as<float>(),
                                   d_y.as<std::uint16_t>(),
                                   s.N,
                                   s.K);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  llm::ops::cuda::GpuEventTimer timer;
  timer.start();
  for (int i = 0; i < iters; ++i) {
    llm::ops::cuda::gemv_w8a16_f16(d_x.as<std::uint16_t>(),
                                   d_w.as<std::int8_t>(),
                                   d_s.as<float>(),
                                   d_y.as<std::uint16_t>(),
                                   s.N,
                                   s.K);
  }
  const double avg_ms = static_cast<double>(timer.stop_ms()) / static_cast<double>(iters);

  const double bytes =
      static_cast<double>(s.N) * static_cast<double>(s.K) * sizeof(std::int8_t) +
      static_cast<double>(s.N) * sizeof(float) +
      (static_cast<double>(s.K) + static_cast<double>(s.N)) * sizeof(std::uint16_t);
  const double gb_s = bytes / (avg_ms * 1e-3) / 1e9;
  const double pct = (gb_s / kTeslaT4PeakBwGbS) * 100.0;

  std::cout << std::left << std::setw(14) << s.name << "W8A16 [" << std::setw(5) << s.N
            << ", " << std::setw(4) << s.K << "]  " << std::right << std::fixed
            << std::setprecision(4) << std::setw(8) << avg_ms << " ms  "
            << std::setprecision(2) << std::setw(7) << gb_s << " GB/s (" << std::setw(5)
            << pct << "% T4 peak)\n";
}

void bench_shape_dp4a(const BenchShape& s, int warmup, int iters) {
  llm::ops::cuda::DeviceBuffer d_x(static_cast<std::size_t>(s.K) *
                                   sizeof(std::uint16_t));
  llm::ops::cuda::DeviceBuffer d_w(static_cast<std::size_t>(s.N) *
                                   static_cast<std::size_t>(s.K) * sizeof(std::int8_t));
  llm::ops::cuda::DeviceBuffer d_s(static_cast<std::size_t>(s.N) * sizeof(float));
  llm::ops::cuda::DeviceBuffer d_x_q(static_cast<std::size_t>(s.K) * sizeof(std::int8_t));
  llm::ops::cuda::DeviceBuffer d_x_scale(sizeof(float));
  llm::ops::cuda::DeviceBuffer d_y(static_cast<std::size_t>(s.N) *
                                   sizeof(std::uint16_t));
  d_x.zero();
  d_w.zero();
  d_s.zero();

  for (int i = 0; i < warmup; ++i) {
    llm::ops::cuda::gemv_w8a8_dp4a_f16(d_x.as<std::uint16_t>(),
                                       d_w.as<std::int8_t>(),
                                       d_s.as<float>(),
                                       d_y.as<std::uint16_t>(),
                                       d_x_q.as<std::int8_t>(),
                                       d_x_scale.as<float>(),
                                       s.N,
                                       s.K);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  llm::ops::cuda::GpuEventTimer timer;
  timer.start();
  for (int i = 0; i < iters; ++i) {
    llm::ops::cuda::gemv_w8a8_dp4a_f16(d_x.as<std::uint16_t>(),
                                       d_w.as<std::int8_t>(),
                                       d_s.as<float>(),
                                       d_y.as<std::uint16_t>(),
                                       d_x_q.as<std::int8_t>(),
                                       d_x_scale.as<float>(),
                                       s.N,
                                       s.K);
  }
  const double avg_ms = static_cast<double>(timer.stop_ms()) / static_cast<double>(iters);

  const double bytes =
      static_cast<double>(s.N) * static_cast<double>(s.K) * sizeof(std::int8_t) +
      static_cast<double>(s.N) * sizeof(float) +
      (static_cast<double>(s.K) + static_cast<double>(s.N)) * sizeof(std::uint16_t);
  const double gb_s = bytes / (avg_ms * 1e-3) / 1e9;
  const double pct = (gb_s / kTeslaT4PeakBwGbS) * 100.0;

  std::cout << std::left << std::setw(14) << s.name << "DP4A  [" << std::setw(5) << s.N
            << ", " << std::setw(4) << s.K << "]  " << std::right << std::fixed
            << std::setprecision(4) << std::setw(8) << avg_ms << " ms  "
            << std::setprecision(2) << std::setw(7) << gb_s << " GB/s (" << std::setw(5)
            << pct << "% T4 peak)\n";
}

}  // namespace

int main() {
  const BenchShape shapes[] = {
      {"k/v_proj", 256, 2048},
      {"q/o_proj", 2048, 2048},
      {"gate/up_proj", 5632, 2048},
      {"down_proj", 2048, 5632},
      {"lm_head", 32000, 2048},
  };

  constexpr int kWarmup = 20;
  constexpr int kIters = 200;

  std::cout << "=== Standalone Vectorized GEMV Microbenchmark (TinyLlama-1.1B Shapes) ===\n";
  for (const auto& s : shapes) {
    bench_shape_f32(s, kWarmup, kIters);
  }
  std::cout << "\n";
  for (const auto& s : shapes) {
    bench_shape_f16(s, kWarmup, kIters);
  }
  std::cout << "\n";
  for (const auto& s : shapes) {
    bench_shape_w8a16(s, kWarmup, kIters);
  }
  std::cout << "\n";
  for (const auto& s : shapes) {
    bench_shape_dp4a(s, kWarmup, kIters);
  }
  return 0;
}
