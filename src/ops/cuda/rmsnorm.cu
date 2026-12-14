#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/ops.cuh"

#include <cmath>
#include <stdexcept>

namespace llm::ops::cuda {

namespace {

constexpr int kRmsNormThreads = 256;

__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ weight,
                               float* __restrict__ out,
                               int hidden_size,
                               float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  const float* x_row =
      x + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_size);
  float* out_row =
      out + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_size);

  double local_sum = 0.0;
  for (int i = tid; i < hidden_size; i += kRmsNormThreads) {
    const double v = static_cast<double>(x_row[i]);
    local_sum += v * v;
  }

  __shared__ double sdata[kRmsNormThreads];
  sdata[tid] = local_sum;
  __syncthreads();

  for (int stride = kRmsNormThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sdata[tid] += sdata[tid + stride];
    }
    __syncthreads();
  }

  __shared__ float s_inv_rms;
  if (tid == 0) {
    const double mean_sq = sdata[0] / static_cast<double>(hidden_size);
    s_inv_rms = static_cast<float>(1.0 / sqrt(mean_sq + static_cast<double>(eps)));
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;
  for (int i = tid; i < hidden_size; i += kRmsNormThreads) {
    out_row[i] = x_row[i] * inv_rms * weight[i];
  }
}

}  // namespace

void rmsnorm(const float* d_x,
             const float* d_weight,
             float* d_out,
             int seq_len,
             int hidden_size,
             float eps) {
  if (seq_len < 0 || hidden_size <= 0 || eps <= 0.0f) {
    throw std::invalid_argument("cuda::rmsnorm: invalid dimensions or eps");
  }
  if (seq_len == 0) {
    return;
  }

  rmsnorm_kernel<<<static_cast<unsigned int>(seq_len), kRmsNormThreads>>>(
      d_x, d_weight, d_out, hidden_size, eps);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
