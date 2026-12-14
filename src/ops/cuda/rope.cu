#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/ops.cuh"

#include <cmath>
#include <stdexcept>

namespace llm::ops::cuda {

namespace {

__global__ void rope_tensor_kernel(float* __restrict__ tensor,
                                   int seq_len,
                                   int n_heads,
                                   int head_dim,
                                   int pos_offset,
                                   double theta) {
  const int half = head_dim / 2;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(seq_len) *
                            static_cast<std::size_t>(n_heads) *
                            static_cast<std::size_t>(half);
  if (idx >= total) {
    return;
  }

  const int i = static_cast<int>(idx % static_cast<std::size_t>(half));
  const std::size_t rem = idx / static_cast<std::size_t>(half);
  const int h = static_cast<int>(rem % static_cast<std::size_t>(n_heads));
  const int t = static_cast<int>(rem / static_cast<std::size_t>(n_heads));

  const int pos = pos_offset + t;
  const double exponent =
      static_cast<double>(2 * i) / static_cast<double>(head_dim);
  const double inv_freq = 1.0 / pow(theta, exponent);
  const double angle = static_cast<double>(pos) * inv_freq;
  const float cos_val = static_cast<float>(cos(angle));
  const float sin_val = static_cast<float>(sin(angle));

  const std::size_t head_offset =
      (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
       static_cast<std::size_t>(h)) *
      static_cast<std::size_t>(head_dim);
  float* vec = tensor + head_offset;

  const float x0 = vec[i];
  const float x1 = vec[i + half];
  // HuggingFace half-split RoPE: x * cos + rotate_half(x) * sin
  vec[i] = x0 * cos_val - x1 * sin_val;
  vec[i + half] = x1 * cos_val + x0 * sin_val;
}

void launch_rope_tensor(float* d_tensor,
                        int seq_len,
                        int n_heads,
                        int head_dim,
                        int pos_offset,
                        double theta) {
  if (d_tensor == nullptr || seq_len == 0) {
    return;
  }
  constexpr int kThreads = 256;
  const std::size_t total = static_cast<std::size_t>(seq_len) *
                            static_cast<std::size_t>(n_heads) *
                            static_cast<std::size_t>(head_dim / 2);
  const unsigned int blocks =
      static_cast<unsigned int>(ceil_div_size(total, kThreads));
  rope_tensor_kernel<<<blocks, kThreads>>>(
      d_tensor, seq_len, n_heads, head_dim, pos_offset, theta);
  CUDA_CHECK_LAST();
}

}  // namespace

void rope(float* d_q,
          float* d_k,
          int seq_len,
          int n_heads,
          int n_kv_heads,
          int head_dim,
          int pos_offset,
          float rope_theta) {
  if (seq_len < 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (head_dim % 2) != 0 || pos_offset < 0 || rope_theta <= 0.0f) {
    throw std::invalid_argument("cuda::rope: invalid dimensions or parameters");
  }
  if (seq_len == 0) {
    return;
  }

  const double theta = static_cast<double>(rope_theta);
  launch_rope_tensor(d_q, seq_len, n_heads, head_dim, pos_offset, theta);
  launch_rope_tensor(d_k, seq_len, n_kv_heads, head_dim, pos_offset, theta);
}

}  // namespace llm::ops::cuda
