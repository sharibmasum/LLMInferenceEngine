#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/fused_ops.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace llm::ops::cuda {

namespace {

constexpr int kWarpSize = 32;
constexpr int kFusedNormThreads = 256;
constexpr int kFusedNormWarps = kFusedNormThreads / kWarpSize;  // 8

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

template <typename T>
__device__ __forceinline__ float to_f32(T val) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(val);
  } else {
    return val;
  }
}

template <typename T>
__device__ __forceinline__ T from_f32(float val) {
  if constexpr (std::is_same_v<T, __half>) {
    return __float2half_rn(val);
  } else {
    return val;
  }
}

// -----------------------------------------------------------------------------
// Fused Residual Add + RMSNorm
// -----------------------------------------------------------------------------

template <typename T>
__global__ void fused_residual_rmsnorm_kernel(T* __restrict__ x_inout,
                                              const T* __restrict__ residual,
                                              const T* __restrict__ weight,
                                              T* __restrict__ norm_out,
                                              int hidden_size,
                                              float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);

  T* x_row =
      x_inout + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_size);
  const T* r_row =
      residual + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_size);
  T* out_row =
      norm_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_size);

  double local_sum = 0.0;
  for (int i = tid; i < hidden_size; i += kFusedNormThreads) {
    const float sum = to_f32(x_row[i]) + to_f32(r_row[i]);
    const T updated = from_f32<T>(sum);
    x_row[i] = updated;
    const double v = static_cast<double>(to_f32(updated));
    local_sum += v * v;
  }

  local_sum = warp_reduce_sum_f64(local_sum);
  __shared__ double warp_sums[kFusedNormWarps];
  if (lane == 0) {
    warp_sums[warp_id] = local_sum;
  }
  __syncthreads();

  __shared__ float s_inv_rms;
  if (warp_id == 0) {
    double total = (lane < kFusedNormWarps) ? warp_sums[lane] : 0.0;
    total = warp_reduce_sum_f64(total);
    if (lane == 0) {
      s_inv_rms = static_cast<float>(
          1.0 / sqrt(total / static_cast<double>(hidden_size) + static_cast<double>(eps)));
    }
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;
  for (int i = tid; i < hidden_size; i += kFusedNormThreads) {
    const float val = to_f32(x_row[i]) * inv_rms * to_f32(weight[i]);
    out_row[i] = from_f32<T>(val);
  }
}

// -----------------------------------------------------------------------------
// Fused RoPE + KV-Cache Append
// -----------------------------------------------------------------------------

template <typename T>
__global__ void fused_rope_kv_append_kernel(T* __restrict__ q,
                                            const T* __restrict__ k_in,
                                            const T* __restrict__ v_in,
                                            T* __restrict__ k_cache_layer,
                                            T* __restrict__ v_cache_layer,
                                            int seq_len,
                                            int n_heads,
                                            int n_kv_heads,
                                            int head_dim,
                                            int pos_offset,
                                            float rope_theta) {
  const int half_dim = head_dim / 2;
  const std::size_t q_pairs = static_cast<std::size_t>(seq_len) *
                              static_cast<std::size_t>(n_heads) *
                              static_cast<std::size_t>(half_dim);
  const std::size_t kv_pairs = static_cast<std::size_t>(seq_len) *
                               static_cast<std::size_t>(n_kv_heads) *
                               static_cast<std::size_t>(half_dim);
  const std::size_t total = q_pairs + kv_pairs;

  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }

  if (idx < q_pairs) {
    const int i = static_cast<int>(idx % static_cast<std::size_t>(half_dim));
    const std::size_t rem = idx / static_cast<std::size_t>(half_dim);
    const int h = static_cast<int>(rem % static_cast<std::size_t>(n_heads));
    const int t = static_cast<int>(rem / static_cast<std::size_t>(n_heads));

    const double pos = static_cast<double>(pos_offset + t);
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
    const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta), exponent);
    const double angle = pos * inv_freq;
    const float c = static_cast<float>(cos(angle));
    const float s = static_cast<float>(sin(angle));

    T* q_vec = q + (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_heads) +
                    static_cast<std::size_t>(h)) *
                       static_cast<std::size_t>(head_dim);
    const float x0 = to_f32(q_vec[i]);
    const float x1 = to_f32(q_vec[i + half_dim]);
    q_vec[i] = from_f32<T>(x0 * c - x1 * s);
    q_vec[i + half_dim] = from_f32<T>(x1 * c + x0 * s);
  } else {
    const std::size_t kidx = idx - q_pairs;
    const int i = static_cast<int>(kidx % static_cast<std::size_t>(half_dim));
    const std::size_t rem = kidx / static_cast<std::size_t>(half_dim);
    const int kv_h = static_cast<int>(rem % static_cast<std::size_t>(n_kv_heads));
    const int t = static_cast<int>(rem / static_cast<std::size_t>(n_kv_heads));

    const double pos = static_cast<double>(pos_offset + t);
    const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
    const double inv_freq = 1.0 / pow(static_cast<double>(rope_theta), exponent);
    const double angle = pos * inv_freq;
    const float c = static_cast<float>(cos(angle));
    const float s = static_cast<float>(sin(angle));

    const std::size_t src_off =
        (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_kv_heads) +
         static_cast<std::size_t>(kv_h)) *
        static_cast<std::size_t>(head_dim);
    const std::size_t dst_off =
        (static_cast<std::size_t>(pos_offset + t) *
             static_cast<std::size_t>(n_kv_heads) +
         static_cast<std::size_t>(kv_h)) *
        static_cast<std::size_t>(head_dim);

    const float k0 = to_f32(k_in[src_off + i]);
    const float k1 = to_f32(k_in[src_off + i + half_dim]);
    k_cache_layer[dst_off + i] = from_f32<T>(k0 * c - k1 * s);
    k_cache_layer[dst_off + i + half_dim] = from_f32<T>(k1 * c + k0 * s);

    v_cache_layer[dst_off + i] = v_in[src_off + i];
    v_cache_layer[dst_off + i + half_dim] = v_in[src_off + i + half_dim];
  }
}

// -----------------------------------------------------------------------------
// Vectorized SwiGLU
// -----------------------------------------------------------------------------

__device__ __forceinline__ float silu_mul(float g, float u) {
  return (g / (1.0f + expf(-g))) * u;
}

__global__ void fused_swiglu_f32_vec4_kernel(const float4* __restrict__ gate,
                                             const float4* __restrict__ up,
                                             float4* __restrict__ out,
                                             std::size_t n_vec) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec) {
    return;
  }
  const float4 g = gate[idx];
  const float4 u = up[idx];
  float4 r;
  r.x = silu_mul(g.x, u.x);
  r.y = silu_mul(g.y, u.y);
  r.z = silu_mul(g.z, u.z);
  r.w = silu_mul(g.w, u.w);
  out[idx] = r;
}

__global__ void fused_swiglu_f16_vec8_kernel(const float4* __restrict__ gate,
                                             const float4* __restrict__ up,
                                             float4* __restrict__ out,
                                             std::size_t n_vec) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_vec) {
    return;
  }
  const float4 gv = gate[idx];
  const float4 uv = up[idx];
  const __half2* gh = reinterpret_cast<const __half2*>(&gv);
  const __half2* uh = reinterpret_cast<const __half2*>(&uv);

  float4 rv;
  __half2* rh = reinterpret_cast<__half2*>(&rv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 gf = __half22float2(gh[i]);
    const float2 uf = __half22float2(uh[i]);
    rh[i] = __floats2half2_rn(silu_mul(gf.x, uf.x), silu_mul(gf.y, uf.y));
  }
  out[idx] = rv;
}

template <typename T>
__global__ void fused_swiglu_scalar_kernel(const T* __restrict__ gate,
                                           const T* __restrict__ up,
                                           T* __restrict__ out,
                                           std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) {
    return;
  }
  out[idx] = from_f32<T>(silu_mul(to_f32(gate[idx]), to_f32(up[idx])));
}

}  // namespace

void fused_residual_rmsnorm_f32(float* d_x_inout,
                                const float* d_residual,
                                const float* d_weight,
                                float* d_norm_out,
                                int seq_len,
                                int hidden_size,
                                float eps) {
  if (seq_len < 0 || hidden_size <= 0 || eps < 0.0f) {
    throw std::invalid_argument("cuda::fused_residual_rmsnorm_f32: invalid arguments");
  }
  if (seq_len == 0) {
    return;
  }
  fused_residual_rmsnorm_kernel<float>
      <<<static_cast<unsigned int>(seq_len), kFusedNormThreads>>>(
          d_x_inout, d_residual, d_weight, d_norm_out, hidden_size, eps);
  CUDA_CHECK_LAST();
}

void fused_residual_rmsnorm_f16(std::uint16_t* d_x_inout,
                                const std::uint16_t* d_residual,
                                const std::uint16_t* d_weight,
                                std::uint16_t* d_norm_out,
                                int seq_len,
                                int hidden_size,
                                float eps) {
  if (seq_len < 0 || hidden_size <= 0 || eps < 0.0f) {
    throw std::invalid_argument("cuda::fused_residual_rmsnorm_f16: invalid arguments");
  }
  if (seq_len == 0) {
    return;
  }
  fused_residual_rmsnorm_kernel<__half>
      <<<static_cast<unsigned int>(seq_len), kFusedNormThreads>>>(
          reinterpret_cast<__half*>(d_x_inout),
          reinterpret_cast<const __half*>(d_residual),
          reinterpret_cast<const __half*>(d_weight),
          reinterpret_cast<__half*>(d_norm_out),
          hidden_size,
          eps);
  CUDA_CHECK_LAST();
}

void fused_rope_kv_append_f32(float* d_q,
                              const float* d_k_in,
                              const float* d_v_in,
                              float* d_k_cache_layer,
                              float* d_v_cache_layer,
                              int seq_len,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim,
                              int pos_offset,
                              float rope_theta) {
  if (seq_len < 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (head_dim % 2) != 0 || pos_offset < 0 || rope_theta <= 0.0f) {
    throw std::invalid_argument("cuda::fused_rope_kv_append_f32: invalid arguments");
  }
  if (seq_len == 0) {
    return;
  }
  const std::size_t total = static_cast<std::size_t>(seq_len) *
                            static_cast<std::size_t>(n_heads + n_kv_heads) *
                            static_cast<std::size_t>(head_dim / 2);
  constexpr std::size_t kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>(ceil_div_size(total, kThreads));
  fused_rope_kv_append_kernel<float><<<blocks, kThreads>>>(d_q,
                                                           d_k_in,
                                                           d_v_in,
                                                           d_k_cache_layer,
                                                           d_v_cache_layer,
                                                           seq_len,
                                                           n_heads,
                                                           n_kv_heads,
                                                           head_dim,
                                                           pos_offset,
                                                           rope_theta);
  CUDA_CHECK_LAST();
}

void fused_rope_kv_append_f16(std::uint16_t* d_q,
                              const std::uint16_t* d_k_in,
                              const std::uint16_t* d_v_in,
                              std::uint16_t* d_k_cache_layer,
                              std::uint16_t* d_v_cache_layer,
                              int seq_len,
                              int n_heads,
                              int n_kv_heads,
                              int head_dim,
                              int pos_offset,
                              float rope_theta) {
  if (seq_len < 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
      (head_dim % 2) != 0 || pos_offset < 0 || rope_theta <= 0.0f) {
    throw std::invalid_argument("cuda::fused_rope_kv_append_f16: invalid arguments");
  }
  if (seq_len == 0) {
    return;
  }
  const std::size_t total = static_cast<std::size_t>(seq_len) *
                            static_cast<std::size_t>(n_heads + n_kv_heads) *
                            static_cast<std::size_t>(head_dim / 2);
  constexpr std::size_t kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>(ceil_div_size(total, kThreads));
  fused_rope_kv_append_kernel<__half><<<blocks, kThreads>>>(
      reinterpret_cast<__half*>(d_q),
      reinterpret_cast<const __half*>(d_k_in),
      reinterpret_cast<const __half*>(d_v_in),
      reinterpret_cast<__half*>(d_k_cache_layer),
      reinterpret_cast<__half*>(d_v_cache_layer),
      seq_len,
      n_heads,
      n_kv_heads,
      head_dim,
      pos_offset,
      rope_theta);
  CUDA_CHECK_LAST();
}

void fused_swiglu_f32(const float* d_gate,
                      const float* d_up,
                      float* d_out,
                      std::size_t n) {
  if (n == 0) {
    return;
  }
  constexpr std::size_t kThreads = 256;
  if ((n % 4u) == 0u && is_aligned_16(d_gate) && is_aligned_16(d_up) &&
      is_aligned_16(d_out)) {
    const std::size_t n_vec = n / 4u;
    const unsigned int blocks =
        static_cast<unsigned int>(ceil_div_size(n_vec, kThreads));
    fused_swiglu_f32_vec4_kernel<<<blocks, kThreads>>>(
        reinterpret_cast<const float4*>(d_gate),
        reinterpret_cast<const float4*>(d_up),
        reinterpret_cast<float4*>(d_out),
        n_vec);
  } else {
    const unsigned int blocks = static_cast<unsigned int>(ceil_div_size(n, kThreads));
    fused_swiglu_scalar_kernel<float><<<blocks, kThreads>>>(d_gate, d_up, d_out, n);
  }
  CUDA_CHECK_LAST();
}

void fused_swiglu_f16(const std::uint16_t* d_gate,
                      const std::uint16_t* d_up,
                      std::uint16_t* d_out,
                      std::size_t n) {
  if (n == 0) {
    return;
  }
  constexpr std::size_t kThreads = 256;
  if ((n % 8u) == 0u && is_aligned_16(d_gate) && is_aligned_16(d_up) &&
      is_aligned_16(d_out)) {
    const std::size_t n_vec = n / 8u;
    const unsigned int blocks =
        static_cast<unsigned int>(ceil_div_size(n_vec, kThreads));
    fused_swiglu_f16_vec8_kernel<<<blocks, kThreads>>>(
        reinterpret_cast<const float4*>(d_gate),
        reinterpret_cast<const float4*>(d_up),
        reinterpret_cast<float4*>(d_out),
        n_vec);
  } else {
    const unsigned int blocks = static_cast<unsigned int>(ceil_div_size(n, kThreads));
    fused_swiglu_scalar_kernel<__half><<<blocks, kThreads>>>(
        reinterpret_cast<const __half*>(d_gate),
        reinterpret_cast<const __half*>(d_up),
        reinterpret_cast<__half*>(d_out),
        n);
  }
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
