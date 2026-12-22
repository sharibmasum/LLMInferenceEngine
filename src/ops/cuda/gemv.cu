#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemv.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace llm::ops::cuda {

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = kWarpSize * kWarpsPerBlock;  // 128 threads/block

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float dot_half8(float4 xv, float4 wv) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  const __half2* wh = reinterpret_cast<const __half2*>(&wv);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __half22float2(xh[i]);
    const float2 wf = __half22float2(wh[i]);
    acc = fmaf(xf.x, wf.x, acc);
    acc = fmaf(xf.y, wf.y, acc);
  }
  return acc;
}

__device__ __forceinline__ float dot_float4(float4 xv, float4 wv) {
  float acc = xv.x * wv.x;
  acc = fmaf(xv.y, wv.y, acc);
  acc = fmaf(xv.z, wv.z, acc);
  acc = fmaf(xv.w, wv.w, acc);
  return acc;
}

bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

// -----------------------------------------------------------------------------
// FP32 GEMV Kernels
// -----------------------------------------------------------------------------

// Large-N vectorized FP32 GEMV: 4 warps/block, 2 rows/warp (8 rows/block).
// Shares x loads across two output rows to halve L1/L2 traffic on x and increase ILP.
__global__ void gemv_f32_vec4_2row_kernel(const float* __restrict__ x,
                                          const float* __restrict__ w,
                                          float* __restrict__ y,
                                          int N,
                                          int K) {
  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int row0 = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has_row1 = (row1 < N);

  const int k_vec = K / 4;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const float4* w0 =
      reinterpret_cast<const float4*>(w + static_cast<std::size_t>(row0) * K);
  const float4* w1 =
      has_row1 ? reinterpret_cast<const float4*>(w + static_cast<std::size_t>(row1) * K)
               : nullptr;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int i = lane; i < k_vec; i += kWarpSize) {
    const float4 xv = __ldg(x4 + i);
    acc0 += dot_float4(xv, __ldg(w0 + i));
    if (has_row1) {
      acc1 += dot_float4(xv, __ldg(w1 + i));
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has_row1) {
    acc1 = warp_reduce_sum(acc1);
  }
  if (lane == 0) {
    y[row0] = acc0;
    if (has_row1) {
      y[row1] = acc1;
    }
  }
}

// Small-N vectorized FP32 GEMV: 1 row/block, 4 warps cooperatively reducing K.
// Keeps all 40 SMs on T4 saturated even when N = 256 (k_proj / v_proj).
__global__ void gemv_f32_vec4_1row_block_kernel(const float* __restrict__ x,
                                                const float* __restrict__ w,
                                                float* __restrict__ y,
                                                int N,
                                                int K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);

  const int k_vec = K / 4;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const float4* w4 =
      reinterpret_cast<const float4*>(w + static_cast<std::size_t>(row) * K);

  float acc = 0.0f;
  for (int i = tid; i < k_vec; i += kBlockThreads) {
    acc += dot_float4(__ldg(x4 + i), __ldg(w4 + i));
  }
  acc = warp_reduce_sum(acc);

  __shared__ float warp_sums[kWarpsPerBlock];
  if (lane == 0) {
    warp_sums[warp_id] = acc;
  }
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane < kWarpsPerBlock) ? warp_sums[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      y[row] = total;
    }
  }
}

// General FP32 scalar warp-reduction GEMV for unaligned or non-multiple-of-4 K.
__global__ void gemv_f32_scalar_kernel(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       float* __restrict__ y,
                                       int N,
                                       int K) {
  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
  if (row >= N) {
    return;
  }

  const float* w_row = w + static_cast<std::size_t>(row) * K;
  float acc = 0.0f;
  for (int k = lane; k < K; k += kWarpSize) {
    acc = fmaf(x[k], w_row[k], acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    y[row] = acc;
  }
}

// -----------------------------------------------------------------------------
// FP16 GEMV Kernels (FP32 accumulation, __half or float output)
// -----------------------------------------------------------------------------

template <typename OutT>
__device__ __forceinline__ void store_gemv_out(OutT* dst, int idx, float val) {
  if constexpr (std::is_same_v<OutT, __half>) {
    dst[idx] = __float2half_rn(val);
  } else {
    dst[idx] = val;
  }
}

// Large-N vectorized FP16 GEMV: 128-bit float4 (8x half) loads, 2 rows/warp.
template <typename OutT>
__global__ void gemv_f16_vec8_2row_kernel(const __half* __restrict__ x,
                                          const __half* __restrict__ w,
                                          OutT* __restrict__ y,
                                          int N,
                                          int K) {
  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int row0 = (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has_row1 = (row1 < N);

  const int k_vec = K / 8;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const float4* w0 =
      reinterpret_cast<const float4*>(w + static_cast<std::size_t>(row0) * K);
  const float4* w1 =
      has_row1 ? reinterpret_cast<const float4*>(w + static_cast<std::size_t>(row1) * K)
               : nullptr;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int i = lane; i < k_vec; i += kWarpSize) {
    const float4 xv = __ldg(x4 + i);
    acc0 += dot_half8(xv, __ldg(w0 + i));
    if (has_row1) {
      acc1 += dot_half8(xv, __ldg(w1 + i));
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has_row1) {
    acc1 = warp_reduce_sum(acc1);
  }
  if (lane == 0) {
    store_gemv_out(y, row0, acc0);
    if (has_row1) {
      store_gemv_out(y, row1, acc1);
    }
  }
}

// Small-N vectorized FP16 GEMV: 1 row/block, 4 warps cooperatively reducing K.
template <typename OutT>
__global__ void gemv_f16_vec8_1row_block_kernel(const __half* __restrict__ x,
                                                const __half* __restrict__ w,
                                                OutT* __restrict__ y,
                                                int N,
                                                int K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);

  const int k_vec = K / 8;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const float4* w4 =
      reinterpret_cast<const float4*>(w + static_cast<std::size_t>(row) * K);

  float acc = 0.0f;
  for (int i = tid; i < k_vec; i += kBlockThreads) {
    acc += dot_half8(__ldg(x4 + i), __ldg(w4 + i));
  }
  acc = warp_reduce_sum(acc);

  __shared__ float warp_sums[kWarpsPerBlock];
  if (lane == 0) {
    warp_sums[warp_id] = acc;
  }
  __syncthreads();

  if (warp_id == 0) {
    float total = (lane < kWarpsPerBlock) ? warp_sums[lane] : 0.0f;
    total = warp_reduce_sum(total);
    if (lane == 0) {
      store_gemv_out(y, row, total);
    }
  }
}

// General FP16 scalar warp-reduction GEMV for unaligned or non-multiple-of-8 K.
template <typename OutT>
__global__ void gemv_f16_scalar_kernel(const __half* __restrict__ x,
                                       const __half* __restrict__ w,
                                       OutT* __restrict__ y,
                                       int N,
                                       int K) {
  const int warp_id = static_cast<int>(threadIdx.x) / kWarpSize;
  const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
  if (row >= N) {
    return;
  }

  const __half* w_row = w + static_cast<std::size_t>(row) * K;
  float acc = 0.0f;
  for (int k = lane; k < K; k += kWarpSize) {
    acc = fmaf(__half2float(x[k]), __half2float(w_row[k]), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    store_gemv_out(y, row, acc);
  }
}

template <typename OutT>
void dispatch_gemv_f16(const std::uint16_t* d_x,
                       const std::uint16_t* d_w,
                       OutT* d_y,
                       int N,
                       int K) {
  if (N < 0 || K < 0) {
    throw std::invalid_argument("cuda::gemv_f16: negative dimensions");
  }
  if (N == 0) {
    return;
  }

  const auto* hx = reinterpret_cast<const __half*>(d_x);
  const auto* hw = reinterpret_cast<const __half*>(d_w);

  const bool can_vec8 = (K >= 8) && ((K % 8) == 0) && is_aligned_16(d_x) &&
                        is_aligned_16(d_w);
  if (can_vec8) {
    if (N < 1024) {
      gemv_f16_vec8_1row_block_kernel<OutT>
          <<<static_cast<unsigned int>(N), kBlockThreads>>>(hx, hw, d_y, N, K);
    } else {
      constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
      const unsigned int blocks =
          static_cast<unsigned int>(ceil_div(N, kRowsPerBlock));
      gemv_f16_vec8_2row_kernel<OutT><<<blocks, kBlockThreads>>>(hx, hw, d_y, N, K);
    }
  } else {
    const unsigned int blocks =
        static_cast<unsigned int>(ceil_div(N, kWarpsPerBlock));
    gemv_f16_scalar_kernel<OutT><<<blocks, kBlockThreads>>>(hx, hw, d_y, N, K);
  }
  CUDA_CHECK_LAST();
}

}  // namespace

void gemv_f32(const float* d_x, const float* d_w, float* d_y, int N, int K) {
  if (N < 0 || K < 0) {
    throw std::invalid_argument("cuda::gemv_f32: negative dimensions");
  }
  if (N == 0) {
    return;
  }

  const bool can_vec4 = (K >= 4) && ((K % 4) == 0) && is_aligned_16(d_x) &&
                        is_aligned_16(d_w);
  if (can_vec4) {
    if (N < 1024) {
      gemv_f32_vec4_1row_block_kernel<<<static_cast<unsigned int>(N), kBlockThreads>>>(
          d_x, d_w, d_y, N, K);
    } else {
      constexpr int kRowsPerBlock = kWarpsPerBlock * 2;
      const unsigned int blocks =
          static_cast<unsigned int>(ceil_div(N, kRowsPerBlock));
      gemv_f32_vec4_2row_kernel<<<blocks, kBlockThreads>>>(d_x, d_w, d_y, N, K);
    }
  } else {
    const unsigned int blocks =
        static_cast<unsigned int>(ceil_div(N, kWarpsPerBlock));
    gemv_f32_scalar_kernel<<<blocks, kBlockThreads>>>(d_x, d_w, d_y, N, K);
  }
  CUDA_CHECK_LAST();
}

void gemv_f16(const std::uint16_t* d_x,
              const std::uint16_t* d_w,
              std::uint16_t* d_y,
              int N,
              int K) {
  dispatch_gemv_f16<__half>(d_x, d_w, reinterpret_cast<__half*>(d_y), N, K);
}

void gemv_f16_to_f32(const std::uint16_t* d_x,
                     const std::uint16_t* d_w,
                     float* d_y,
                     int N,
                     int K) {
  dispatch_gemv_f16<float>(d_x, d_w, d_y, N, K);
}

}  // namespace llm::ops::cuda
