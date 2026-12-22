#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/gemm.cuh"
#include "ops/cuda/gemv.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace llm::ops::cuda {

namespace {

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 16;
constexpr int kTM = 4;
constexpr int kTN = 4;
constexpr int kBlockX = kBN / kTN;  // 16
constexpr int kBlockY = kBM / kTM;  // 16 (256 threads/block)

template <typename InT>
__device__ __forceinline__ float load_as_f32(const InT* ptr) {
  if constexpr (std::is_same_v<InT, __half>) {
    return __half2float(__ldg(ptr));
  } else {
    return __ldg(ptr);
  }
}

template <typename OutT>
__device__ __forceinline__ void store_from_f32(OutT* ptr, float val) {
  if constexpr (std::is_same_v<OutT, __half>) {
    *ptr = __float2half_rn(val);
  } else {
    *ptr = val;
  }
}

// 64x64x16 shared-memory + 4x4 register-tiled GEMM for Y[M, N] = X[M, K] @ W[N, K]^T.
// Both X [M, K] and W [N, K] are row-major, so consecutive threads along k load
// contiguous memory transactions into bank-conflict-free (+1 padded) shared tiles.
template <typename InT, typename OutT>
__global__ void tiled_gemm_kernel(const InT* __restrict__ x,
                                  const InT* __restrict__ w,
                                  OutT* __restrict__ y,
                                  int M,
                                  int N,
                                  int K) {
  __shared__ float As[kBM][kBK + 1];
  __shared__ float Bs[kBN][kBK + 1];

  const int tx = static_cast<int>(threadIdx.x);  // 0..15
  const int ty = static_cast<int>(threadIdx.y);  // 0..15
  const int tid = ty * kBlockX + tx;             // 0..255

  const int block_m = static_cast<int>(blockIdx.y) * kBM;
  const int block_n = static_cast<int>(blockIdx.x) * kBN;

  // Each thread loads 4 elements of As (64x16 = 1024) and 4 elements of Bs (64x16 = 1024).
  const int load_row_base = tid / kBK;  // 0..15
  const int load_k = tid % kBK;         // 0..15 (coalesced along K)

  float acc[kTM][kTN];
#pragma unroll
  for (int i = 0; i < kTM; ++i) {
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  for (int k0 = 0; k0 < K; k0 += kBK) {
    const int gk = k0 + load_k;
    const bool k_valid = (gk < K);

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int sr = load_row_base + s * 16;
      const int gm = block_m + sr;
      const int gn = block_n + sr;

      As[sr][load_k] =
          (gm < M && k_valid)
              ? load_as_f32(x + static_cast<std::size_t>(gm) * K + gk)
              : 0.0f;
      Bs[sr][load_k] =
          (gn < N && k_valid)
              ? load_as_f32(w + static_cast<std::size_t>(gn) * K + gk)
              : 0.0f;
    }

    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      float a_reg[kTM];
      float b_reg[kTN];
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
        a_reg[i] = As[ty * kTM + i][kk];
      }
#pragma unroll
      for (int j = 0; j < kTN; ++j) {
        b_reg[j] = Bs[tx * kTN + j][kk];
      }
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
          acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
        }
      }
    }

    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int gm = block_m + ty * kTM + i;
    if (gm >= M) {
      continue;
    }
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int gn = block_n + tx * kTN + j;
      if (gn < N) {
        store_from_f32(y + static_cast<std::size_t>(gm) * N + gn, acc[i][j]);
      }
    }
  }
}

}  // namespace

void gemm_f32(const float* d_x, const float* d_w, float* d_y, int M, int N, int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::gemm_f32: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  if (M == 1) {
    gemv_f32(d_x, d_w, d_y, N, K);
    return;
  }

  const dim3 block(kBlockX, kBlockY);
  const dim3 grid(static_cast<unsigned int>(ceil_div(N, kBN)),
                  static_cast<unsigned int>(ceil_div(M, kBM)));
  tiled_gemm_kernel<float, float><<<grid, block>>>(d_x, d_w, d_y, M, N, K);
  CUDA_CHECK_LAST();
}

void gemm_f16(const std::uint16_t* d_x,
              const std::uint16_t* d_w,
              std::uint16_t* d_y,
              int M,
              int N,
              int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::gemm_f16: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  if (M == 1) {
    gemv_f16(d_x, d_w, d_y, N, K);
    return;
  }

  const dim3 block(kBlockX, kBlockY);
  const dim3 grid(static_cast<unsigned int>(ceil_div(N, kBN)),
                  static_cast<unsigned int>(ceil_div(M, kBM)));
  tiled_gemm_kernel<__half, __half><<<grid, block>>>(
      reinterpret_cast<const __half*>(d_x),
      reinterpret_cast<const __half*>(d_w),
      reinterpret_cast<__half*>(d_y),
      M,
      N,
      K);
  CUDA_CHECK_LAST();
}

void gemm_f16_to_f32(const std::uint16_t* d_x,
                     const std::uint16_t* d_w,
                     float* d_y,
                     int M,
                     int N,
                     int K) {
  if (M < 0 || N < 0 || K < 0) {
    throw std::invalid_argument("cuda::gemm_f16_to_f32: negative dimensions");
  }
  if (M == 0 || N == 0) {
    return;
  }
  if (M == 1) {
    gemv_f16_to_f32(d_x, d_w, d_y, N, K);
    return;
  }

  const dim3 block(kBlockX, kBlockY);
  const dim3 grid(static_cast<unsigned int>(ceil_div(N, kBN)),
                  static_cast<unsigned int>(ceil_div(M, kBM)));
  tiled_gemm_kernel<__half, float><<<grid, block>>>(
      reinterpret_cast<const __half*>(d_x),
      reinterpret_cast<const __half*>(d_w),
      d_y,
      M,
      N,
      K);
  CUDA_CHECK_LAST();
}

}  // namespace llm::ops::cuda
