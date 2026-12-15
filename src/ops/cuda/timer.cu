#include "ops/cuda/cuda_utils.cuh"
#include "ops/cuda/timer.hpp"

#include <cuda_runtime.h>

namespace llm::ops::cuda {

GpuEventTimer::GpuEventTimer() {
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_stop = nullptr;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  try {
    CUDA_CHECK(cudaEventCreate(&ev_stop));
  } catch (...) {
    cudaEventDestroy(ev_start);
    throw;
  }
  start_event_ = static_cast<void*>(ev_start);
  stop_event_ = static_cast<void*>(ev_stop);
}

GpuEventTimer::~GpuEventTimer() {
  if (start_event_ != nullptr) {
    cudaEventDestroy(static_cast<cudaEvent_t>(start_event_));
  }
  if (stop_event_ != nullptr) {
    cudaEventDestroy(static_cast<cudaEvent_t>(stop_event_));
  }
}

void GpuEventTimer::start() {
  CUDA_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(start_event_), 0));
}

float GpuEventTimer::stop_ms() {
  auto ev_start = static_cast<cudaEvent_t>(start_event_);
  auto ev_stop = static_cast<cudaEvent_t>(stop_event_);
  CUDA_CHECK(cudaEventRecord(ev_stop, 0));
  CUDA_CHECK(cudaEventSynchronize(ev_stop));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
  return ms;
}

}  // namespace llm::ops::cuda
