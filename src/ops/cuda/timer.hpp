#pragma once

namespace llm::ops::cuda {

// RAII CUDA event timer for accurate GPU prefill/decode elapsed milliseconds.
class GpuEventTimer {
 public:
  GpuEventTimer();
  ~GpuEventTimer();

  GpuEventTimer(const GpuEventTimer&) = delete;
  GpuEventTimer& operator=(const GpuEventTimer&) = delete;

  void start();
  float stop_ms();

 private:
  void* start_event_ = nullptr;
  void* stop_event_ = nullptr;
};

}  // namespace llm::ops::cuda
