cmake_minimum_required(VERSION 3.20)

project(llm_inference_engine
  VERSION 0.1.0
  DESCRIPTION "Standalone C++17/CUDA LLM inference engine from scratch"
  LANGUAGES CXX
)

# ------------------------------------------------------------------------------
# Build Options
# ------------------------------------------------------------------------------
option(ENABLE_CUDA "Enable CUDA backend targeting NVIDIA Tesla T4 (sm_75)" OFF)
option(LLM_BUILD_TESTS "Build GoogleTest unit test suite" ON)
option(LLM_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

# ------------------------------------------------------------------------------
# Language & Global Settings
# ------------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug, Release, RelWithDebInfo)" FORCE)
endif()

# ------------------------------------------------------------------------------
# Shared Interface Target for Compiler Flags & Project Includes
# ------------------------------------------------------------------------------
add_library(llm_project_options INTERFACE)
target_compile_features(llm_project_options INTERFACE cxx_std_17)
target_include_directories(llm_project_options INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(llm_project_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
  )
  if(LLM_WARNINGS_AS_ERRORS)
    target_compile_options(llm_project_options INTERFACE
      $<$<COMPILE_LANGUAGE:CXX>:-Werror>
    )
  endif()
endif()

# ------------------------------------------------------------------------------
# Optional CUDA Configuration (Tesla T4 / sm_75)
# ------------------------------------------------------------------------------
if(ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "Target CUDA SM architecture (75 = Tesla T4)" FORCE)
  endif()

  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(llm_project_options INTERFACE LLM_CUDA_ENABLED=1)
  target_link_libraries(llm_project_options INTERFACE CUDA::cudart CUDA::cublas)
  target_compile_options(llm_project_options INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
  )
  message(STATUS "CUDA backend: ENABLED (CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES})")
else()
  target_compile_definitions(llm_project_options INTERFACE LLM_CUDA_ENABLED=0)
  message(STATUS "CUDA backend: DISABLED (CPU-only build)")
endif()

# ------------------------------------------------------------------------------
# Core Library (Tensor, JSON, ModelConfig, Loaders, Tokenizer)
# ------------------------------------------------------------------------------
add_library(llm_core STATIC
  src/core/json.cpp
  src/core/config.cpp
  src/core/safetensors.cpp
  src/core/q8_loader.cpp
  src/core/tokenizer.cpp
)
target_link_libraries(llm_core PUBLIC llm_project_options)

# ------------------------------------------------------------------------------
# CPU FP32 Reference Operators
# ------------------------------------------------------------------------------
add_library(llm_ops_cpu STATIC
  src/ops/cpu/embedding.cpp
  src/ops/cpu/rmsnorm.cpp
  src/ops/cpu/matmul.cpp
  src/ops/cpu/rope.cpp
  src/ops/cpu/attention.cpp
  src/ops/cpu/swiglu.cpp
  src/ops/cpu/residual.cpp
)
target_link_libraries(llm_ops_cpu PUBLIC llm_project_options)

# ------------------------------------------------------------------------------
# Optional CUDA FP32 Operators & Memory Arena
# ------------------------------------------------------------------------------
if(ENABLE_CUDA)
  add_library(llm_ops_cuda STATIC
    src/ops/cuda/arena.cu
    src/ops/cuda/embedding.cu
    src/ops/cuda/rmsnorm.cu
    src/ops/cuda/matmul.cu
    src/ops/cuda/rope.cu
    src/ops/cuda/attention.cu
    src/ops/cuda/swiglu.cu
    src/ops/cuda/residual.cu
    src/ops/cuda/kv_cache.cu
    src/ops/cuda/timer.cu
    src/ops/cuda/ops_fp16.cu
    src/ops/cuda/gemv.cu
    src/ops/cuda/gemm.cu
    src/ops/cuda/cublas_ablation.cu
    src/ops/cuda/fused_ops.cu
    src/ops/cuda/attention_decode.cu
    src/ops/cuda/gemv_int8.cu
  )
  target_link_libraries(llm_ops_cuda PUBLIC
    llm_core
    llm_project_options
  )
endif()

# ------------------------------------------------------------------------------
# Transformer Model & CLI Binaries
# ------------------------------------------------------------------------------
add_library(llm_model STATIC
  src/model/kv_cache.cpp
  src/model/llama.cpp
  src/model/sampler.cpp
)
target_link_libraries(llm_model PUBLIC
  llm_core
  llm_ops_cpu
)
if(ENABLE_CUDA)
  target_link_libraries(llm_model PUBLIC llm_ops_cuda)
endif()

add_executable(llm_forward
  src/cli/llm_forward.cpp
)
target_link_libraries(llm_forward PRIVATE
  llm_model
)

add_executable(llm_run
  src/cli/llm_run.cpp
)
target_link_libraries(llm_run PRIVATE
  llm_model
)

add_executable(bench_engine
  bench/bench_engine.cpp
)
target_link_libraries(bench_engine PRIVATE
  llm_model
)

if(ENABLE_CUDA)
  add_executable(bench_gemv
    bench/bench_gemv.cu
  )
  target_link_libraries(bench_gemv PRIVATE
    llm_ops_cuda
  )
endif()

# ------------------------------------------------------------------------------
# Testing (GoogleTest v1.14.0)
# ------------------------------------------------------------------------------
if(LLM_BUILD_TESTS)
  enable_testing()
  include(FetchContent)

  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(googletest)

  add_subdirectory(tests)
endif()
