include(GoogleTest)

add_executable(test_smoke
  test_smoke.cpp
)
target_link_libraries(test_smoke PRIVATE
  llm_project_options
  GTest::gtest_main
)
gtest_discover_tests(test_smoke)

add_executable(test_config
  test_config.cpp
)
target_link_libraries(test_config PRIVATE
  llm_core
  GTest::gtest_main
)
target_compile_definitions(test_config PRIVATE
  LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
gtest_discover_tests(test_config)

add_executable(test_safetensors
  test_safetensors.cpp
)
target_link_libraries(test_safetensors PRIVATE
  llm_core
  GTest::gtest_main
)
target_compile_definitions(test_safetensors PRIVATE
  LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
gtest_discover_tests(test_safetensors)

add_executable(test_q8_loader
  test_q8_loader.cpp
)
target_link_libraries(test_q8_loader PRIVATE
  llm_core
  GTest::gtest_main
)
target_compile_definitions(test_q8_loader PRIVATE
  LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
gtest_discover_tests(test_q8_loader)

add_executable(test_cpu_ops
  test_cpu_ops.cpp
)
target_link_libraries(test_cpu_ops PRIVATE
  llm_ops_cpu
  GTest::gtest_main
)
gtest_discover_tests(test_cpu_ops)

add_executable(test_forward_cpu
  test_forward_cpu.cpp
)
target_link_libraries(test_forward_cpu PRIVATE
  llm_model
  GTest::gtest_main
)
target_compile_definitions(test_forward_cpu PRIVATE
  LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
gtest_discover_tests(test_forward_cpu)

add_executable(test_kv_cache_unit
  test_kv_cache_unit.cpp
)
target_link_libraries(test_kv_cache_unit PRIVATE
  llm_model
  GTest::gtest_main
)
gtest_discover_tests(test_kv_cache_unit)

add_executable(test_kv_cache
  test_kv_cache.cpp
)
target_link_libraries(test_kv_cache PRIVATE
  llm_model
  GTest::gtest_main
)
target_compile_definitions(test_kv_cache PRIVATE
  LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
gtest_discover_tests(test_kv_cache)

add_executable(test_tokenizer
  test_tokenizer.cpp
)
target_link_libraries(test_tokenizer PRIVATE
  llm_core
  GTest::gtest_main
)
target_compile_definitions(test_tokenizer PRIVATE
  LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
gtest_discover_tests(test_tokenizer)

add_executable(test_sampler
  test_sampler.cpp
)
target_link_libraries(test_sampler PRIVATE
  llm_model
  GTest::gtest_main
)
gtest_discover_tests(test_sampler)

add_executable(test_bench_engine
  test_bench_engine.cpp
)
target_link_libraries(test_bench_engine PRIVATE
  llm_model
  GTest::gtest_main
)
target_include_directories(test_bench_engine PRIVATE
  ${CMAKE_SOURCE_DIR}/bench
)
target_compile_definitions(test_bench_engine PRIVATE
  LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  LLM_BENCH_ENGINE_BIN="$<TARGET_FILE:bench_engine>"
)
add_dependencies(test_bench_engine bench_engine)
gtest_discover_tests(test_bench_engine)

if(ENABLE_CUDA)
  add_executable(test_cuda_arena
    test_cuda_arena.cu
  )
  target_link_libraries(test_cuda_arena PRIVATE
    llm_ops_cuda
    GTest::gtest_main
  )
  target_compile_definitions(test_cuda_arena PRIVATE
    LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  gtest_discover_tests(test_cuda_arena)

  add_executable(test_cuda_ops
    test_cuda_ops.cu
  )
  target_link_libraries(test_cuda_ops PRIVATE
    llm_ops_cuda
    llm_ops_cpu
    GTest::gtest_main
  )
  gtest_discover_tests(test_cuda_ops)

  add_executable(test_forward_cuda
    test_forward_cuda.cu
  )
  target_link_libraries(test_forward_cuda PRIVATE
    llm_model
    GTest::gtest_main
  )
  target_compile_definitions(test_forward_cuda PRIVATE
    LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  gtest_discover_tests(test_forward_cuda)

  add_executable(test_kv_cache_cuda
    test_kv_cache_cuda.cu
  )
  target_link_libraries(test_kv_cache_cuda PRIVATE
    llm_model
    GTest::gtest_main
  )
  target_compile_definitions(test_kv_cache_cuda PRIVATE
    LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  gtest_discover_tests(test_kv_cache_cuda)

  add_executable(test_fp16_parity
    test_fp16_parity.cu
  )
  target_link_libraries(test_fp16_parity PRIVATE
    llm_model
    GTest::gtest_main
  )
  target_compile_definitions(test_fp16_parity PRIVATE
    LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  gtest_discover_tests(test_fp16_parity)

  add_executable(test_gemv
    test_gemv.cu
  )
  target_link_libraries(test_gemv PRIVATE
    llm_ops_cuda
    llm_ops_cpu
    GTest::gtest_main
  )
  gtest_discover_tests(test_gemv)

  add_executable(test_gemm
    test_gemm.cu
  )
  target_link_libraries(test_gemm PRIVATE
    llm_ops_cuda
    llm_ops_cpu
    GTest::gtest_main
  )
  gtest_discover_tests(test_gemm)

  add_executable(test_fused_ops
    test_fused_ops.cu
  )
  target_link_libraries(test_fused_ops PRIVATE
    llm_model
    GTest::gtest_main
  )
  target_compile_definitions(test_fused_ops PRIVATE
    LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  gtest_discover_tests(test_fused_ops)

  add_executable(test_gemv_int8
    test_gemv_int8.cu
  )
  target_link_libraries(test_gemv_int8 PRIVATE
    llm_model
    GTest::gtest_main
  )
  target_compile_definitions(test_gemv_int8 PRIVATE
    LLM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  gtest_discover_tests(test_gemv_int8)
endif()
