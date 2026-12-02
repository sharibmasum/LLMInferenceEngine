#include <gtest/gtest.h>

#include <cstdint>

TEST(BuildSmokeTest, Cpp17AndMacroConfig) {
  static_assert(__cplusplus >= 201703L, "C++17 or newer is required");
  static_assert(sizeof(float) == 4, "IEEE-754 32-bit float is required");
  static_assert(sizeof(std::int32_t) == 4, "32-bit int32_t is required");

#if LLM_CUDA_ENABLED
  EXPECT_EQ(LLM_CUDA_ENABLED, 1);
#else
  EXPECT_EQ(LLM_CUDA_ENABLED, 0);
#endif
}
