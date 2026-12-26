#include "bench_stats.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

llm::ModelConfig tinyllama_config() {
  llm::ModelConfig cfg;
  cfg.vocab_size = 32000;
  cfg.hidden_size = 2048;
  cfg.intermediate_size = 5632;
  cfg.num_hidden_layers = 22;
  cfg.num_attention_heads = 32;
  cfg.num_key_value_heads = 4;
  cfg.max_position_embeddings = 2048;
  cfg.rms_norm_eps = 1e-5f;
  cfg.rope_theta = 10000.0f;
  cfg.tie_word_embeddings = false;
  return cfg;
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, ',')) {
    out.push_back(item);
  }
  return out;
}

}  // namespace

TEST(BenchStatsTest, MedianAndPercentileMatchNumpyLinear) {
  const std::vector<double> samples{10.0, 40.0, 20.0, 50.0, 30.0};
  EXPECT_DOUBLE_EQ(llm::bench::compute_median(samples), 30.0);
  // rank = 0.95 * 4 = 3.8 => 40.0 + 0.8 * (50.0 - 40.0) = 48.0
  EXPECT_NEAR(llm::bench::compute_percentile(samples, 95.0), 48.0, 1e-9);

  const std::vector<double> even_samples{10.0, 20.0, 30.0, 40.0};
  EXPECT_DOUBLE_EQ(llm::bench::compute_median(even_samples), 25.0);
  EXPECT_DOUBLE_EQ(llm::bench::compute_percentile({42.0}, 95.0), 42.0);
  EXPECT_THROW(llm::bench::compute_percentile({}, 50.0), std::invalid_argument);
  EXPECT_THROW(llm::bench::compute_percentile({1.0}, 105.0), std::invalid_argument);
}

TEST(BenchStatsTest, DecodeWeightBytesMatchPrecisionTiers) {
  const llm::ModelConfig cfg = tinyllama_config();
  const double fp32_bytes = llm::bench::estimate_decode_weight_bytes(cfg, llm::Precision::FP32, false);
  const double fp16_bytes = llm::bench::estimate_decode_weight_bytes(cfg, llm::Precision::FP16, false);
  const double int8_bytes = llm::bench::estimate_decode_weight_bytes(cfg, llm::Precision::INT8, false);
  const double int8_qhead_bytes =
      llm::bench::estimate_decode_weight_bytes(cfg, llm::Precision::INT8, true);

  EXPECT_NEAR(fp32_bytes / 1e9, 4.138, 0.01);
  EXPECT_NEAR(fp16_bytes / 1e9, 2.069, 0.01);
  EXPECT_NEAR(fp32_bytes, 2.0 * fp16_bytes, 1e-3);
  EXPECT_GT(int8_bytes, 1.05e9);
  EXPECT_LT(int8_bytes, 1.15e9);
  EXPECT_LT(int8_qhead_bytes, int8_bytes);

  const double step_bytes =
      llm::bench::estimate_decode_step_bytes(cfg, llm::Precision::INT8, false, 32, 128);
  EXPECT_GT(step_bytes, int8_bytes);
}

TEST(BenchStatsTest, DeterministicPromptAvoidsEosAndMatchesLength) {
  const auto tokens = llm::bench::build_deterministic_prompt(16, 256, /*bos_id=*/1, /*eos_id=*/2);
  ASSERT_EQ(tokens.size(), 16u);
  EXPECT_EQ(tokens[0], 1);
  for (std::size_t i = 1; i < tokens.size(); ++i) {
    EXPECT_GE(tokens[i], 0);
    EXPECT_LT(tokens[i], 256);
    EXPECT_NE(tokens[i], 2);
  }
}

TEST(BenchStatsTest, Section84FormattingHasThirteenColumns) {
  const std::string meta = llm::bench::format_section84_metadata(
      "Tesla T4", "580.82.07", "13.0", "release 13.0", "models/tinyllama", "abc1234", "2026-12-26T00:00:00Z");
  EXPECT_NE(meta.find("# gpu=Tesla T4"), std::string::npos);
  EXPECT_NE(meta.find("llama_cpp_commit=abc1234"), std::string::npos);

  const auto header_cols = split_csv(llm::bench::kSection84CsvHeader);
  ASSERT_EQ(header_cols.size(), 13u);
  EXPECT_EQ(header_cols.front(), "engine");
  EXPECT_EQ(header_cols.back(), "ppl_wikitext2");

  llm::bench::BenchmarkRow row;
  row.variant = "phase3b_int8_w8a16_cuda";
  row.precision = "int8";
  row.prompt_len = 32;
  row.gen_len = 128;
  row.ttft_ms_median = 75.5;
  row.prefill_tok_s = 423.84;
  row.decode_tok_s_median = 152.10;
  row.decode_tok_s_p95 = 154.00;
  row.eff_bw_gb_s = 180.25;
  row.pct_peak_bw = 56.33;
  row.vram_mb = 1150.40;
  const auto row_cols = split_csv(llm::bench::format_section84_row(row));
  ASSERT_EQ(row_cols.size(), 13u);
  EXPECT_EQ(row_cols[0], "llm_engine");
  EXPECT_EQ(row_cols[1], "phase3b_int8_w8a16_cuda");
  EXPECT_EQ(row_cols[12], "NA");
}

TEST(BenchEngineCliTest, RunsTinyFixtureAndWritesSection84Csv) {
  const std::filesystem::path bin_path(LLM_BENCH_ENGINE_BIN);
  if (!std::filesystem::exists(bin_path)) {
    GTEST_SKIP() << "Missing bench_engine binary at " << bin_path;
  }
  const std::filesystem::path fixture_dir =
      std::filesystem::path(LLM_SOURCE_DIR) / "tests" / "fixtures" / "tiny_llama";
  const std::filesystem::path csv_path =
      std::filesystem::temp_directory_path() / "llm_test_bench_engine.csv";
  std::error_code ec;
  std::filesystem::remove(csv_path, ec);

  const std::string cmd = "\"" + bin_path.string() + "\" --model \"" + fixture_dir.string() +
                          "\" --backend cpu --precision fp32 --prompt-len 8 --gen-len 4"
                          " --warmup 1 --trials 3 --csv-out \"" +
                          csv_path.string() + "\"";
  const int rc = std::system(cmd.c_str());
  ASSERT_EQ(rc, 0);
  ASSERT_TRUE(std::filesystem::exists(csv_path));

  std::ifstream ifs(csv_path);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  std::filesystem::remove(csv_path, ec);

  ASSERT_EQ(lines.size(), 3u);
  EXPECT_EQ(lines[0].rfind("# gpu=", 0), 0u);
  EXPECT_EQ(lines[1], llm::bench::kSection84CsvHeader);
  const auto cols = split_csv(lines[2]);
  ASSERT_EQ(cols.size(), 13u);
  EXPECT_EQ(cols[0], "llm_engine");
  EXPECT_EQ(cols[2], "fp32");
  EXPECT_EQ(cols[3], "8");
  EXPECT_EQ(cols[4], "4");
}
