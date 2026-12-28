#!/usr/bin/env python3
"""Unit and integration tests for scripts/summarize_results.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import summarize_results  # noqa: E402


class SummarizeResultsTest(unittest.TestCase):
    def test_renders_existing_phase2_and_phase3a_csvs(self) -> None:
        p2_csv = REPO_ROOT / "bench" / "results" / "t4_phase2_fp32.csv"
        p3a_csv = REPO_ROOT / "bench" / "results" / "t4_phase3a_fp16.csv"

        md_p2 = summarize_results.render_summary(p2_csv, None, None)
        self.assertIn("Ours FP32 Naive (P2)", md_p2)
        self.assertIn("**`15.99`**", md_p2)
        self.assertIn("`66.20`", md_p2)

        md_p3a = summarize_results.render_summary(p3a_csv, None, None)
        self.assertIn("Ours FP16 Fused", md_p3a)
        self.assertIn("**`101.39`**", md_p3a)
        self.assertIn("`209.94`", md_p3a)

    def test_renders_all_three_sections_and_filters_workload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bench_csv = tmp_dir / "t4.csv"
            ppl_csv = tmp_dir / "ppl.csv"
            ncu_csv = tmp_dir / "ncu.csv"
            out_md = tmp_dir / "summary.md"

            bench_csv.write_text(
                "# gpu=Tesla T4, driver=580.82.07, cuda=13.0, nvcc=release 13.0, "
                "model=models/tinyllama, llama_cpp_commit=abc1234, date=2026-12-28T00:00:00Z\n"
                "engine,variant,precision,prompt_len,gen_len,ttft_ms_median,prefill_tok_s,"
                "decode_tok_s_median,decode_tok_s_p95,eff_bw_gb_s,pct_peak_bw,vram_mb,ppl_wikitext2\n"
                "llm_engine,phase3a_fp16_fused_cuda,fp16,32,128,85.00,376.47,101.39,101.79,209.94,65.61,2126.11,8.41\n"
                "llm_engine,phase3b_int8_w8a16_cuda,int8,128,256,120.00,1066.67,165.00,168.00,181.00,56.56,1150.00,8.46\n",
                encoding="utf-8",
            )
            ppl_csv.write_text(
                "# gpu=Tesla T4, model=models/tinyllama, eval_tokens=8192\n"
                "variant,precision,scored_tokens,mean_nll,perplexity,ppl_delta_vs_pt_fp32,"
                "ppl_delta_vs_engine_fp32,wt2_top1_agree_fp32_pct,prompt_top1_agree_fp32_pct,"
                "prompt_top1_agree_pt_pct,prompt_top5_overlap_fp32_pct,prompt_cos_sim_fp32\n"
                "engine_fp16,fp16,8191,2.129700,8.4123,+0.0020,+0.0020,99.50,100.00,100.00,100.00,0.999999\n"
                "engine_int8,int8,8191,2.135000,8.4567,+0.0464,+0.0464,97.20,95.00,95.00,99.00,0.999100\n",
                encoding="utf-8",
            )
            ncu_csv.write_text(
                '"Kernel Name","Metric Name","Metric Value","Metric Unit"\n'
                '"gemv_w8a16_f16_kernel","gpu__time_duration.avg","4200.0","us"\n'
                '"gemv_w8a16_f16_kernel","dram__throughput.avg.pct_of_peak_sustained_elapsed","62.5","%"\n'
                '"gqa_decode_attention_f16_kernel","gpu__time_duration.avg","310.0","us"\n'
                '"gqa_decode_attention_f16_kernel","dram__throughput.avg.pct_of_peak_sustained_elapsed","41.2","%"\n',
                encoding="utf-8",
            )

            rc = summarize_results.main(
                [
                    "--bench-csv",
                    str(bench_csv),
                    "--ppl-csv",
                    str(ppl_csv),
                    "--ncu-csv",
                    str(ncu_csv),
                    "--prompt-len",
                    "128",
                    "--gen-len",
                    "256",
                    "--out",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            rendered = out_md.read_text(encoding="utf-8")
            self.assertIn("Ours INT8 W8A16", rendered)
            self.assertNotIn("Ours FP16 Fused", rendered)
            self.assertIn("WikiText-2 Perplexity & Greedy Token Agreement", rendered)
            self.assertIn("`97.20%`", rendered)
            self.assertIn("Nsight Compute Per-Operator Breakdown", rendered)
            self.assertIn("Linear GEMV/GEMM", rendered)
            self.assertIn("`62.5%`", rendered)

    def test_raises_when_no_input_csv_exists(self) -> None:
        with self.assertRaises(FileNotFoundError):
            summarize_results.render_summary(
                Path("/nonexistent/t4.csv"),
                Path("/nonexistent/ppl.csv"),
                Path("/nonexistent/ncu.csv"),
            )


if __name__ == "__main__":
    unittest.main()
