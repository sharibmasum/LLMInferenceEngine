#!/usr/bin/env python3
"""Unit and integration tests for bench/parse_llama_cpp.py and bench/plot_results.py."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))

import parse_llama_cpp  # noqa: E402
import plot_results  # noqa: E402


class BenchToolsTest(unittest.TestCase):
    def test_parse_llama_bench_json_f16_and_q8_0(self) -> None:
        entries = [
            {
                "n_prompt": 32,
                "n_gen": 0,
                "avg_ts": 400.0,
                "samples_ts": [390.0, 400.0, 410.0],
            },
            {
                "n_prompt": 0,
                "n_gen": 128,
                "avg_ts": 180.0,
                "samples_ts": [175.0, 180.0, 185.0],
            },
        ]
        dims = dict(parse_llama_cpp.DEFAULT_CONFIG)

        row_f16 = parse_llama_cpp.parse_llama_bench_json(
            entries=entries,
            precision="f16",
            variant="llama_cpp_f16",
            prompt_len=32,
            gen_len=128,
            vram_mb=2150.0,
            ppl="NA",
            dims=dims,
        )
        self.assertEqual(row_f16["engine"], "llama.cpp")
        self.assertEqual(row_f16["ttft_ms_median"], "80.00")
        self.assertEqual(row_f16["prefill_tok_s"], "400.00")
        self.assertEqual(row_f16["decode_tok_s_median"], "180.00")
        self.assertGreater(float(row_f16["eff_bw_gb_s"]), 300.0)

        row_q8 = parse_llama_cpp.parse_llama_bench_json(
            entries=entries,
            precision="q8_0",
            variant="llama_cpp_q8_0",
            prompt_len=32,
            gen_len=128,
            vram_mb=1200.0,
            ppl="NA",
            dims=dims,
        )
        self.assertLess(float(row_q8["eff_bw_gb_s"]), float(row_f16["eff_bw_gb_s"]))

    def test_merge_ppl_into_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            t4_csv = tmp_dir / "t4.csv"
            ppl_csv = tmp_dir / "ppl.csv"

            t4_csv.write_text(
                "# gpu=Tesla T4, driver=580.82.07, cuda=13.0, nvcc=release 13.0, "
                "model=models/tinyllama, llama_cpp_commit=abc1234, date=2026-12-26T00:00:00Z\n"
                "engine,variant,precision,prompt_len,gen_len,ttft_ms_median,prefill_tok_s,"
                "decode_tok_s_median,decode_tok_s_p95,eff_bw_gb_s,pct_peak_bw,vram_mb,ppl_wikitext2\n"
                "llm_engine,phase3a_fp16_fused_cuda,fp16,32,128,85.00,376.47,101.39,101.79,209.94,65.61,2126.11,NA\n"
                "llm_engine,phase3b_int8_w8a16_cuda,int8,32,128,70.00,457.14,165.00,168.00,181.00,56.56,1150.00,NA\n",
                encoding="utf-8",
            )
            ppl_csv.write_text(
                "# gpu=Tesla T4\n"
                "variant,perplexity,mean_nll\n"
                "engine_fp16,8.4123,2.1297\n"
                "engine_int8,8.4567,2.1350\n",
                encoding="utf-8",
            )

            parse_llama_cpp.merge_ppl_into_csv(t4_csv, ppl_csv)
            lines = [ln for ln in t4_csv.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
            rows = list(csv.DictReader(lines))
            self.assertEqual(rows[0]["ppl_wikitext2"], "8.41")
            self.assertEqual(rows[1]["ppl_wikitext2"], "8.46")

    def test_plot_results_generates_all_three_charts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bench_csv = tmp_dir / "bench.csv"
            ncu_csv = tmp_dir / "ncu.csv"
            plot_dir = tmp_dir / "plots"

            bench_csv.write_text(
                "# gpu=Test, driver=NA, cuda=NA, nvcc=NA, model=tiny, llama_cpp_commit=NA, date=2026-12-26T00:00:00Z\n"
                "engine,variant,precision,prompt_len,gen_len,ttft_ms_median,prefill_tok_s,"
                "decode_tok_s_median,decode_tok_s_p95,eff_bw_gb_s,pct_peak_bw,vram_mb,ppl_wikitext2\n"
                "llm_engine,phase2_fp32_naive_cuda,fp32,32,128,255.13,35.28,15.99,16.24,66.20,20.69,4233.04,NA\n"
                "llm_engine,phase3a_fp16_fused_cuda,fp16,32,128,139.00,64.75,101.39,101.79,209.94,65.61,2126.11,NA\n"
                "llm_engine,phase3b_int8_w8a16_cuda,int8,32,128,72.00,444.44,165.00,167.50,181.20,56.63,1150.00,NA\n"
                "llama.cpp,llama_cpp_q8_0,q8_0,32,128,60.00,533.33,190.00,192.00,209.00,65.31,1200.00,NA\n",
                encoding="utf-8",
            )
            ncu_csv.write_text(
                '"Kernel Name","Metric Name","Metric Value","Metric Unit"\n'
                '"gemv_w8a16_f16_kernel","gpu__time_duration.avg","4200.0","us"\n'
                '"gemv_w8a16_f16_kernel","dram__throughput.avg.pct_of_peak_sustained_elapsed","62.5","%"\n'
                '"gqa_decode_attention_f16_kernel","gpu__time_duration.avg","310.0","us"\n'
                '"gqa_decode_attention_f16_kernel","dram__throughput.avg.pct_of_peak_sustained_elapsed","41.2","%"\n'
                '"fused_residual_rmsnorm_f16_kernel","gpu__time_duration.avg","180.0","us"\n'
                '"fused_residual_rmsnorm_f16_kernel","dram__throughput.avg.pct_of_peak_sustained_elapsed","71.0","%"\n',
                encoding="utf-8",
            )

            rc = plot_results.main(
                [
                    "--csv",
                    str(bench_csv),
                    "--ncu-csv",
                    str(ncu_csv),
                    "--out-dir",
                    str(plot_dir),
                ]
            )
            self.assertEqual(rc, 0)
            for fname in (
                "decode_tok_s_comparison.png",
                "roofline_t4_bandwidth.png",
                "per_op_latency_breakdown.png",
            ):
                p = plot_dir / fname
                self.assertTrue(p.is_file(), f"Missing plot {p}")
                data = p.read_bytes()
                self.assertGreater(len(data), 1024)
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")

    def test_end_to_end_tiny_fixture_bench_and_plot(self) -> None:
        bench_bin = REPO_ROOT / "build" / "bench_engine"
        if not bench_bin.is_file():
            self.skipTest(f"Missing CPU binary at {bench_bin}")

        fixture_dir = REPO_ROOT / "tests" / "fixtures" / "tiny_llama"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_out = tmp_dir / "tiny_bench.csv"
            plot_dir = tmp_dir / "plots"

            subprocess.run(
                [
                    str(bench_bin),
                    "--model",
                    str(fixture_dir),
                    "--backend",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--prompt-len",
                    "8",
                    "--gen-len",
                    "4",
                    "--warmup",
                    "1",
                    "--trials",
                    "3",
                    "--csv-out",
                    str(csv_out),
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            rc = plot_results.main(["--csv", str(csv_out), "--out-dir", str(plot_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((plot_dir / "decode_tok_s_comparison.png").is_file())
            self.assertTrue((plot_dir / "roofline_t4_bandwidth.png").is_file())


if __name__ == "__main__":
    unittest.main()
