#!/usr/bin/env python3
"""Unit and integration tests for scripts/eval_ppl.py and llm_forward --batch-jobs."""

from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import eval_ppl  # noqa: E402


class EvalPplUnitTests(unittest.TestCase):
    def test_build_eval_chunks_non_overlapping_and_sliding(self) -> None:
        tokens = np.arange(10, dtype="<i4")

        non_overlap = eval_ppl.build_eval_chunks(tokens, seq_len=4, stride=4)
        self.assertEqual(len(non_overlap), 3)
        self.assertEqual(non_overlap[0].tokens.tolist(), [0, 1, 2, 3])
        self.assertEqual(non_overlap[0].eval_start, 0)
        self.assertEqual(non_overlap[1].tokens.tolist(), [4, 5, 6, 7])
        self.assertEqual(non_overlap[1].eval_start, 0)
        self.assertEqual(non_overlap[2].tokens.tolist(), [8, 9])
        self.assertEqual(non_overlap[2].eval_start, 0)

        sliding = eval_ppl.build_eval_chunks(tokens, seq_len=4, stride=2)
        self.assertEqual(len(sliding), 4)
        # Every token from index 1..9 is scored exactly once across sliding windows
        scored_targets = []
        for chunk in sliding:
            scored_targets.extend(chunk.tokens[chunk.eval_start + 1 :].tolist())
        self.assertEqual(scored_targets, list(range(1, 10)))

    def test_compute_chunk_nll_matches_pytorch_cross_entropy(self) -> None:
        rng = np.random.default_rng(7)
        logits = rng.normal(loc=500.0, scale=12.0, size=(6, 32)).astype(np.float32)
        tokens = np.array([1, 5, 19, 3, 27, 8], dtype="<i4")

        for eval_start in (0, 2):
            nll_sum, count, top1 = eval_ppl.compute_chunk_nll_and_top1(
                logits, tokens, eval_start=eval_start
            )
            pt_logits = torch.from_numpy(logits[eval_start:-1]).to(torch.float64)
            pt_targets = torch.from_numpy(tokens[eval_start + 1 :].astype(np.int64))
            pt_nll = float(F.cross_entropy(pt_logits, pt_targets, reduction="sum"))
            self.assertEqual(count, 5 - eval_start)
            self.assertAlmostEqual(nll_sum, pt_nll, places=6)
            self.assertEqual(
                top1.tolist(),
                np.argmax(logits[eval_start:-1], axis=-1).tolist(),
            )

    def test_prompt_agreement_metrics(self) -> None:
        ref = [
            np.array([1.0, 5.0, 2.0, 0.5, 0.1, -1.0], dtype=np.float32),
            np.array([3.0, 1.0, 2.0, 0.5, 0.1, -1.0], dtype=np.float32),
        ]
        act = [
            np.array([1.0, 5.1, 2.0, 0.5, 0.1, -1.0], dtype=np.float32),  # same top1
            np.array([2.0, 4.0, 2.1, 0.5, 0.1, -1.0], dtype=np.float32),  # diff top1
        ]
        t1, t5, cos = eval_ppl.compute_prompt_agreement_metrics(act, ref)
        self.assertAlmostEqual(t1, 50.0, places=5)
        self.assertGreaterEqual(t5, 80.0)
        self.assertGreater(cos, 0.85)
        self.assertLessEqual(cos, 1.0)

    def test_groupwise_int8_reduces_outlier_error_vs_rowwise(self) -> None:
        rng = np.random.default_rng(123)
        w = rng.normal(0.0, 0.05, size=(8, 150)).astype(np.float32)
        w[:, 0] = 50.0  # strong channel outlier in group 0
        w_t = torch.from_numpy(w)

        w_row = eval_ppl.quantize_weight_rowwise_sim(w_t)
        w_grp = eval_ppl.quantize_weight_groupwise_sim(w_t, group_size=64)
        err_row = float((w_t - w_row).abs().mean())
        err_grp = float((w_t - w_grp).abs().mean())
        self.assertLess(err_grp, err_row)

    def test_end_to_end_tiny_llama_fixture(self) -> None:
        llm_forward = REPO_ROOT / "build" / "llm_forward"
        if not llm_forward.is_file():
            self.skipTest(f"Missing CPU build binary at {llm_forward}")

        fixture_dir = REPO_ROOT / "tests" / "fixtures" / "tiny_llama"
        tokens_bin = fixture_dir / "golden" / "prompt_tokens.bin"

        with tempfile.TemporaryDirectory() as tmp:
            csv_out = Path(tmp) / "tiny_ppl.csv"
            rc = eval_ppl.main(
                [
                    "--model",
                    str(fixture_dir),
                    "--llm-forward",
                    str(llm_forward),
                    "--backend",
                    "cpu",
                    "--pytorch-device",
                    "cpu",
                    "--tokens-file",
                    str(tokens_bin),
                    "--variants",
                    "pytorch_fp32,engine_fp32,pytorch_int8_rowwise,pytorch_int8_g128",
                    "--seq-len",
                    "4",
                    "--stride",
                    "4",
                    "--group-size",
                    "32",
                    "--csv-out",
                    str(csv_out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(csv_out.is_file())

            lines = csv_out.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines[0].startswith("# gpu="))
            rows = list(csv.DictReader(lines[1:]))
            self.assertEqual(len(rows), 4)

            by_variant = {row["variant"]: row for row in rows}
            pt_ppl = float(by_variant["pytorch_fp32"]["perplexity"])
            eng_ppl = float(by_variant["engine_fp32"]["perplexity"])
            self.assertTrue(math.isfinite(pt_ppl))
            self.assertAlmostEqual(pt_ppl, eng_ppl, places=3)
            self.assertEqual(by_variant["engine_fp32"]["wt2_top1_agree_fp32_pct"], "100.00")
            self.assertEqual(by_variant["engine_fp32"]["prompt_top1_agree_fp32_pct"], "100.00")
            self.assertEqual(by_variant["engine_fp32"]["prompt_top1_agree_pt_pct"], "100.00")


if __name__ == "__main__":
    unittest.main()
