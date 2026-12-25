#!/usr/bin/env python3
"""Evaluate WikiText-2 perplexity and greedy token agreement across precisions.

Compares PyTorch FP32, Engine FP32, Engine FP16, and Engine INT8 (W8A16,
optional __dp4a, and optional quantized-LM-head / group-wise INT8 ablations)
using llm_forward --batch-jobs so each engine variant loads weights once.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_AGREEMENT_PROMPTS: List[str] = [
    "The capital of France is",
    "Water boils at 100 degrees Celsius at",
    "Explain how a GPU cache works:",
    "In CUDA, a warp consists of 32 threads that",
    "Memory bandwidth limits single-token LLM decode because",
    "Per-channel INT8 weight quantization computes one scale per",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n",
    "int main(int argc, char** argv) {\n    if (argc < 2) {\n",
    "If a train travels 60 miles per hour for 2.5 hours, it covers",
    "The derivative of x^3 + 2x with respect to x is",
    "Three primary colors in additive RGB lighting are",
    "SELECT user_id, COUNT(*) FROM events WHERE created_at >=",
    "{\"model\": \"llama\", \"layers\": 22, \"precision\":",
    "The difference between latency and throughput in systems is",
    "During transformer prefill, the attention mask ensures that",
    "Newton's second law of motion states that force equals",
    "<|system|>\nYou are a concise assistant.</s>\n<|user|>\nWhat is RMSNorm?</s>\n<|assistant|>\n",
    "<|system|>\nYou are a helpful coding assistant.</s>\n<|user|>\nWrite a C++ swap function.</s>\n<|assistant|>\n",
    "In 1969, the Apollo 11 mission successfully landed",
    "To prevent integer overflow when summing int8 dot products,",
]

WIKITEXT2_ZIP_URL = (
    "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
)


@dataclass
class EvalChunk:
    index: int
    tokens: np.ndarray  # int32 [L]
    eval_start: int     # first local position whose next-token target is scored


@dataclass
class EvalResult:
    variant: str
    precision: str
    nll_sum: float
    scored_tokens: int
    perplexity: float
    ppl_delta_vs_pt: Optional[float]
    ppl_delta_vs_fp32: Optional[float]
    wt2_top1_agree_fp32: Optional[float]
    prompt_top1_agree_fp32: Optional[float]
    prompt_top1_agree_pt: Optional[float]
    prompt_top5_overlap_fp32: Optional[float]
    prompt_cos_sim_fp32: Optional[float]


def load_model_config(model_dir: Path) -> Dict:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def compute_chunk_nll_and_top1(
    logits: np.ndarray,
    tokens: np.ndarray,
    eval_start: int,
) -> Tuple[float, int, np.ndarray]:
    """Compute exact FP64 sum NLL and top-1 argmax IDs for [eval_start .. L-2]."""
    seq_len = int(tokens.shape[0])
    if logits.shape[0] != seq_len:
        raise ValueError(
            f"Logits rows {logits.shape[0]} != chunk length {seq_len}"
        )
    if seq_len < 2 or eval_start >= seq_len - 1:
        return 0.0, 0, np.empty((0,), dtype=np.int64)

    pred_logits = logits[eval_start : seq_len - 1].astype(np.float64, copy=False)
    targets = tokens[eval_start + 1 : seq_len].astype(np.int64, copy=False)

    if not np.all(np.isfinite(pred_logits)):
        raise ValueError("Non-finite logits encountered during perplexity evaluation")

    row_max = np.max(pred_logits, axis=-1, keepdims=True)
    shifted = pred_logits - row_max
    lse = row_max[:, 0] + np.log(np.sum(np.exp(shifted), axis=-1))
    target_logits = pred_logits[np.arange(targets.shape[0]), targets]
    nll_sum = float(np.sum(lse - target_logits))
    top1_ids = np.argmax(pred_logits, axis=-1).astype(np.int64)
    return nll_sum, int(targets.shape[0]), top1_ids


def build_eval_chunks(
    tokens: np.ndarray,
    seq_len: int,
    stride: int,
) -> List[EvalChunk]:
    """Split a 1D token array into evaluation chunks with exact target spans."""
    n = int(tokens.shape[0])
    if n < 2:
        raise ValueError(f"Need at least 2 tokens to evaluate perplexity, got {n}")
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if stride < 1 or stride > seq_len:
        raise ValueError(f"stride must be in [1, {seq_len}], got {stride}")

    chunks: List[EvalChunk] = []
    prev_end = 0
    begin = 0
    idx = 0
    while begin < n - 1:
        end = min(begin + seq_len, n)
        chunk_len = end - begin
        if chunk_len < 2:
            break
        trg_len = min(end - prev_end, chunk_len - 1)
        eval_start = (chunk_len - 1) - trg_len
        chunks.append(
            EvalChunk(
                index=idx,
                tokens=np.ascontiguousarray(tokens[begin:end], dtype="<i4"),
                eval_start=eval_start,
            )
        )
        idx += 1
        prev_end = end
        if end == n:
            break
        begin += stride
    return chunks


def fetch_wikitext2_test_text(cache_path: Path) -> str:
    """Load WikiText-2 raw test text via datasets, cache, or HuggingFace archive."""
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path.read_text(encoding="utf-8")

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Try HuggingFace datasets library if installed
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n".join(line for line in ds["text"] if line)
        if text.strip():
            cache_path.write_text(text, encoding="utf-8")
            return text
    except Exception:
        pass

    # 2. Fallback: download official raw WikiText-2 zip archive
    try:
        with urllib.request.urlopen(WIKITEXT2_ZIP_URL, timeout=60) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            candidates = [
                name for name in zf.namelist()
                if name.endswith("wiki.test.raw") or name.endswith("test.txt")
            ]
            if not candidates:
                raise RuntimeError("wiki.test.raw not found inside downloaded archive")
            text = zf.read(candidates[0]).decode("utf-8")
        if text.strip():
            cache_path.write_text(text, encoding="utf-8")
            return text
    except Exception as exc:
        raise RuntimeError(
            "Unable to load WikiText-2 test split automatically. "
            "Install 'datasets' or pass --text-file / --tokens-file explicitly. "
            f"Underlying error: {exc}"
        ) from exc

    raise RuntimeError("Loaded empty WikiText-2 test text")


def load_eval_tokens(
    model_dir: Path,
    tokens_file: Optional[Path],
    text_file: Optional[Path],
    cache_dir: Path,
    max_eval_tokens: int,
) -> np.ndarray:
    """Load evaluation token IDs from binary file, text file, or WikiText-2."""
    if tokens_file is not None:
        if not tokens_file.is_file():
            raise FileNotFoundError(f"Tokens file not found: {tokens_file}")
        tokens = np.fromfile(tokens_file, dtype="<i4")
    else:
        from transformers import AutoTokenizer

        if text_file is not None:
            if not text_file.is_file():
                raise FileNotFoundError(f"Text file not found: {text_file}")
            text = text_file.read_text(encoding="utf-8")
        else:
            text = fetch_wikitext2_test_text(cache_dir / "wikitext2_test.txt")

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=model_dir.exists()
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.bos_token_id is not None:
            ids = [int(tokenizer.bos_token_id)] + ids
        tokens = np.asarray(ids, dtype="<i4")

    if max_eval_tokens > 0 and tokens.shape[0] > max_eval_tokens:
        tokens = tokens[:max_eval_tokens]
    return np.ascontiguousarray(tokens, dtype="<i4")
