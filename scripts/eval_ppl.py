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


def build_agreement_prompts(
    model_dir: Path,
    vocab_size: int,
    max_seq_len: int,
    prompts_file: Optional[Path] = None,
) -> List[Tuple[str, np.ndarray]]:
    """Build fixed token sequences for greedy top-1 / top-5 / cosine agreement."""
    has_tokenizer = (
        (model_dir / "tokenizer.json").is_file()
        or (model_dir / "tokenizer.model").is_file()
    )
    if prompts_file is not None:
        raw_prompts = [
            line.rstrip("\n")
            for line in prompts_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raw_prompts = list(DEFAULT_AGREEMENT_PROMPTS)

    if has_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=model_dir.exists()
        )
        items: List[Tuple[str, np.ndarray]] = []
        for idx, text in enumerate(raw_prompts):
            ids = list(tokenizer.encode(text, add_special_tokens=True))
            if max_seq_len > 0 and len(ids) > max_seq_len:
                ids = ids[:max_seq_len]
            if ids:
                items.append((f"prompt_{idx:02d}", np.asarray(ids, dtype="<i4")))
        return items

    # Deterministic synthetic prompts for tokenizer-less CI fixtures
    rng = np.random.default_rng(20261225)
    synth_items: List[Tuple[str, np.ndarray]] = []
    cap = min(max_seq_len, 16) if max_seq_len > 0 else 16
    for idx in range(8):
        length = int(rng.integers(4, max(5, cap + 1)))
        ids = rng.integers(1, max(2, vocab_size), size=(length,), dtype=np.int32)
        ids[0] = 1 if vocab_size > 1 else 0
        synth_items.append((f"synth_{idx:02d}", np.ascontiguousarray(ids, dtype="<i4")))
    return synth_items


def quantize_weight_rowwise_sim(weight: "torch.Tensor") -> "torch.Tensor":
    """Simulate symmetric per-output-row INT8 dequantization (matches quantize_int8.py)."""
    import torch

    w = weight.detach().to(dtype=torch.float32)
    max_abs = w.abs().amax(dim=1, keepdim=True)
    scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return (q * scale).to(dtype=weight.dtype)


def quantize_weight_groupwise_sim(
    weight: "torch.Tensor", group_size: int = 128
) -> "torch.Tensor":
    """Simulate symmetric group-wise INT8 dequantization along the input dim."""
    import torch

    w = weight.detach().to(dtype=torch.float32)
    rows, cols = w.shape
    pad = (group_size - (cols % group_size)) % group_size
    if pad > 0:
        w_padded = torch.nn.functional.pad(w, (0, pad))
    else:
        w_padded = w
    grouped = w_padded.view(rows, -1, group_size)
    max_abs = grouped.abs().amax(dim=2, keepdim=True)
    scale = torch.where(max_abs > 0.0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(grouped / scale), -127.0, 127.0)
    dequant = (q * scale).view(rows, -1)[:, :cols]
    return dequant.to(dtype=weight.dtype)


def apply_simulated_int8_weights(
    model: "torch.nn.Module",
    scheme: str,
    group_size: int = 128,
    quantize_lm_head: bool = False,
) -> None:
    """Apply in-place simulated per-row or group-wise INT8 dequantization to linear layers."""
    import torch

    linear_suffixes = (
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.o_proj",
        ".mlp.gate_proj",
        ".mlp.up_proj",
        ".mlp.down_proj",
    )
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            is_layer_linear = name.startswith("model.layers.") and name.endswith(
                linear_suffixes
            )
            is_lm_head = quantize_lm_head and name == "lm_head"
            if not (is_layer_linear or is_lm_head):
                continue
            if scheme == "rowwise":
                module.weight.copy_(quantize_weight_rowwise_sim(module.weight))
            elif scheme == "groupwise":
                module.weight.copy_(
                    quantize_weight_groupwise_sim(module.weight, group_size=group_size)
                )
            else:
                raise ValueError(f"Unsupported simulated INT8 scheme: {scheme}")


def evaluate_pytorch(
    model_dir: Path,
    chunks: Sequence[EvalChunk],
    prompts: Sequence[Tuple[str, np.ndarray]],
    device: str,
    sim_scheme: Optional[str] = None,
    group_size: int = 128,
    quantize_lm_head: bool = False,
) -> Tuple[float, int, np.ndarray, List[np.ndarray]]:
    """Run HuggingFace PyTorch FP32 (or simulated INT8 fallback) over chunks & prompts."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=model_dir.exists(),
    )
    if sim_scheme is not None:
        apply_simulated_int8_weights(
            model,
            scheme=sim_scheme,
            group_size=group_size,
            quantize_lm_head=quantize_lm_head,
        )
    model.to(device)
    model.eval()

    total_nll = 0.0
    total_scored = 0
    top1_parts: List[np.ndarray] = []

    with torch.no_grad():
        for chunk in chunks:
            input_ids = torch.tensor(
                chunk.tokens[None, :], dtype=torch.long, device=device
            )
            logits = model(input_ids=input_ids, use_cache=False).logits[0]
            logits_np = logits.detach().cpu().to(dtype=torch.float32).numpy()
            nll_sum, count, top1 = compute_chunk_nll_and_top1(
                logits_np, chunk.tokens, chunk.eval_start
            )
            total_nll += nll_sum
            total_scored += count
            top1_parts.append(top1)

        prompt_logits: List[np.ndarray] = []
        for _, p_tokens in prompts:
            input_ids = torch.tensor(
                p_tokens[None, :], dtype=torch.long, device=device
            )
            logits = model(input_ids=input_ids, use_cache=False).logits[0, -1]
            prompt_logits.append(
                logits.detach().cpu().to(dtype=torch.float32).numpy()
            )

    all_top1 = (
        np.concatenate(top1_parts)
        if top1_parts
        else np.empty((0,), dtype=np.int64)
    )
    return total_nll, total_scored, all_top1, prompt_logits
