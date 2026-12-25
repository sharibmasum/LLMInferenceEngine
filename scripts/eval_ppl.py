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


def run_llm_forward_batch(
    llm_forward_bin: Path,
    model_dir: Path,
    backend: str,
    precision: str,
    jobs: Sequence[Tuple[Path, Path, bool]],
    q8_path: Optional[Path] = None,
    use_dp4a: bool = False,
    max_seq_len: int = 0,
) -> None:
    """Invoke llm_forward --batch-jobs for a group of (tokens_bin, logits_bin, last_only)."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".tsv", delete=False, encoding="utf-8"
    ) as tf:
        manifest_path = Path(tf.name)
        for tok_bin, out_bin, last_only in jobs:
            tf.write(f"{tok_bin}\t{out_bin}\t{1 if last_only else 0}\n")

    try:
        cmd = [
            str(llm_forward_bin),
            "--model",
            str(model_dir),
            "--backend",
            backend,
            "--precision",
            precision,
            "--batch-jobs",
            str(manifest_path),
        ]
        if max_seq_len > 0:
            cmd.extend(["--max-seq-len", str(max_seq_len)])
        if precision == "int8" and q8_path is not None:
            cmd.extend(["--q8-path", str(q8_path)])
        if precision == "int8" and use_dp4a:
            cmd.append("--use-dp4a")

        proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"llm_forward failed ({precision}, rc={proc.returncode}):\n"
                f"CMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )
    finally:
        manifest_path.unlink(missing_ok=True)


def evaluate_engine(
    llm_forward_bin: Path,
    model_dir: Path,
    backend: str,
    precision: str,
    vocab_size: int,
    chunks: Sequence[EvalChunk],
    prompts: Sequence[Tuple[str, np.ndarray]],
    q8_path: Optional[Path] = None,
    use_dp4a: bool = False,
    batch_group_size: int = 16,
) -> Tuple[float, int, np.ndarray, List[np.ndarray]]:
    """Run engine logits evaluation using llm_forward --batch-jobs."""
    total_nll = 0.0
    total_scored = 0
    top1_parts: List[np.ndarray] = []
    prompt_logits: List[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix="llm_eval_ppl_") as tmp_str:
        tmp_dir = Path(tmp_str)

        chunk_tok_files: List[Path] = []
        max_len = 1
        for c in chunks:
            tok_path = tmp_dir / f"chunk_{c.index:05d}.bin"
            c.tokens.astype("<i4", copy=False).tofile(tok_path)
            chunk_tok_files.append(tok_path)
            max_len = max(max_len, int(c.tokens.shape[0]))

        prompt_tok_files: List[Path] = []
        for idx, (_, p_tokens) in enumerate(prompts):
            tok_path = tmp_dir / f"prompt_{idx:03d}.bin"
            p_tokens.astype("<i4", copy=False).tofile(tok_path)
            prompt_tok_files.append(tok_path)
            max_len = max(max_len, int(p_tokens.shape[0]))

        # Run chunked perplexity jobs in bounded groups to keep temp disk small
        group_sz = max(1, batch_group_size)
        for start in range(0, len(chunks), group_sz):
            sub_chunks = chunks[start : start + group_sz]
            jobs: List[Tuple[Path, Path, bool]] = []
            out_files: List[Path] = []
            for c in sub_chunks:
                out_path = tmp_dir / f"chunk_logits_{c.index:05d}.bin"
                jobs.append((chunk_tok_files[c.index], out_path, False))
                out_files.append(out_path)

            run_llm_forward_batch(
                llm_forward_bin=llm_forward_bin,
                model_dir=model_dir,
                backend=backend,
                precision=precision,
                jobs=jobs,
                q8_path=q8_path,
                use_dp4a=use_dp4a,
                max_seq_len=max_len,
            )

            for c, out_path in zip(sub_chunks, out_files):
                arr = np.fromfile(out_path, dtype="<f4")
                expected = int(c.tokens.shape[0]) * vocab_size
                if arr.size != expected:
                    raise RuntimeError(
                        f"Logit file size mismatch for chunk {c.index}: {arr.size} != {expected}"
                    )
                logits_2d = arr.reshape(int(c.tokens.shape[0]), vocab_size)
                nll_sum, count, top1 = compute_chunk_nll_and_top1(
                    logits_2d, c.tokens, c.eval_start
                )
                total_nll += nll_sum
                total_scored += count
                top1_parts.append(top1)
                out_path.unlink(missing_ok=True)

        # Run all fixed agreement prompts in a single batch call
        if prompts:
            p_jobs: List[Tuple[Path, Path, bool]] = []
            p_out_files: List[Path] = []
            for idx, tok_path in enumerate(prompt_tok_files):
                out_path = tmp_dir / f"prompt_logits_{idx:03d}.bin"
                p_jobs.append((tok_path, out_path, True))
                p_out_files.append(out_path)

            run_llm_forward_batch(
                llm_forward_bin=llm_forward_bin,
                model_dir=model_dir,
                backend=backend,
                precision=precision,
                jobs=p_jobs,
                q8_path=q8_path,
                use_dp4a=use_dp4a,
                max_seq_len=max_len,
            )

            for out_path in p_out_files:
                arr = np.fromfile(out_path, dtype="<f4")
                if arr.size != vocab_size:
                    raise RuntimeError(
                        f"Prompt logit size mismatch: {arr.size} != {vocab_size}"
                    )
                prompt_logits.append(arr)
                out_path.unlink(missing_ok=True)

    all_top1 = (
        np.concatenate(top1_parts)
        if top1_parts
        else np.empty((0,), dtype=np.int64)
    )
    return total_nll, total_scored, all_top1, prompt_logits


def compute_prompt_agreement_metrics(
    actual_logits: Sequence[np.ndarray],
    ref_logits: Sequence[np.ndarray],
) -> Tuple[float, float, float]:
    """Return (top1_agree_pct, top5_overlap_pct, mean_cosine_sim)."""
    if not actual_logits or len(actual_logits) != len(ref_logits):
        raise ValueError("Prompt logit lists must be non-empty and equal length")

    top1_hits = 0
    top5_frac_sum = 0.0
    cos_sum = 0.0
    for act, ref in zip(actual_logits, ref_logits):
        act64 = act.astype(np.float64)
        ref64 = ref.astype(np.float64)
        if int(np.argmax(act64)) == int(np.argmax(ref64)):
            top1_hits += 1

        k = min(5, int(ref64.size))
        ref_top5 = set(np.argpartition(ref64, -k)[-k:].tolist())
        act_top5 = set(np.argpartition(act64, -k)[-k:].tolist())
        top5_frac_sum += len(ref_top5 & act_top5) / float(k)

        denom = float(np.linalg.norm(act64) * np.linalg.norm(ref64))
        cos_sum += float(np.dot(act64, ref64) / denom) if denom > 0.0 else 0.0

    n = float(len(actual_logits))
    return (100.0 * top1_hits / n), (100.0 * top5_frac_sum / n), (cos_sum / n)


def query_gpu_provenance() -> Dict[str, str]:
    info = {"gpu": "CPU", "driver": "NA", "nvcc": "NA"}
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                info["gpu"] = parts[0]
                info["driver"] = parts[1]
        except Exception:
            pass
    if shutil.which("nvcc"):
        try:
            res = subprocess.run(
                ["nvcc", "--version"], capture_output=True, text=True, check=True
            )
            for line in res.stdout.splitlines():
                if "release " in line:
                    info["nvcc"] = line.strip()
                    break
        except Exception:
            pass
    return info


def ensure_q8_checkpoint(
    model_dir: Path,
    q8_path: Path,
    quantize_lm_head: bool,
) -> Path:
    if q8_path.is_file():
        return q8_path
    quant_script = Path(__file__).resolve().parent / "quantize_int8.py"
    if not quant_script.is_file():
        raise FileNotFoundError(f"Missing quantizer script: {quant_script}")
    cmd = [
        sys.executable,
        str(quant_script),
        "--model",
        str(model_dir),
        "--out",
        str(q8_path),
    ]
    if quantize_lm_head:
        cmd.append("--quantize-lm-head")
    subprocess.run(cmd, check=True)
    return q8_path


def write_csv_report(
    csv_path: Path,
    results: Sequence[EvalResult],
    meta: Dict[str, str],
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        header_items = ", ".join(f"{k}={v}" for k, v in meta.items())
        f.write(f"# {header_items}\n")
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "variant",
                "precision",
                "scored_tokens",
                "mean_nll",
                "perplexity",
                "ppl_delta_vs_pt_fp32",
                "ppl_delta_vs_engine_fp32",
                "wt2_top1_agree_fp32_pct",
                "prompt_top1_agree_fp32_pct",
                "prompt_top1_agree_pt_pct",
                "prompt_top5_overlap_fp32_pct",
                "prompt_cos_sim_fp32",
            ]
        )
        for r in results:
            mean_nll = r.nll_sum / float(r.scored_tokens) if r.scored_tokens > 0 else float("nan")
            writer.writerow(
                [
                    r.variant,
                    r.precision,
                    r.scored_tokens,
                    f"{mean_nll:.6f}",
                    f"{r.perplexity:.4f}",
                    "NA" if r.ppl_delta_vs_pt is None else f"{r.ppl_delta_vs_pt:+.4f}",
                    "NA" if r.ppl_delta_vs_fp32 is None else f"{r.ppl_delta_vs_fp32:+.4f}",
                    "NA" if r.wt2_top1_agree_fp32 is None else f"{r.wt2_top1_agree_fp32:.2f}",
                    "NA" if r.prompt_top1_agree_fp32 is None else f"{r.prompt_top1_agree_fp32:.2f}",
                    "NA" if r.prompt_top1_agree_pt is None else f"{r.prompt_top1_agree_pt:.2f}",
                    "NA" if r.prompt_top5_overlap_fp32 is None else f"{r.prompt_top5_overlap_fp32:.2f}",
                    "NA" if r.prompt_cos_sim_fp32 is None else f"{r.prompt_cos_sim_fp32:.6f}",
                ]
            )


def format_markdown_table(results: Sequence[EvalResult]) -> str:
    lines = [
        "| Variant | Precision | Scored Tokens | Perplexity | Δ PPL vs PT FP32 | WT2 Top-1 vs FP32 | Prompt Top-1 vs FP32 | Prompt Cos Sim |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        d_pt = "—" if r.ppl_delta_vs_pt is None else f"{r.ppl_delta_vs_pt:+.4f}"
        wt2 = "—" if r.wt2_top1_agree_fp32 is None else f"{r.wt2_top1_agree_fp32:.2f}%"
        p_t1 = "—" if r.prompt_top1_agree_fp32 is None else f"{r.prompt_top1_agree_fp32:.2f}%"
        cos = "—" if r.prompt_cos_sim_fp32 is None else f"{r.prompt_cos_sim_fp32:.6f}"
        lines.append(
            f"| `{r.variant}` | `{r.precision}` | {r.scored_tokens} | {r.perplexity:.4f} | "
            f"{d_pt} | {wt2} | {p_t1} | {cos} |"
        )
    return "\n".join(lines)


def detect_default_llm_forward(repo_root: Path) -> Path:
    for candidate in (
        repo_root / "build-cuda" / "llm_forward",
        repo_root / "build" / "llm_forward",
    ):
        if candidate.is_file():
            return candidate
    return repo_root / "build" / "llm_forward"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Evaluate WikiText-2 perplexity and greedy token agreement across precisions."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to local HuggingFace model directory (e.g., models/tinyllama)",
    )
    parser.add_argument(
        "--llm-forward",
        type=Path,
        default=detect_default_llm_forward(repo_root),
        help="Path to llm_forward binary",
    )
    parser.add_argument(
        "--backend",
        choices=["cpu", "cuda"],
        default="cuda" if "build-cuda" in str(detect_default_llm_forward(repo_root)) else "cpu",
        help="Engine backend for llm_forward",
    )
    parser.add_argument(
        "--pytorch-device",
        type=str,
        default="auto",
        help="Device for PyTorch baseline ('auto', 'cpu', or 'cuda')",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="pytorch_fp32,engine_fp32,engine_fp16,engine_int8",
        help=(
            "Comma-separated variants from: pytorch_fp32, engine_fp32, engine_fp16, "
            "engine_int8, engine_int8_dp4a, engine_int8_q_lmhead, "
            "pytorch_int8_rowwise, pytorch_int8_g128"
        ),
    )
    parser.add_argument(
        "--q8-path",
        type=Path,
        default=None,
        help="Path to .q8 checkpoint (default: <model>/model.q8)",
    )
    parser.add_argument(
        "--q8-lmhead-path",
        type=Path,
        default=None,
        help="Optional .q8 checkpoint with quantized lm_head for fallback comparison",
    )
    parser.add_argument(
        "--auto-quantize",
        action="store_true",
        help="Generate missing .q8 files automatically via scripts/quantize_int8.py",
    )
    parser.add_argument(
        "--text-file",
        type=Path,
        default=None,
        help="Optional local plain text file instead of downloading WikiText-2",
    )
    parser.add_argument(
        "--tokens-file",
        type=Path,
        default=None,
        help="Optional pre-tokenized int32 binary file",
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=None,
        help="Optional newline-separated prompts file for token agreement",
    )
    parser.add_argument(
        "--max-eval-tokens",
        type=int,
        default=8192,
        help="Max tokens from evaluation corpus (0 = full corpus; default: 8192)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=512,
        help="Chunk sequence length (clamped to model max_position_embeddings)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=0,
        help="Sliding window stride in [1, seq_len]; 0 uses non-overlapping seq_len",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        help="Group size for simulated pytorch_int8_g128 fallback ablation",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional output CSV path (e.g., bench/results/ppl_wikitext2.csv)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=repo_root / "out" / "cache",
        help="Cache directory for downloaded WikiText-2 test text",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_model_config(args.model)
    vocab_size = int(cfg["vocab_size"])
    max_pos = int(cfg.get("max_position_embeddings", 2048))
    seq_len = min(args.seq_len, max_pos)
    stride = seq_len if args.stride <= 0 else min(args.stride, seq_len)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if not variants:
        raise ValueError("--variants must not be empty")

    needs_engine = any(v.startswith("engine_") for v in variants)
    if needs_engine and not args.llm_forward.is_file():
        raise FileNotFoundError(
            f"llm_forward binary not found at {args.llm_forward}. Build first or pass --llm-forward."
        )

    pt_device = args.pytorch_device
    if pt_device == "auto":
        import torch

        pt_device = "cuda" if (args.backend == "cuda" and torch.cuda.is_available()) else "cpu"

    tokens = load_eval_tokens(
        model_dir=args.model,
        tokens_file=args.tokens_file,
        text_file=args.text_file,
        cache_dir=args.cache_dir,
        max_eval_tokens=args.max_eval_tokens,
    )
    chunks = build_eval_chunks(tokens, seq_len=seq_len, stride=stride)
    prompts = build_agreement_prompts(
        model_dir=args.model,
        vocab_size=vocab_size,
        max_seq_len=max_pos,
        prompts_file=args.prompts_file,
    )

    q8_default = args.q8_path if args.q8_path is not None else (args.model / "model.q8")
    q8_lmhead_default = (
        args.q8_lmhead_path
        if args.q8_lmhead_path is not None
        else (args.model / "model_q_lmhead.q8")
    )

    raw_outputs: Dict[str, Tuple[str, float, int, np.ndarray, List[np.ndarray]]] = {}
    for variant in variants:
        print(f"==> Evaluating {variant} ({len(chunks)} chunks, {len(prompts)} prompts)...")
        if variant == "pytorch_fp32":
            nll, cnt, wt2_t1, p_logits = evaluate_pytorch(
                args.model, chunks, prompts, device=pt_device
            )
            raw_outputs[variant] = ("fp32", nll, cnt, wt2_t1, p_logits)
        elif variant == "pytorch_int8_rowwise":
            nll, cnt, wt2_t1, p_logits = evaluate_pytorch(
                args.model, chunks, prompts, device=pt_device, sim_scheme="rowwise"
            )
            raw_outputs[variant] = ("int8_sim_row", nll, cnt, wt2_t1, p_logits)
        elif variant == "pytorch_int8_g128":
            nll, cnt, wt2_t1, p_logits = evaluate_pytorch(
                args.model,
                chunks,
                prompts,
                device=pt_device,
                sim_scheme="groupwise",
                group_size=args.group_size,
            )
            raw_outputs[variant] = (f"int8_sim_g{args.group_size}", nll, cnt, wt2_t1, p_logits)
        elif variant == "engine_fp32":
            nll, cnt, wt2_t1, p_logits = evaluate_engine(
                args.llm_forward, args.model, args.backend, "fp32", vocab_size, chunks, prompts
            )
            raw_outputs[variant] = ("fp32", nll, cnt, wt2_t1, p_logits)
        elif variant == "engine_fp16":
            nll, cnt, wt2_t1, p_logits = evaluate_engine(
                args.llm_forward, args.model, args.backend, "fp16", vocab_size, chunks, prompts
            )
            raw_outputs[variant] = ("fp16", nll, cnt, wt2_t1, p_logits)
        elif variant == "engine_int8":
            q8_file = (
                ensure_q8_checkpoint(args.model, q8_default, quantize_lm_head=False)
                if args.auto_quantize
                else q8_default
            )
            if not q8_file.is_file():
                raise FileNotFoundError(
                    f"Missing .q8 checkpoint at {q8_file}. Run scripts/quantize_int8.py or pass --auto-quantize."
                )
            nll, cnt, wt2_t1, p_logits = evaluate_engine(
                args.llm_forward,
                args.model,
                args.backend,
                "int8",
                vocab_size,
                chunks,
                prompts,
                q8_path=q8_file,
                use_dp4a=False,
            )
            raw_outputs[variant] = ("int8", nll, cnt, wt2_t1, p_logits)
        elif variant == "engine_int8_dp4a":
            q8_file = (
                ensure_q8_checkpoint(args.model, q8_default, quantize_lm_head=False)
                if args.auto_quantize
                else q8_default
            )
            if not q8_file.is_file():
                raise FileNotFoundError(
                    f"Missing .q8 checkpoint at {q8_file}. Run scripts/quantize_int8.py or pass --auto-quantize."
                )
            nll, cnt, wt2_t1, p_logits = evaluate_engine(
                args.llm_forward,
                args.model,
                args.backend,
                "int8",
                vocab_size,
                chunks,
                prompts,
                q8_path=q8_file,
                use_dp4a=True,
            )
            raw_outputs[variant] = ("int8_dp4a", nll, cnt, wt2_t1, p_logits)
        elif variant == "engine_int8_q_lmhead":
            q8_file = (
                ensure_q8_checkpoint(args.model, q8_lmhead_default, quantize_lm_head=True)
                if args.auto_quantize
                else q8_lmhead_default
            )
            if not q8_file.is_file():
                raise FileNotFoundError(
                    f"Missing quantized-LM-head .q8 checkpoint at {q8_file}. "
                    "Run scripts/quantize_int8.py --quantize-lm-head or pass --auto-quantize."
                )
            nll, cnt, wt2_t1, p_logits = evaluate_engine(
                args.llm_forward,
                args.model,
                args.backend,
                "int8",
                vocab_size,
                chunks,
                prompts,
                q8_path=q8_file,
                use_dp4a=False,
            )
            raw_outputs[variant] = ("int8_q_lmhead", nll, cnt, wt2_t1, p_logits)
        else:
            raise ValueError(f"Unsupported variant: {variant}")

    pt_ref = raw_outputs.get("pytorch_fp32")
    fp32_ref = raw_outputs.get("engine_fp32")
    pt_ppl = (
        math.exp(pt_ref[1] / pt_ref[2]) if (pt_ref is not None and pt_ref[2] > 0) else None
    )
    fp32_ppl = (
        math.exp(fp32_ref[1] / fp32_ref[2])
        if (fp32_ref is not None and fp32_ref[2] > 0)
        else None
    )

    results: List[EvalResult] = []
    for variant in variants:
        prec_label, nll, cnt, wt2_t1, p_logits = raw_outputs[variant]
        ppl = math.exp(nll / float(cnt)) if cnt > 0 else float("nan")
        d_pt = None if pt_ppl is None else (ppl - pt_ppl)
        d_fp32 = None if fp32_ppl is None else (ppl - fp32_ppl)

        wt2_agree: Optional[float] = None
        if fp32_ref is not None and wt2_t1.size > 0 and fp32_ref[3].size == wt2_t1.size:
            wt2_agree = 100.0 * float(np.mean(wt2_t1 == fp32_ref[3]))

        p_t1_fp32: Optional[float] = None
        p_t5_fp32: Optional[float] = None
        p_cos_fp32: Optional[float] = None
        if fp32_ref is not None and p_logits:
            p_t1_fp32, p_t5_fp32, p_cos_fp32 = compute_prompt_agreement_metrics(
                p_logits, fp32_ref[4]
            )

        p_t1_pt: Optional[float] = None
        if pt_ref is not None and p_logits:
            p_t1_pt, _, _ = compute_prompt_agreement_metrics(p_logits, pt_ref[4])

        results.append(
            EvalResult(
                variant=variant,
                precision=prec_label,
                nll_sum=nll,
                scored_tokens=cnt,
                perplexity=ppl,
                ppl_delta_vs_pt=d_pt,
                ppl_delta_vs_fp32=d_fp32,
                wt2_top1_agree_fp32=wt2_agree,
                prompt_top1_agree_fp32=p_t1_fp32,
                prompt_top1_agree_pt=p_t1_pt,
                prompt_top5_overlap_fp32=p_t5_fp32,
                prompt_cos_sim_fp32=p_cos_fp32,
            )
        )

    print("\n" + format_markdown_table(results) + "\n")

    if args.csv_out is not None:
        prov = query_gpu_provenance()
        from datetime import datetime, timezone

        dataset_tag = (
            str(args.tokens_file)
            if args.tokens_file is not None
            else (str(args.text_file) if args.text_file is not None else "wikitext-2-raw-v1:test")
        )
        meta = {
            "gpu": prov["gpu"],
            "driver": prov["driver"],
            "nvcc": prov["nvcc"],
            "model": str(args.model),
            "dataset": dataset_tag,
            "seq_len": str(seq_len),
            "stride": str(stride),
            "eval_tokens": str(int(tokens.shape[0])),
            "num_prompts": str(len(prompts)),
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        write_csv_report(args.csv_out, results, meta)
        print(f"Wrote perplexity & agreement CSV -> {args.csv_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
