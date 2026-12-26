#!/usr/bin/env python3
"""Parse llama-bench JSON output into PRD Section 8.4 CSV rows and merge PPL data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

T4_PEAK_BW_GB_S = 320.0

DEFAULT_CONFIG = {
    "vocab_size": 32000,
    "hidden_size": 2048,
    "intermediate_size": 5632,
    "num_hidden_layers": 22,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
}


def load_model_dims(config_path: Path | None) -> dict[str, int]:
    if config_path is None:
        return dict(DEFAULT_CONFIG)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "vocab_size": int(data["vocab_size"]),
        "hidden_size": int(data["hidden_size"]),
        "intermediate_size": int(data["intermediate_size"]),
        "num_hidden_layers": int(data["num_hidden_layers"]),
        "num_attention_heads": int(data["num_attention_heads"]),
        "num_key_value_heads": int(data["num_key_value_heads"]),
    }


def estimate_llama_cpp_decode_step_bytes(
    dims: dict[str, int],
    precision: str,
    prompt_len: int,
    gen_len: int,
) -> float:
    """Analytical DRAM bytes read per decode step for F16 and Q8_0 GGUF models."""
    v = float(dims["vocab_size"])
    h = float(dims["hidden_size"])
    i = float(dims["intermediate_size"])
    n_heads = int(dims["num_attention_heads"])
    n_kv = int(dims["num_key_value_heads"])
    kv = float((h / n_heads) * n_kv)
    layers = float(dims["num_hidden_layers"])

    # Per-layer linear weights: Q, K, V, O, Gate, Up, Down
    linear_params_per_layer = 2.0 * h * h + 2.0 * kv * h + 3.0 * i * h
    norm_bytes_per_layer = 2.0 * h * 4.0  # llama.cpp keeps RMSNorm weights in FP32
    embed_and_final_norm_bytes = h * 2.0 + h * 4.0

    prec = precision.lower()
    if prec in ("f16", "fp16"):
        weight_bytes = (
            embed_and_final_norm_bytes
            + layers * (linear_params_per_layer * 2.0 + norm_bytes_per_layer)
            + v * h * 2.0
        )
        kv_elem_bytes = 2.0
    elif prec == "q8_0":
        # Q8_0: 34 bytes per 32 weights (1.0625 bytes/weight)
        q8_0_bpw = 34.0 / 32.0
        weight_bytes = (
            embed_and_final_norm_bytes
            + layers * (linear_params_per_layer * q8_0_bpw + norm_bytes_per_layer)
            + v * h * q8_0_bpw
        )
        kv_elem_bytes = 2.0
    else:
        raise ValueError(f"Unsupported llama.cpp precision '{precision}' (expected f16 or q8_0)")

    avg_ctx = float(prompt_len) + 0.5 * float(gen_len)
    kv_read_bytes = layers * 2.0 * avg_ctx * kv * kv_elem_bytes
    return weight_bytes + kv_read_bytes


def extract_samples_ts(entry: dict[str, Any]) -> list[float]:
    samples = entry.get("samples_ts")
    if isinstance(samples, list) and len(samples) > 0:
        return [float(x) for x in samples if float(x) > 0.0]
    samples_ns = entry.get("samples_ns")
    n_tok = int(entry.get("n_prompt", 0)) or int(entry.get("n_gen", 0))
    if isinstance(samples_ns, list) and len(samples_ns) > 0 and n_tok > 0:
        return [float(n_tok) / (float(ns) * 1e-9) for ns in samples_ns if float(ns) > 0.0]
    avg_ts = float(entry.get("avg_ts", 0.0))
    if avg_ts > 0.0:
        return [avg_ts]
    raise ValueError(f"llama-bench entry missing throughput samples: {entry}")


def parse_llama_bench_json(
    entries: list[dict[str, Any]],
    precision: str,
    variant: str,
    prompt_len: int,
    gen_len: int,
    vram_mb: float,
    ppl: str,
    dims: dict[str, int],
) -> dict[str, str]:
    pp_entry = None
    tg_entry = None
    for item in entries:
        n_p = int(item.get("n_prompt", 0))
        n_g = int(item.get("n_gen", 0))
        if n_p == prompt_len and n_g == 0:
            pp_entry = item
        elif n_p == 0 and n_g == gen_len:
            tg_entry = item

    if pp_entry is None or tg_entry is None:
        raise ValueError(
            f"Could not find pp{prompt_len} and tg{gen_len} entries in llama-bench JSON"
        )

    pp_samples = extract_samples_ts(pp_entry)
    tg_samples = extract_samples_ts(tg_entry)

    prefill_tok_s = float(np.median(pp_samples))
    ttft_ms = (float(prompt_len) / prefill_tok_s) * 1000.0 if prefill_tok_s > 0 else 0.0
    decode_med = float(np.median(tg_samples))
    decode_p95 = float(np.percentile(tg_samples, 95))

    step_bytes = estimate_llama_cpp_decode_step_bytes(dims, precision, prompt_len, gen_len)
    eff_bw = (step_bytes * decode_med) / 1e9
    pct_peak = (eff_bw / T4_PEAK_BW_GB_S) * 100.0

    return {
        "engine": "llama.cpp",
        "variant": variant,
        "precision": precision.lower(),
        "prompt_len": str(prompt_len),
        "gen_len": str(gen_len),
        "ttft_ms_median": f"{ttft_ms:.2f}",
        "prefill_tok_s": f"{prefill_tok_s:.2f}",
        "decode_tok_s_median": f"{decode_med:.2f}",
        "decode_tok_s_p95": f"{decode_p95:.2f}",
        "eff_bw_gb_s": f"{eff_bw:.2f}",
        "pct_peak_bw": f"{pct_peak:.2f}",
        "vram_mb": f"{vram_mb:.2f}",
        "ppl_wikitext2": ppl,
    }


def merge_ppl_into_csv(target_csv: Path, ppl_csv: Path) -> None:
    if not ppl_csv.is_file() or not target_csv.is_file():
        return

    ppl_lines = [ln for ln in ppl_csv.read_text(encoding="utf-8").splitlines() if not ln.startswith("#") and ln.strip()]
    if len(ppl_lines) < 2:
        return
    ppl_by_variant: dict[str, str] = {}
    for row in csv.DictReader(ppl_lines):
        v = row.get("variant", "").strip()
        p = row.get("perplexity", "").strip()
        if v and p:
            ppl_by_variant[v] = f"{float(p):.2f}"

    variant_map = {
        "phase2_fp32_naive_cuda": "engine_fp32",
        "phase3a_fp32_opt_cuda": "engine_fp32",
        "phase3a_fp16_fused_cuda": "engine_fp16",
        "phase3a_fp16_unfused_cuda": "engine_fp16",
        "phase3a_fp16_cuda_cublas": "engine_fp16",
        "phase3b_int8_w8a16_cuda": "engine_int8",
        "phase3b_int8_dp4a_cuda": "engine_int8_dp4a",
    }

    raw_lines = target_csv.read_text(encoding="utf-8").splitlines()
    comment_lines = [ln for ln in raw_lines if ln.startswith("#")]
    data_lines = [ln for ln in raw_lines if not ln.startswith("#") and ln.strip()]
    if len(data_lines) < 2:
        return

    reader = csv.DictReader(data_lines)
    fieldnames = list(reader.fieldnames or [])
    updated_rows = []
    for row in reader:
        if row.get("ppl_wikitext2", "NA") == "NA":
            mapped = variant_map.get(row.get("variant", ""), "")
            if mapped in ppl_by_variant:
                row["ppl_wikitext2"] = ppl_by_variant[mapped]
        updated_rows.append(row)

    with target_csv.open("w", newline="", encoding="utf-8") as f:
        for c in comment_lines:
            f.write(c + "\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse llama-bench JSON into Section 8.4 CSV")
    parser.add_argument("--json", type=Path, help="Path to llama-bench JSON output")
    parser.add_argument("--precision", default="f16", help="GGUF precision label (f16 or q8_0)")
    parser.add_argument("--variant", default="", help="Variant label (default: llama_cpp_<prec>)")
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--vram-mb", type=float, default=0.0)
    parser.add_argument("--ppl", default="NA")
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--csv-out", type=Path, help="CSV file to append row to")
    parser.add_argument("--merge-ppl", type=Path, default=None, help="Optional ppl_wikitext2.csv to merge into --target-csv")
    parser.add_argument("--target-csv", type=Path, default=None, help="Target benchmark CSV for --merge-ppl")
    args = parser.parse_args(argv)

    if args.merge_ppl is not None and args.target_csv is not None:
        merge_ppl_into_csv(args.target_csv, args.merge_ppl)
        return 0

    if args.json is None:
        parser.error("--json is required unless using --merge-ppl with --target-csv")

    entries = json.loads(args.json.read_text(encoding="utf-8"))
    dims = load_model_dims(args.model_config)
    variant = args.variant or f"llama_cpp_{args.precision.lower()}"
    row = parse_llama_bench_json(
        entries=entries,
        precision=args.precision,
        variant=variant,
        prompt_len=args.prompt_len,
        gen_len=args.gen_len,
        vram_mb=args.vram_mb,
        ppl=args.ppl,
        dims=dims,
    )

    cols = [
        "engine",
        "variant",
        "precision",
        "prompt_len",
        "gen_len",
        "ttft_ms_median",
        "prefill_tok_s",
        "decode_tok_s_median",
        "decode_tok_s_p95",
        "eff_bw_gb_s",
        "pct_peak_bw",
        "vram_mb",
        "ppl_wikitext2",
    ]
    line = ",".join(row[c] for c in cols)
    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        write_header = not args.csv_out.exists() or args.csv_out.stat().st_size == 0
        with args.csv_out.open("a", newline="", encoding="utf-8") as f:
            if write_header:
                f.write(",".join(cols) + "\n")
            f.write(line + "\n")
    else:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
