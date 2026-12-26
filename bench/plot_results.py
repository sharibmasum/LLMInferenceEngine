#!/usr/bin/env python3
"""Generate publication-quality decode speedup, T4 roofline, and per-op charts."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

T4_PEAK_BW_GB_S = 320.0
T4_FP32_PEAK_GFLOP_S = 8100.0
T4_FP16_TC_PEAK_GFLOP_S = 65000.0

VARIANT_LABELS = {
    "phase2_fp32_naive_cuda": "Ours FP32 Naive (P2)",
    "phase2_kv_cuda": "Ours FP32 Naive (P2)",
    "phase3a_fp32_opt_cuda": "Ours FP32 Opt",
    "phase3a_fp16_fused_cuda": "Ours FP16 Fused",
    "phase3a_fp16_unfused_cuda": "Ours FP16 Unfused",
    "phase3a_fp16_cuda_cublas": "Ours FP16 cuBLAS",
    "phase3b_int8_w8a16_cuda": "Ours INT8 W8A16",
    "phase3b_int8_dp4a_cuda": "Ours INT8 dp4a",
    "llama_cpp_f16": "llama.cpp F16",
    "llama_cpp_q8_0": "llama.cpp Q8_0",
}

VARIANT_COLORS = {
    "phase2_fp32_naive_cuda": "#8c96a5",
    "phase2_kv_cuda": "#8c96a5",
    "phase3a_fp32_opt_cuda": "#5b8bd9",
    "phase3a_fp16_fused_cuda": "#2563eb",
    "phase3a_fp16_unfused_cuda": "#60a5fa",
    "phase3a_fp16_cuda_cublas": "#7c3aed",
    "phase3b_int8_w8a16_cuda": "#059669",
    "phase3b_int8_dp4a_cuda": "#10b981",
    "llama_cpp_f16": "#f59e0b",
    "llama_cpp_q8_0": "#d97706",
}


def load_benchmark_rows(csv_path: Path) -> list[dict[str, Any]]:
    lines = [
        ln
        for ln in csv_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    if len(lines) < 2:
        raise ValueError(f"Benchmark CSV has no data rows: {csv_path}")

    rows: list[dict[str, Any]] = []
    for raw in csv.DictReader(lines):
        rows.append(
            {
                "engine": raw["engine"].strip(),
                "variant": raw["variant"].strip(),
                "precision": raw["precision"].strip(),
                "prompt_len": int(raw["prompt_len"]),
                "gen_len": int(raw["gen_len"]),
                "ttft_ms_median": float(raw["ttft_ms_median"]),
                "prefill_tok_s": float(raw["prefill_tok_s"]),
                "decode_tok_s_median": float(raw["decode_tok_s_median"]),
                "decode_tok_s_p95": float(raw["decode_tok_s_p95"]),
                "eff_bw_gb_s": float(raw["eff_bw_gb_s"]),
                "pct_peak_bw": float(raw["pct_peak_bw"]),
                "vram_mb": float(raw["vram_mb"]),
                "ppl_wikitext2": raw.get("ppl_wikitext2", "NA").strip(),
            }
        )
    return rows


def label_for(variant: str) -> str:
    return VARIANT_LABELS.get(variant, variant)


def color_for(variant: str) -> str:
    return VARIANT_COLORS.get(variant, "#475569")


def plot_decode_comparison(rows: list[dict[str, Any]], out_path: Path) -> None:
    workloads = sorted({(r["prompt_len"], r["gen_len"]) for r in rows})
    seen_variants: list[str] = []
    for r in rows:
        if r["variant"] not in seen_variants:
            seen_variants.append(r["variant"])

    by_key = {(r["variant"], r["prompt_len"], r["gen_len"]): r for r in rows}

    fig, ax = plt.subplots(figsize=(max(9.0, 1.5 * len(seen_variants)), 5.4), dpi=200)
    x = np.arange(len(workloads), dtype=np.float64)
    n_vars = max(1, len(seen_variants))
    width = min(0.78 / n_vars, 0.14)
    offsets = (np.arange(n_vars) - 0.5 * (n_vars - 1)) * width

    for idx, var in enumerate(seen_variants):
        vals = []
        p95s = []
        for p, g in workloads:
            rec = by_key.get((var, p, g))
            vals.append(rec["decode_tok_s_median"] if rec else 0.0)
            p95s.append(rec["decode_tok_s_p95"] if rec else 0.0)
        bars = ax.bar(
            x + offsets[idx],
            vals,
            width=width * 0.92,
            label=label_for(var),
            color=color_for(var),
            edgecolor="#1e293b",
            linewidth=0.5,
        )
        for b, val, p95 in zip(bars, vals, p95s):
            if val > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    val + max(1.5, 0.015 * max(vals)),
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90 if n_vars > 5 else 0,
                )
                if p95 > val:
                    ax.plot(
                        b.get_x() + b.get_width() / 2.0,
                        p95,
                        marker="_",
                        color="#0f172a",
                        markersize=5,
                    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"p={p}, g={g}" for p, g in workloads], fontsize=10)
    ax.set_ylabel("Decode Throughput (tok/s, median)", fontsize=11)
    ax.set_title("TinyLlama-1.1B Decode Throughput vs. llama.cpp (NVIDIA Tesla T4)", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    max_y = max((r["decode_tok_s_p95"] for r in rows), default=100.0)
    ax.set_ylim(0, max_y * 1.22)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def estimate_arithmetic_intensity(precision: str) -> float:
    # TinyLlama-1.1B decode (T=1) executes ~2 * params FLOPs per token (~2.07 GFLOP)
    # against ~4.14 GB (FP32), ~2.07 GB (FP16), or ~1.10 GB (INT8) weight reads.
    p = precision.lower()
    if p == "fp32":
        return 0.5
    if p in ("fp16", "f16"):
        return 1.0
    if p in ("int8", "q8_0"):
        return 1.9
    return 1.0


def plot_roofline_and_bandwidth(
    rows: list[dict[str, Any]],
    out_path: Path,
    target_workload: tuple[int, int] | None = None,
) -> None:
    if target_workload is None:
        workloads = sorted({(r["prompt_len"], r["gen_len"]) for r in rows})
        target_workload = workloads[0]

    subset = [
        r
        for r in rows
        if (r["prompt_len"], r["gen_len"]) == target_workload
    ]
    if not subset:
        subset = rows

    fig, (ax_roof, ax_bw) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Panel 1: Tesla T4 Roofline (320 GB/s DRAM slope + 8.1 TFLOP/s FP32 + 65 TFLOP/s FP16 TC)
    ai_grid = np.logspace(-1, 3, 400)
    mem_roof = T4_PEAK_BW_GB_S * ai_grid  # GB/s * (FLOP/B) = GFLOP/s
    fp32_roof = np.minimum(mem_roof, T4_FP32_PEAK_GFLOP_S)
    fp16_roof = np.minimum(mem_roof, T4_FP16_TC_PEAK_GFLOP_S)

    ax_roof.loglog(ai_grid, fp16_roof, linestyle="--", color="#f59e0b", linewidth=1.6, label="T4 FP16 TC Peak (65 TFLOP/s)")
    ax_roof.loglog(ai_grid, fp32_roof, color="#0f172a", linewidth=2.0, label="T4 Roofline (320 GB/s + 8.1 TFLOP/s FP32)")

    for r in subset:
        ai = estimate_arithmetic_intensity(r["precision"])
        achieved_gflops = r["eff_bw_gb_s"] * ai
        ax_roof.scatter(
            ai,
            achieved_gflops,
            s=70,
            color=color_for(r["variant"]),
            edgecolors="#0f172a",
            linewidths=0.7,
            zorder=5,
            label=label_for(r["variant"]),
        )

    ax_roof.axvline(8100.0 / 320.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax_roof.text(27.0, 220.0, "FP32 ridge\n(25.3 FLOP/B)", fontsize=8, color="#475569")
    ax_roof.set_xlabel("Arithmetic Intensity (FLOP / Byte)", fontsize=10.5)
    ax_roof.set_ylabel("Attained Performance (GFLOP/s)", fontsize=10.5)
    ax_roof.set_title("Tesla T4 Roofline (Memory-Bound Decode)", fontsize=11.5)
    ax_roof.set_xlim(0.2, 400.0)
    ax_roof.set_ylim(20.0, 90000.0)
    ax_roof.grid(True, which="both", linestyle="--", alpha=0.3)
    ax_roof.legend(loc="lower right", fontsize=7.5, ncol=1, frameon=True)

    # Panel 2: Achieved DRAM Bandwidth (GB/s & % peak)
    ordered = sorted(subset, key=lambda r: r["eff_bw_gb_s"])
    y_pos = np.arange(len(ordered))
    bws = [r["eff_bw_gb_s"] for r in ordered]
    pcts = [r["pct_peak_bw"] for r in ordered]
    labels = [label_for(r["variant"]) for r in ordered]
    colors = [color_for(r["variant"]) for r in ordered]

    bars = ax_bw.barh(y_pos, bws, color=colors, edgecolor="#1e293b", linewidth=0.5)
    ax_bw.axvline(T4_PEAK_BW_GB_S, color="#dc2626", linestyle="--", linewidth=1.4, label="T4 Theoretical Peak (320 GB/s)")
    ax_bw.axvline(175.0, color="#059669", linestyle=":", linewidth=1.4, label="INT8 Target (175 GB/s / 55%)")

    for b, bw, pct in zip(bars, bws, pcts):
        ax_bw.text(
            bw + 4.0,
            b.get_y() + b.get_height() / 2.0,
            f"{bw:.1f} GB/s ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8,
        )

    ax_bw.set_yticks(y_pos)
    ax_bw.set_yticklabels(labels, fontsize=9)
    ax_bw.set_xlabel("Effective Decode DRAM Bandwidth (GB/s)", fontsize=10.5)
    ax_bw.set_title(f"Achieved DRAM Bandwidth (p={target_workload[0]}, g={target_workload[1]})", fontsize=11.5)
    ax_bw.set_xlim(0, T4_PEAK_BW_GB_S * 1.24)
    ax_bw.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bw.set_axisbelow(True)
    ax_bw.legend(loc="lower right", fontsize=8, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def categorize_kernel(kernel_name: str) -> str:
    k = kernel_name.lower()
    if "gemv" in k or "gemm" in k or "matmul" in k or "cublas" in k:
        return "Linear GEMV/GEMM"
    if "attention" in k or "gqa" in k:
        return "Decode GQA Attention"
    if "rmsnorm" in k or "residual" in k:
        return "RMSNorm / Residual"
    if "rope" in k or "kv_cache" in k or "kv_append" in k:
        return "RoPE + KV Append"
    if "swiglu" in k:
        return "SwiGLU"
    if "embedding" in k or "quantize" in k:
        return "Embedding / Act Quant"
    return "Other"


def parse_op_breakdown_csv(csv_path: Path) -> list[dict[str, float | str]]:
    """Supports either simplified (op,duration_us,dram_pct) or raw `ncu --csv` export."""
    lines = [
        ln
        for ln in csv_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("==")
    ]
    if not lines:
        raise ValueError(f"Empty Nsight Compute CSV: {csv_path}")

    reader = csv.DictReader(lines)
    cols = set(reader.fieldnames or [])

    if {"op", "duration_us", "dram_pct"}.issubset(cols):
        out = []
        for row in reader:
            out.append(
                {
                    "op": row["op"].strip(),
                    "duration_us": float(row["duration_us"]),
                    "dram_pct": float(row["dram_pct"]),
                }
            )
        return out

    # Raw `ncu --csv` format: Kernel Name, Metric Name, Metric Value, Metric Unit
    grouped_us: dict[str, float] = defaultdict(float)
    grouped_bw: dict[str, list[float]] = defaultdict(list)
    for row in reader:
        kname = row.get("Kernel Name", row.get("Name", "")).strip()
        mname = row.get("Metric Name", "").strip()
        mval_raw = row.get("Metric Value", "").replace(",", "").strip()
        munit = row.get("Metric Unit", "").strip().lower()
        if not kname or not mval_raw:
            continue
        try:
            mval = float(mval_raw)
        except ValueError:
            continue
        cat = categorize_kernel(kname)
        if "time_duration" in mname or "Duration" in mname:
            if munit == "ns" or munit == "nsecond":
                mval /= 1000.0
            elif munit == "ms" or munit == "msecond":
                mval *= 1000.0
            grouped_us[cat] += mval
        elif "dram__throughput" in mname:
            grouped_bw[cat].append(mval)

    if not grouped_us:
        raise ValueError(f"Could not extract kernel duration metrics from {csv_path}")

    out = []
    for cat, dur_us in grouped_us.items():
        bw_list = grouped_bw.get(cat, [0.0])
        out.append(
            {
                "op": cat,
                "duration_us": dur_us,
                "dram_pct": float(np.mean(bw_list)),
            }
        )
    return sorted(out, key=lambda r: float(r["duration_us"]), reverse=True)


def plot_per_op_breakdown(ncu_csv: Path, out_path: Path) -> None:
    ops = parse_op_breakdown_csv(ncu_csv)
    ops_sorted = sorted(ops, key=lambda r: float(r["duration_us"]))

    labels = [str(r["op"]) for r in ops_sorted]
    durs = [float(r["duration_us"]) for r in ops_sorted]
    total_us = max(sum(durs), 1e-9)
    shares = [100.0 * d / total_us for d in durs]
    dram_pcts = [float(r["dram_pct"]) for r in ops_sorted]

    fig, (ax_lat, ax_bw) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    y_pos = np.arange(len(labels))

    bars_lat = ax_lat.barh(y_pos, durs, color="#2563eb", edgecolor="#1e293b", linewidth=0.5)
    for b, dur, share in zip(bars_lat, durs, shares):
        ax_lat.text(
            dur + max(durs) * 0.02,
            b.get_y() + b.get_height() / 2.0,
            f"{dur:.1f} us ({share:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax_lat.set_yticks(y_pos)
    ax_lat.set_yticklabels(labels, fontsize=9.5)
    ax_lat.set_xlabel("Decode Step Time (microseconds)", fontsize=10.5)
    ax_lat.set_title("Per-Operator Decode Latency Breakdown", fontsize=11.5)
    ax_lat.set_xlim(0, max(durs) * 1.28)
    ax_lat.grid(axis="x", linestyle="--", alpha=0.35)
    ax_lat.set_axisbelow(True)

    bars_bw = ax_bw.barh(y_pos, dram_pcts, color="#059669", edgecolor="#1e293b", linewidth=0.5)
    for b, pct in zip(bars_bw, dram_pcts):
        ax_bw.text(
            pct + 1.5,
            b.get_y() + b.get_height() / 2.0,
            f"{pct:.1f}%",
            va="center",
            fontsize=8.5,
        )
    ax_bw.axvline(55.0, color="#d97706", linestyle=":", linewidth=1.2, label="55% Target")
    ax_bw.set_yticks(y_pos)
    ax_bw.set_yticklabels(labels, fontsize=9.5)
    ax_bw.set_xlabel("Achieved DRAM Throughput (% of T4 320 GB/s Peak)", fontsize=10.5)
    ax_bw.set_title("Nsight Compute Per-Operator DRAM Utilization", fontsize=11.5)
    ax_bw.set_xlim(0, 108.0)
    ax_bw.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bw.set_axisbelow(True)
    ax_bw.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate benchmark & roofline plots")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("bench/results/t4_tinyllama.csv"),
        help="Input benchmark CSV in PRD Section 8.4 format",
    )
    parser.add_argument(
        "--ncu-csv",
        type=Path,
        default=None,
        help="Optional Nsight Compute per-operator CSV for latency/DRAM breakdown chart",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("bench/results/plots"),
        help="Output directory for generated PNG charts",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=0,
        help="Optional prompt_len filter for roofline/bandwidth panel",
    )
    parser.add_argument(
        "--gen-len",
        type=int,
        default=0,
        help="Optional gen_len filter for roofline/bandwidth panel",
    )
    args = parser.parse_args(argv)

    rows = load_benchmark_rows(args.csv)
    target_wl = (args.prompt_len, args.gen_len) if (args.prompt_len > 0 and args.gen_len > 0) else None

    plot_decode_comparison(rows, args.out_dir / "decode_tok_s_comparison.png")
    plot_roofline_and_bandwidth(rows, args.out_dir / "roofline_t4_bandwidth.png", target_wl)

    if args.ncu_csv is not None and args.ncu_csv.is_file():
        plot_per_op_breakdown(args.ncu_csv, args.out_dir / "per_op_latency_breakdown.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
