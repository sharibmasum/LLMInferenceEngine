#!/usr/bin/env python3
"""Render Markdown summary tables from benchmark, perplexity, and Nsight CSVs."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))

import plot_results  # noqa: E402


def read_metadata_comments(csv_path: Path) -> list[str]:
    return [
        ln.lstrip("#").strip()
        for ln in csv_path.read_text(encoding="utf-8").splitlines()
        if ln.strip().startswith("#")
    ]


def format_benchmark_table(
    rows: list[dict[str, Any]],
    prompt_len: int = 0,
    gen_len: int = 0,
) -> str:
    filtered = rows
    if prompt_len > 0 and gen_len > 0:
        filtered = [
            r
            for r in rows
            if r["prompt_len"] == prompt_len and r["gen_len"] == gen_len
        ]
    if not filtered:
        raise ValueError(
            f"No benchmark rows match prompt_len={prompt_len}, gen_len={gen_len}"
        )

    lines = [
        "| Variant | Precision | Workload | Prefill (`tok/s`) | Decode Median (`tok/s`) | Decode p95 (`tok/s`) | Achieved BW (`GB/s`) | % T4 Peak | VRAM (`MB`) | WikiText-2 PPL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in filtered:
        label = plot_results.label_for(r["variant"])
        workload = f"p={r['prompt_len']}, g={r['gen_len']}"
        ppl = r["ppl_wikitext2"] if r["ppl_wikitext2"] else "NA"
        lines.append(
            f"| {label} | `{r['precision']}` | `{workload}` | "
            f"`{r['prefill_tok_s']:.2f}` | **`{r['decode_tok_s_median']:.2f}`** | "
            f"`{r['decode_tok_s_p95']:.2f}` | `{r['eff_bw_gb_s']:.2f}` | "
            f"`{r['pct_peak_bw']:.2f}%` | `{r['vram_mb']:.2f}` | `{ppl}` |"
        )
    return "\n".join(lines)


def format_ppl_table(ppl_csv: Path) -> str:
    lines_raw = [
        ln
        for ln in ppl_csv.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(lines_raw) < 2:
        raise ValueError(f"Perplexity CSV has no data rows: {ppl_csv}")

    rows = list(csv.DictReader(lines_raw))
    out = [
        "| Variant | Precision | Scored Tokens | Perplexity | Δ PPL vs PT FP32 | WT2 Top-1 vs FP32 | Prompt Top-1 vs FP32 | Prompt Top-5 Overlap | Prompt Cos Sim |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        wt2 = r.get("wt2_top1_agree_fp32_pct", "NA").strip()
        p1 = r.get("prompt_top1_agree_fp32_pct", "NA").strip()
        p5 = r.get("prompt_top5_overlap_fp32_pct", "NA").strip()
        wt2_fmt = f"{wt2}%" if wt2 != "NA" else "NA"
        p1_fmt = f"{p1}%" if p1 != "NA" else "NA"
        p5_fmt = f"{p5}%" if p5 != "NA" else "NA"
        out.append(
            f"| `{r['variant'].strip()}` | `{r['precision'].strip()}` | "
            f"`{r['scored_tokens'].strip()}` | `{r['perplexity'].strip()}` | "
            f"`{r.get('ppl_delta_vs_pt_fp32', 'NA').strip()}` | `{wt2_fmt}` | "
            f"`{p1_fmt}` | `{p5_fmt}` | `{r.get('prompt_cos_sim_fp32', 'NA').strip()}` |"
        )
    return "\n".join(out)


def format_ncu_table(ncu_csv: Path) -> str:
    ops = plot_results.parse_op_breakdown_csv(ncu_csv)
    total_us = max(sum(float(op["duration_us"]) for op in ops), 1e-9)
    out = [
        "| Operator Category | Decode Step Time (`us`) | Share of Step | Achieved DRAM Throughput (% T4 Peak) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for op in ops:
        dur = float(op["duration_us"])
        share = 100.0 * dur / total_us
        dram_pct = float(op["dram_pct"])
        out.append(
            f"| {op['op']} | `{dur:.1f}` | `{share:.1f}%` | `{dram_pct:.1f}%` |"
        )
    return "\n".join(out)


def render_summary(
    bench_csv: Path | None,
    ppl_csv: Path | None,
    ncu_csv: Path | None,
    prompt_len: int = 0,
    gen_len: int = 0,
) -> str:
    sections: list[str] = ["# Benchmark Summary Tables", ""]

    if bench_csv is not None and bench_csv.is_file():
        metas = read_metadata_comments(bench_csv)
        rows = plot_results.load_benchmark_rows(bench_csv)
        sections.append("## Throughput & Roofline Bandwidth")
        sections.append("")
        for m in metas:
            sections.append(f"> Provenance: `{m}`")
            sections.append("")
        sections.append(format_benchmark_table(rows, prompt_len, gen_len))
        sections.append("")

    if ppl_csv is not None and ppl_csv.is_file():
        metas = read_metadata_comments(ppl_csv)
        sections.append("## WikiText-2 Perplexity & Greedy Token Agreement")
        sections.append("")
        for m in metas:
            sections.append(f"> Provenance: `{m}`")
            sections.append("")
        sections.append(format_ppl_table(ppl_csv))
        sections.append("")

    if ncu_csv is not None and ncu_csv.is_file():
        sections.append("## Nsight Compute Per-Operator Breakdown")
        sections.append("")
        sections.append(format_ncu_table(ncu_csv))
        sections.append("")

    if len(sections) == 2:
        raise FileNotFoundError(
            "No input CSVs found among --bench-csv, --ppl-csv, and --ncu-csv"
        )
    return "\n".join(sections).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render Markdown summary tables from benchmark/PPL/Nsight CSVs"
    )
    parser.add_argument(
        "--bench-csv",
        type=Path,
        default=Path("bench/results/t4_tinyllama.csv"),
        help="Path to Section 8.4 benchmark CSV",
    )
    parser.add_argument(
        "--ppl-csv",
        type=Path,
        default=Path("bench/results/ppl_wikitext2.csv"),
        help="Path to WikiText-2 perplexity CSV",
    )
    parser.add_argument(
        "--ncu-csv",
        type=Path,
        default=Path("bench/results/profiles/ncu_ops.csv"),
        help="Path to Nsight Compute per-operator CSV",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=0,
        help="Optional prompt_len filter for benchmark table",
    )
    parser.add_argument(
        "--gen-len",
        type=int,
        default=0,
        help="Optional gen_len filter for benchmark table",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output Markdown path (prints to stdout if omitted)",
    )
    args = parser.parse_args(argv)

    markdown = render_summary(
        bench_csv=args.bench_csv,
        ppl_csv=args.ppl_csv,
        ncu_csv=args.ncu_csv,
        prompt_len=args.prompt_len,
        gen_len=args.gen_len,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
        print(f"Wrote Markdown summary tables -> {args.out}")
    else:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
