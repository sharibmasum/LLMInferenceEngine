#!/usr/bin/env python3
"""Compare two little-endian FP32 binary tensors (logits or layer activation dumps)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def load_f32_bin(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Binary file not found: {path}")
    return np.fromfile(path, dtype="<f4")


def topk_indices(vec: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    k = min(k, vec.size)
    idx = np.argpartition(vec, -k)[-k:]
    idx = idx[np.argsort(vec[idx])[::-1]]
    return [(int(i), float(vec[i])) for i in idx]


def compare_arrays(
    ref: np.ndarray,
    actual: np.ndarray,
    vocab_size: int | None,
    max_abs_tol: float,
    require_top1: bool,
    require_top5: bool,
) -> int:
    if ref.size != actual.size:
        print(
            f"FAIL: element count mismatch (ref={ref.size}, actual={actual.size})",
            file=sys.stderr,
        )
        return 1

    if not np.all(np.isfinite(actual)):
        print("FAIL: actual tensor contains NaN or Inf values", file=sys.stderr)
        return 1

    diff = np.abs(ref.astype(np.float64) - actual.astype(np.float64))
    max_abs_err = float(diff.max()) if diff.size > 0 else 0.0
    mean_abs_err = float(diff.mean()) if diff.size > 0 else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size > 0 else 0.0

    ref_norm = float(np.linalg.norm(ref.astype(np.float64)))
    act_norm = float(np.linalg.norm(actual.astype(np.float64)))
    if ref_norm > 0.0 and act_norm > 0.0:
        cosine_sim = float(
            np.dot(ref.astype(np.float64), actual.astype(np.float64))
            / (ref_norm * act_norm)
        )
    else:
        cosine_sim = 1.0 if max_abs_err == 0.0 else 0.0

    print(f"Elements:      {ref.size:,}")
    print(f"Max abs err:   {max_abs_err:.6e} (tol={max_abs_tol:.6e})")
    print(f"Mean abs err:  {mean_abs_err:.6e}")
    print(f"RMSE:          {rmse:.6e}")
    print(f"Cosine sim:    {cosine_sim:.8f}")

    passed = max_abs_err <= max_abs_tol

    if vocab_size is not None:
        if ref.size % vocab_size != 0:
            print(
                f"FAIL: tensor length {ref.size} is not divisible by vocab_size={vocab_size}",
                file=sys.stderr,
            )
            return 1
        ref_last = ref[-vocab_size:]
        act_last = actual[-vocab_size:]
        ref_top5 = topk_indices(ref_last, k=5)
        act_top5 = topk_indices(act_last, k=5)
        ref_ids = [t[0] for t in ref_top5]
        act_ids = [t[0] for t in act_top5]

        print(f"Ref top-5 IDs: {ref_ids} ({[round(t[1], 4) for t in ref_top5]})")
        print(f"Act top-5 IDs: {act_ids} ({[round(t[1], 4) for t in act_top5]})")

        top1_ok = ref_ids[0] == act_ids[0]
        top5_ok = ref_ids == act_ids
        if require_top1 and not top1_ok:
            print(
                f"FAIL: top-1 token mismatch (ref={ref_ids[0]}, actual={act_ids[0]})",
                file=sys.stderr,
            )
            passed = False
        if require_top5 and not top5_ok:
            print(
                f"FAIL: top-5 token order mismatch (ref={ref_ids}, actual={act_ids})",
                file=sys.stderr,
            )
            passed = False

    if passed:
        print("STATUS: PASS")
        return 0

    print("STATUS: FAIL", file=sys.stderr)
    return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two FP32 binary dumps (logits or layer activations)."
    )
    parser.add_argument("--ref", type=Path, required=True, help="Reference FP32 .bin file")
    parser.add_argument("--actual", type=Path, required=True, help="Actual FP32 .bin file")
    parser.add_argument(
        "--max-abs-tol",
        type=float,
        default=1e-4,
        help="Maximum allowed absolute error (default: 1e-4 for CPU FP32)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Vocabulary size to enable top-5 / top-1 logit comparison on the last position",
    )
    parser.add_argument(
        "--no-top1-check",
        action="store_true",
        help="Do not fail on top-1 token mismatch when --vocab-size is set",
    )
    parser.add_argument(
        "--require-top5",
        action="store_true",
        help="Require exact top-5 token ID order match when --vocab-size is set",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ref = load_f32_bin(args.ref)
    actual = load_f32_bin(args.actual)
    code = compare_arrays(
        ref=ref,
        actual=actual,
        vocab_size=args.vocab_size,
        max_abs_tol=args.max_abs_tol,
        require_top1=not args.no_top1_check,
        require_top5=args.require_top5,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
