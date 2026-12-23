#!/usr/bin/env python3
"""Offline per-output-row symmetric INT8 quantizer exporting the 64-byte aligned .q8 format.

Binary layout (little-endian, PRD Section 8.2):
  [0..8)    Magic: "LLMQ8\\0\\0\\0" (8 bytes)
  [8..12)   Version: uint32 (= 1)
  [12..20)  HeaderJSONLen: uint64
  [20..20+L) UTF-8 JSON header containing ModelConfig + tensor directory
  [pad]     Zero-padding to 64-byte alignment
  [payload] 64-byte aligned tensor payloads + per-row FP32 scale vectors

Quantization formula per output row r:
  scale[r] = max_c(|W[r, c]|) / 127.0f   (1.0f if row is all zeros)
  W_q[r, c] = clamp(round(W[r, c] / scale[r]), -127, 127)  # int8
  Dequant:  W_hat[r, c] = float(W_q[r, c]) * scale[r]
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from safetensors import safe_open

MAGIC = b"LLMQ8\x00\x00\x00"
FORMAT_VERSION = 1
ALIGNMENT = 64

LINEAR_PROJ_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def align_up(offset: int, alignment: int = ALIGNMENT) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


def should_quantize_tensor(name: str, quantize_lm_head: bool) -> bool:
    if name.startswith("model.layers.") and name.endswith(LINEAR_PROJ_SUFFIXES):
        return True
    if quantize_lm_head and name == "lm_head.weight":
        return True
    return False


def quantize_rowwise_int8(weight: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Symmetric per-output-row INT8 quantization of a 2D [out_dim, in_dim] matrix."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor for Q8_0_ROW, got shape {weight.shape}")
    w_f32 = np.ascontiguousarray(weight, dtype=np.float32)
    max_abs = np.max(np.abs(w_f32), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w_f32 / scales[:, None]), -127.0, 127.0).astype(np.int8)

    dequant = q.astype(np.float32) * scales[:, None]
    diff = np.abs(w_f32 - dequant)
    max_err = float(np.max(diff)) if diff.size > 0 else 0.0
    rmse = float(np.sqrt(np.mean(diff * diff))) if diff.size > 0 else 0.0
    return np.ascontiguousarray(q), np.ascontiguousarray(scales), max_err, rmse


def extract_model_config(raw_cfg: Dict) -> Dict:
    rope_theta = raw_cfg.get("rope_theta")
    if rope_theta is None and isinstance(raw_cfg.get("rope_parameters"), dict):
        rope_theta = raw_cfg["rope_parameters"].get("rope_theta")
    if rope_theta is None:
        rope_theta = 10000.0

    num_heads = int(raw_cfg["num_attention_heads"])
    num_kv_heads = int(raw_cfg.get("num_key_value_heads", num_heads))
    return {
        "vocab_size": int(raw_cfg["vocab_size"]),
        "hidden_size": int(raw_cfg["hidden_size"]),
        "intermediate_size": int(raw_cfg["intermediate_size"]),
        "num_hidden_layers": int(raw_cfg["num_hidden_layers"]),
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "max_position_embeddings": int(raw_cfg["max_position_embeddings"]),
        "rms_norm_eps": float(raw_cfg.get("rms_norm_eps", 1e-5)),
        "rope_theta": float(rope_theta),
        "tie_word_embeddings": bool(raw_cfg.get("tie_word_embeddings", False)),
    }


def load_tensor_f32(st_handle, name: str) -> np.ndarray:
    """Loads a safetensors tensor as float32 numpy array (handles F32, F16, BF16)."""
    try:
        arr = st_handle.get_tensor(name)
        return np.ascontiguousarray(arr, dtype=np.float32)
    except TypeError:
        # numpy safetensors backend raises TypeError on BF16; fall back to torch if present
        import torch

        with safe_open(st_handle._filename, framework="pt", device="cpu") as pt_f:  # type: ignore[attr-defined]
            return pt_f.get_tensor(name).to(torch.float32).contiguous().numpy()


def quantize_checkpoint(
    model_dir: Path,
    out_path: Path,
    quantize_lm_head: bool = False,
    non_quant_dtype: str = "f16",
) -> Dict:
    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {model_dir}")

    with config_path.open("r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    model_cfg = extract_model_config(raw_cfg)

    non_quant_dtype = non_quant_dtype.lower()
    if non_quant_dtype not in ("f16", "f32"):
        raise ValueError(f"Unsupported --non-quant-dtype '{non_quant_dtype}' (expected f16 or f32)")
    np_non_quant = np.float16 if non_quant_dtype == "f16" else np.float32
    tag_non_quant = "F16" if non_quant_dtype == "f16" else "F32"

    # Prefer torch backend when available so BF16 checkpoints convert cleanly.
    use_torch = False
    try:
        import torch  # noqa: F401
        use_torch = True
    except ImportError:
        use_torch = False

    framework = "pt" if use_torch else "np"
    payload_blobs: List[Tuple[str, bytes, bytes | None]] = []
    tensor_meta: Dict[str, Dict] = {}

    quantized_count = 0
    unquantized_count = 0
    worst_max_err = 0.0
    sum_sq_rmse = 0.0

    with safe_open(str(weights_path), framework=framework, device="cpu") as st:
        names = sorted(st.keys())
        for name in names:
            raw_t = st.get_tensor(name)
            if use_torch:
                import torch
                arr_f32 = raw_t.to(torch.float32).contiguous().numpy()
            else:
                arr_f32 = np.ascontiguousarray(raw_t, dtype=np.float32)

            shape = [int(d) for d in arr_f32.shape]
            if should_quantize_tensor(name, quantize_lm_head):
                q_arr, scales, max_err, rmse = quantize_rowwise_int8(arr_f32)
                data_bytes = q_arr.tobytes()
                scale_bytes = scales.tobytes()
                tensor_meta[name] = {
                    "dtype": "Q8_0_ROW",
                    "shape": shape,
                    "data_offset": 0,
                    "data_bytes": len(data_bytes),
                    "scale_offset": 0,
                    "scale_bytes": len(scale_bytes),
                }
                payload_blobs.append((name, data_bytes, scale_bytes))
                quantized_count += 1
                worst_max_err = max(worst_max_err, max_err)
                sum_sq_rmse += rmse * rmse
            else:
                cast_arr = np.ascontiguousarray(arr_f32, dtype=np_non_quant)
                data_bytes = cast_arr.tobytes()
                tensor_meta[name] = {
                    "dtype": tag_non_quant,
                    "shape": shape,
                    "data_offset": 0,
                    "data_bytes": len(data_bytes),
                    "scale_offset": 0,
                    "scale_bytes": 0,
                }
                payload_blobs.append((name, data_bytes, None))
                unquantized_count += 1

    # Compute exact absolute file offsets iteratively until JSON header size stabilizes
    # (offset digit widths can change header length by a few bytes on the first pass).
    header_obj = {
        "format": "LLMQ8",
        "version": FORMAT_VERSION,
        "quant_scheme": "Q8_0_ROW",
        "scale_dtype": "F32",
        "quantized_lm_head": bool(quantize_lm_head),
        "config": model_cfg,
        "tensors": tensor_meta,
    }

    header_bytes = b""
    payload_start = 0
    for _ in range(8):
        header_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        new_payload_start = align_up(20 + len(header_bytes), ALIGNMENT)
        cursor = new_payload_start
        for name, data_bytes, scale_bytes in payload_blobs:
            meta = tensor_meta[name]
            meta["data_offset"] = cursor
            cursor = align_up(cursor + len(data_bytes), ALIGNMENT)
            if scale_bytes is not None:
                meta["scale_offset"] = cursor
                cursor = align_up(cursor + len(scale_bytes), ALIGNMENT)
            else:
                meta["scale_offset"] = 0

        updated_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if align_up(20 + len(updated_bytes), ALIGNMENT) == new_payload_start and updated_bytes == header_bytes:
            payload_start = new_payload_start
            break
        header_bytes = updated_bytes
        payload_start = new_payload_start
    else:
        raise RuntimeError("Failed to converge .q8 header offsets")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IQ", FORMAT_VERSION, len(header_bytes)))
        f.write(header_bytes)
        pad = payload_start - f.tell()
        if pad < 0:
            raise RuntimeError("Internal .q8 header alignment error")
        if pad > 0:
            f.write(b"\x00" * pad)

        for name, data_bytes, scale_bytes in payload_blobs:
            meta = tensor_meta[name]
            cur_pos = f.tell()
            if cur_pos != meta["data_offset"]:
                raise RuntimeError(
                    f"Offset mismatch for {name}: file pos {cur_pos} != {meta['data_offset']}"
                )
            f.write(data_bytes)
            next_pos = align_up(f.tell(), ALIGNMENT)
            if next_pos > f.tell():
                f.write(b"\x00" * (next_pos - f.tell()))

            if scale_bytes is not None:
                if f.tell() != meta["scale_offset"]:
                    raise RuntimeError(
                        f"Scale offset mismatch for {name}: file pos {f.tell()} != {meta['scale_offset']}"
                    )
                f.write(scale_bytes)
                next_pos = align_up(f.tell(), ALIGNMENT)
                if next_pos > f.tell():
                    f.write(b"\x00" * (next_pos - f.tell()))

    total_bytes = out_path.stat().st_size
    avg_rmse = math.sqrt(sum_sq_rmse / max(1, quantized_count))
    return {
        "out_path": str(out_path),
        "total_bytes": total_bytes,
        "quantized_tensors": quantized_count,
        "unquantized_tensors": unquantized_count,
        "worst_max_err": worst_max_err,
        "mean_tensor_rmse": avg_rmse,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Quantize a HuggingFace Llama .safetensors checkpoint to 64-byte aligned .q8 format."
    )
    parser.add_argument("--model", required=True, help="Directory with config.json and model.safetensors")
    parser.add_argument("--out", required=True, help="Output .q8 file path")
    parser.add_argument(
        "--quantize-lm-head",
        action="store_true",
        help="Also quantize lm_head.weight to Q8_0_ROW (default: keep in F16/F32)",
    )
    parser.add_argument(
        "--non-quant-dtype",
        choices=["f16", "f32"],
        default="f16",
        help="Storage dtype for non-quantized tensors (norms, embeddings, lm_head; default: f16)",
    )
    args = parser.parse_args()

    stats = quantize_checkpoint(
        model_dir=Path(args.model),
        out_path=Path(args.out),
        quantize_lm_head=args.quantize_lm_head,
        non_quant_dtype=args.non_quant_dtype,
    )
    size_mb = stats["total_bytes"] / (1024.0 * 1024.0)
    print(f"Wrote .q8 checkpoint: {stats['out_path']}")
    print(f"  Total size:          {size_mb:.2f} MiB ({stats['total_bytes']:,} bytes)")
    print(f"  Quantized tensors:   {stats['quantized_tensors']} (Q8_0_ROW + FP32 scales)")
    print(f"  Unquantized tensors: {stats['unquantized_tensors']} ({args.non_quant_dtype.upper()})")
    print(f"  Worst max abs err:   {stats['worst_max_err']:.6e}")
    print(f"  Mean tensor RMSE:    {stats['mean_tensor_rmse']:.6e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
