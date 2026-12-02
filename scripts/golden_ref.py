#!/usr/bin/env python3
"""Export PyTorch / HuggingFace FP32 golden reference logits and layer activations.

Output format (PRD Section 8.3):
  - prompt_tokens.bin : little-endian int32[T]
  - logits_ref.bin    : little-endian float32[T, vocab_size] (or float32[vocab_size] with --last-only)
  - meta.json         : JSON summary of tokens, shapes, and top-5 predicted IDs
  - layer_dumps/      : optional FP32 activations (embed, layer_{i}_post_attn, layer_{i}_out, final_norm)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def write_f32_bin(path: Path, tensor: torch.Tensor) -> None:
    arr = tensor.detach().cpu().to(dtype=torch.float32).contiguous().numpy()
    arr.astype("<f4", copy=False).tofile(path)


def write_i32_bin(path: Path, values: list[int]) -> None:
    arr = np.asarray(values, dtype="<i4")
    arr.tofile(path)


def unwrap_tensor(output: torch.Tensor | tuple) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


def parse_token_ids(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--tokens must contain at least one integer token ID")
    return [int(p) for p in parts]


def resolve_tokens(model_path: str, tokens_arg: str | None, prompt_arg: str | None) -> list[int]:
    if tokens_arg is not None and prompt_arg is not None:
        raise ValueError("Specify either --tokens or --prompt, not both")
    if tokens_arg is None and prompt_arg is None:
        raise ValueError("Must specify either --tokens or --prompt")
    if tokens_arg is not None:
        return parse_token_ids(tokens_arg)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return list(tokenizer.encode(prompt_arg, add_special_tokens=True))


def export_golden_reference(
    model_path: Path,
    tokens: list[int],
    out_dir: Path,
    dump_layers: bool,
    last_only: bool,
    device: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if dump_layers:
        (out_dir / "layer_dumps").mkdir(parents=True, exist_ok=True)

    torch.use_deterministic_algorithms(True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=model_path.exists(),
    )
    model.to(device)
    model.eval()

    handles = []
    dumped_files: list[str] = []

    if dump_layers:
        layer_dir = out_dir / "layer_dumps"

        def make_post_hook(filename: str):
            def _hook(_module, _inputs, output):
                t = unwrap_tensor(output)
                # Squeeze batch dimension [1, T, H] -> [T, H]
                write_f32_bin(layer_dir / filename, t[0])
                dumped_files.append(f"layer_dumps/{filename}")
            return _hook

        def make_pre_hook(filename: str):
            def _pre_hook(_module, inputs):
                t = unwrap_tensor(inputs)
                write_f32_bin(layer_dir / filename, t[0])
                dumped_files.append(f"layer_dumps/{filename}")
            return _pre_hook

        handles.append(model.model.embed_tokens.register_forward_hook(make_post_hook("embed.bin")))
        for idx, layer in enumerate(model.model.layers):
            handles.append(
                layer.post_attention_layernorm.register_forward_pre_hook(
                    make_pre_hook(f"layer_{idx}_post_attn.bin")
                )
            )
            handles.append(layer.register_forward_hook(make_post_hook(f"layer_{idx}_out.bin")))
        handles.append(model.model.norm.register_forward_hook(make_post_hook("final_norm.bin")))

    try:
        input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
        with torch.no_grad():
            outputs = model(input_ids=input_ids, use_cache=False)
            logits = outputs.logits[0].to(dtype=torch.float32)  # [T, vocab_size]
    finally:
        for h in handles:
            h.remove()

    write_i32_bin(out_dir / "prompt_tokens.bin", tokens)

    logits_to_save = logits[-1] if last_only else logits
    write_f32_bin(out_dir / "logits_ref.bin", logits_to_save)

    last_logits = logits[-1]
    top_vals, top_ids = torch.topk(last_logits, k=min(5, last_logits.numel()))
    top5 = [
        {"token_id": int(tid), "logit": float(val)}
        for tid, val in zip(top_ids.tolist(), top_vals.tolist())
    ]

    meta = {
        "model": str(model_path),
        "tokens": tokens,
        "seq_len": len(tokens),
        "hidden_size": int(model.config.hidden_size),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "vocab_size": int(model.config.vocab_size),
        "last_only": last_only,
        "logits_shape": list(logits_to_save.shape),
        "top5_last_token": top5,
        "layer_dumps": dumped_files,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Exported FP32 golden reference to {out_dir}")
    print(f"  seq_len:     {len(tokens)}")
    print(f"  logits:      {tuple(logits_to_save.shape)} -> {out_dir / 'logits_ref.bin'}")
    print(f"  top-5 IDs:   {[entry['token_id'] for entry in top5]}")
    if dump_layers:
        print(f"  layer dumps: {len(dumped_files)} files in {out_dir / 'layer_dumps'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HuggingFace PyTorch FP32 reference and export binary golden logits."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to local HuggingFace model directory (e.g., tests/fixtures/tiny_llama or models/tinyllama)",
    )
    parser.add_argument(
        "--tokens",
        type=str,
        default=None,
        help="Comma-separated input token IDs (e.g., 1,5,17,42)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Raw text prompt tokenized via AutoTokenizer (requires tokenizer files in --model)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for prompt_tokens.bin, logits_ref.bin, and optional layer_dumps/",
    )
    parser.add_argument(
        "--dump-layers",
        action="store_true",
        help="Also export per-layer FP32 activation checkpoints under layer_dumps/",
    )
    parser.add_argument(
        "--last-only",
        action="store_true",
        help="Export only the final position logits [vocab_size] instead of [T, vocab_size]",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device to run reference on (default: cpu)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokens = resolve_tokens(str(args.model), args.tokens, args.prompt)
    export_golden_reference(
        model_path=args.model,
        tokens=tokens,
        out_dir=args.out_dir,
        dump_layers=args.dump_layers,
        last_only=args.last_only,
        device=args.device,
    )


if __name__ == "__main__":
    main()
