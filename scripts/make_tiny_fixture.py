#!/usr/bin/env python3
"""Generate a deterministic 2-layer Llama-2/GQA safetensors fixture for CPU CI."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

# Locked synthetic 2-layer Llama/GQA hyperparameters (PRD Section 3 & FR-03)
DEFAULT_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "vocab_size": 256,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "attention_bias": False,
    "mlp_bias": False,
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tiny_llama(seed: int, dtype: torch.dtype) -> tuple[LlamaForCausalLM, dict]:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    config_dict = dict(DEFAULT_CONFIG)
    config_dict["torch_dtype"] = str(dtype).replace("torch.", "")

    config = LlamaConfig(**{
        k: v for k, v in DEFAULT_CONFIG.items()
        if k not in ("architectures", "model_type")
    })
    model = LlamaForCausalLM(config)

    # Use non-trivial deterministic weights (including RMSNorm gamma != 1.0)
    # so unit tests catch missing scale multiplications or transposed layouts.
    # Cast parameters (not non-persistent FP32 rotary_emb buffers) to target dtype.
    with torch.no_grad():
        for name, param in sorted(model.named_parameters()):
            if "norm" in name:
                noise = torch.randn(param.shape, dtype=torch.float32) * 0.05
                param.data = (1.0 + noise).to(dtype=dtype)
            else:
                init = torch.randn(param.shape, dtype=torch.float32) * 0.05
                param.data = init.to(dtype=dtype)

    model.eval()
    return model, config_dict


def export_fixture(out_dir: Path, seed: int, dtype_name: str, verify: bool) -> None:
    dtype = DTYPE_MAP[dtype_name]
    out_dir.mkdir(parents=True, exist_ok=True)

    model, config_dict = build_tiny_llama(seed=seed, dtype=dtype)

    # Write canonical sorted config.json for deterministic output
    config_path = out_dir / "config.json"
    config_path.write_text(
        json.dumps(config_dict, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Sort tensor keys so model.safetensors bytes are 100% deterministic
    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in sorted(model.state_dict().items())
    }
    weights_path = out_dir / "model.safetensors"
    save_file(state_dict, str(weights_path), metadata={"format": "pt"})

    total_params = sum(t.numel() for t in state_dict.values())
    weights_kb = weights_path.stat().st_size / 1024.0
    print(f"Exported tiny Llama fixture to {out_dir}")
    print(f"  dtype:         {dtype_name}")
    print(f"  tensors:       {len(state_dict)}")
    print(f"  parameters:    {total_params:,}")
    print(f"  weights size:  {weights_kb:.1f} KiB")
    print(f"  config sha256: {sha256_file(config_path)}")
    print(f"  model sha256:  {sha256_file(weights_path)}")

    if verify:
        reloaded = AutoModelForCausalLM.from_pretrained(
            str(out_dir),
            dtype=dtype,
            local_files_only=True,
        )
        reloaded.eval()
        for name, expected in state_dict.items():
            actual = reloaded.state_dict()[name]
            if not torch.equal(expected, actual):
                raise RuntimeError(f"Tensor mismatch after reload for {name}")
        with torch.no_grad():
            sample_ids = torch.tensor([[1, 5, 17, 42]], dtype=torch.long)
            out_orig = model(sample_ids).logits.float()
            out_reloaded = reloaded(sample_ids).logits.float()
            max_diff = (out_orig - out_reloaded).abs().max().item()
        if max_diff != 0.0:
            raise RuntimeError(f"Reloaded model diverged from original: max_diff={max_diff}")
        print(f"  HF reload check: OK (max_diff={max_diff:.1e}, logits shape={tuple(out_reloaded.shape)})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic synthetic 2-layer Llama safetensors fixture."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tests/fixtures/tiny_llama"),
        help="Destination directory for config.json and model.safetensors",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic weight generation (default: 42)",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(DTYPE_MAP.keys()),
        default="fp32",
        help="Weight dtype to export (default: fp32)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip HuggingFace AutoModelForCausalLM reload verification",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_fixture(
        out_dir=args.out_dir,
        seed=args.seed,
        dtype_name=args.dtype,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
