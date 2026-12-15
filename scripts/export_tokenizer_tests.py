#!/usr/bin/env python3
"""Export golden HuggingFace AutoTokenizer test corpora (55+ prompts) for C++ parity tests.

Supports:
  1. Exporting golden cases from a real HuggingFace model directory (e.g. models/tinyllama).
  2. Generating a compact deterministic SentencePiece-BPE fixture under
     tests/fixtures/tiny_tokenizer/ so CPU CI runs all 55+ cases offline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import AutoTokenizer, PreTrainedTokenizerFast

# 55 diverse prompts covering spaces, punctuation, code, UTF-8, emojis, chat templates,
# and embedded special tokens.
TEST_PROMPTS: list[str] = [
    "",
    " ",
    "  ",
    "   ",
    "\n",
    "\n\n",
    "\t",
    "a",
    "Hello",
    " Hello",
    "  Hello",
    "Hello ",
    "Hello  ",
    "Hello, world!",
    "The capital of France is",
    "Explain how a GPU cache works:",
    "1 + 1 = 2, 3.14159 * 2 = 6.28318",
    "0 1 2 3 4 5 6 7 8 9 10 100 1024 32000",
    "UPPERCASE lowercase Title Case camelCase snake_case kebab-case",
    "Punctuation: !@#$%^&*()_+-=[]{}|;':\",./<>?",
    "Quotes: 'single' \"double\" `backticks` ```code```",
    "Ellipsis... em-dash—en-dash–slash/backslash\\",
    "Multiple   internal    spaces   between   words.",
    "Line 1\nLine 2\nLine 3",
    "Windows\r\nnewlines\r\nhere",
    "Tabs\tbetween\tcolumns\t123",
    "int main() { return 0; }",
    "for (int i = 0; i < N; ++i) { y[i] = a * x[i] + b; }",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    '{"vocab_size": 32000, "hidden_size": 2048, "rope_theta": 10000.0}',
    "https://github.com/sharibmasum/LLMInferenceEngine",
    "user@example.com /path/to/model.safetensors",
    "NVIDIA Tesla T4 (sm_75, 16 GB GDDR6, 320 GB/s)",
    "RMSNorm -> QKV -> RoPE -> GQA -> SwiGLU -> LM Head",
    "café naïve résumé über façade",
    "¡Hola! ¿Cómo estás? Ça va bien, merci!",
    "Ελληνικά αβγδ π≈3.14",
    "Привет мир 2026",
    "日本語テスト 東京",
    "中文测试 人工智能",
    "한국어 테스트",
    "Emoji test: 😀🚀🔥🧠⚡",
    "Mixed 😀 text 🚀 with café and 123!",
    "😀",
    "😀😀😀",
    "<s>",
    "</s>",
    "<unk>",
    "<s>Hello</s>",
    "Hello</s>World",
    "Hello</s>\nWorld",
    "<s>Hello</s><s>World</s>",
    "<|system|>\nYou are a helpful assistant.</s>\n<|user|>\nWhat is CUDA?</s>\n<|assistant|>\n",
    "<|user|>\nWrite a C++17 RMSNorm kernel.</s>\n<|assistant|>\nHere is a clean implementation:",
    "In computer architecture, memory bandwidth often dominates single-token autoregressive decoding because each weight matrix is read once per token, yielding low arithmetic intensity far below the GPU roofline ridge point.",
]


def export_cases(tok, out_path: Path) -> None:
    cases = []
    for text in TEST_PROMPTS:
        ids_bos = list(tok.encode(text, add_special_tokens=True))
        ids_no_bos = list(tok.encode(text, add_special_tokens=False))
        decoded = tok.decode(ids_bos, skip_special_tokens=True)
        cases.append({
            "text": text,
            "ids_with_bos": ids_bos,
            "ids_no_bos": ids_no_bos,
            "decoded": decoded,
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"num_cases": len(cases), "cases": cases}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(cases)} golden tokenizer cases to {out_path}")


def build_tiny_ci_fixture(out_dir: Path) -> None:
    """Build a small deterministic SentencePiece-style BPE tokenizer matching TinyLlama's pipeline."""
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab: dict[str, int] = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
    }
    idx = 3
    # Full 256-entry <0xXX> byte-fallback table (identical to Llama/SentencePiece)
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = idx
        idx += 1

    # Printable ASCII characters + metaspace
    vocab["\u2581"] = idx
    idx += 1
    for code in range(33, 127):
        ch = chr(code)
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1

    # Representative BPE merges exercising multi-step merges, metaspace prefixes,
    # punctuation, code tokens, and common subwords.
    merge_pairs = [
        ("\u2581", "t"),
        ("\u2581t", "h"),
        ("\u2581th", "e"),
        ("\u2581", "T"),
        ("\u2581T", "h"),
        ("\u2581Th", "e"),
        ("i", "n"),
        ("e", "r"),
        ("a", "n"),
        ("o", "n"),
        ("e", "n"),
        ("r", "e"),
        ("a", "t"),
        ("s", "t"),
        ("o", "r"),
        ("\u2581", "a"),
        ("\u2581", "o"),
        ("\u2581o", "f"),
        ("\u2581", "i"),
        ("\u2581i", "s"),
        ("l", "l"),
        ("e", "ll"),
        ("H", "ell"),
        ("Hell", "o"),
        ("\u2581", "H"),
        ("\u2581H", "ell"),
        ("\u2581Hell", "o"),
        ("\u2581", "\u2581"),
        ("i", "nt"),
        ("n", "t"),
        ("c", "a"),
        ("ca", "p"),
        ("cap", "i"),
        ("capi", "t"),
        ("capit", "a"),
        ("capita", "l"),
        ("F", "r"),
        ("Fr", "an"),
        ("Fran", "c"),
        ("Franc", "e"),
        ("G", "P"),
        ("GP", "U"),
        ("C", "U"),
        ("CU", "D"),
        ("CUD", "A"),
        ("<", "|"),
        ("|", ">"),
    ]

    valid_merges: list[tuple[str, str]] = []
    for a, b in merge_pairs:
        if a in vocab and b in vocab:
            merged = a + b
            if merged not in vocab:
                vocab[merged] = idx
                idx += 1
            valid_merges.append((a, b))

    backend = Tokenizer(models.BPE(vocab=vocab, merges=valid_merges, unk_token="<unk>", byte_fallback=True))
    backend.add_special_tokens(["<unk>", "<s>", "</s>"])
    backend.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="\u2581", prepend_scheme="first", split=False
    )
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A",
        special_tokens=[("<s>", 1)],
    )
    backend.decoder = decoders.Sequence([
        decoders.Replace("\u2581", " "),
        decoders.ByteFallback(),
        decoders.Fuse(),
        decoders.Strip(" ", left=1, right=0),
    ])

    tok_json_path = out_dir / "tokenizer.json"
    backend.save(str(tok_json_path))

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    export_cases(fast_tok, out_dir / "golden_cases.json")
    print(f"Built tiny CI BPE tokenizer fixture in {out_dir} (vocab={len(vocab)}, merges={len(valid_merges)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export HuggingFace tokenizer parity test cases.")
    parser.add_argument("--model", type=Path, default=None, help="Local HF model directory")
    parser.add_argument("--out", type=Path, default=None, help="Output golden JSON path")
    parser.add_argument(
        "--make-ci-fixture",
        type=Path,
        default=None,
        help="Generate compact deterministic CI tokenizer fixture in this directory",
    )
    args = parser.parse_args()

    if args.make_ci_fixture is not None:
        build_tiny_ci_fixture(args.make_ci_fixture)

    if args.model is not None:
        out_path = args.out or (args.model / "tokenizer_golden_cases.json")
        tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        export_cases(tok, out_path)


if __name__ == "__main__":
    main()
