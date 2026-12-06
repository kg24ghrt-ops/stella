"""Evaluation entry point for Stella M1 (inference only, no training)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from stella.inference import StellaInferenceAPI
from stella.model.model import StellaForMaskedLM


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stella M1 evaluation")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--tokenizer-path", type=str, default=None)
    parser.add_argument("--num-passes", type=int, default=3)
    parser.add_argument("--text-a", type=str, default="hello world")
    parser.add_argument("--text-b", type=str, default="hello world")
    args = parser.parse_args(argv)

    api = StellaInferenceAPI.from_pretrained(
        args.model_path, tokenizer_path=args.tokenizer_path, num_passes=args.num_passes
    )

    emb_a = api.sentence_embedding(api.tokenize(args.text_a) if api.tokenizer else [0])
    emb_b = api.sentence_embedding(api.tokenize(args.text_b) if api.tokenizer else [0])
    sim = torch.nn.functional.cosine_similarity(emb_a, emb_b, dim=-1)
    print(f"Similarity('{args.text_a}', '{args.text_b}') = {sim.item():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
