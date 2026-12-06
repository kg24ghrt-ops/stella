"""Tokenizer training entry point for Stella M1.

Trains a tokenizer from locally supplied text files. No corpus is selected or
downloaded here; the caller provides file paths.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from stella.tokenizer import StellaTokenizer, StellaTokenizerConfig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stella M1 tokenizer training")
    parser.add_argument("--files", type=str, nargs="+", required=True, help="Local text files")
    parser.add_argument("--output-dir", type=str, default="./tokenizer")
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args(argv)

    config = StellaTokenizerConfig(vocab_size=args.vocab_size)
    tokenizer = StellaTokenizer(config)
    tokenizer.train_from_files(args.files, vocab_size=args.vocab_size)
    tokenizer.save(args.output_dir)
    print(f"Tokenizer saved to {args.output_dir} (vocab_size={tokenizer.vocab_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
