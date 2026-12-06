"""Manual training entry point for Stella M1.

Actual training is launched by the user inside the Hugging Face CPU container.
This script does not start training automatically; it parses arguments and runs
the Trainer when invoked explicitly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from stella.data.dataset import DataConfig, load_text_dataset
from stella.training import (
    StellaTrainingArguments,
    SyntheticTextDataset,
    Trainer,
    mlm_collator,
    set_seed,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stella M1 manual training")
    parser.add_argument("--objective", choices=["mlm", "contrastive", "classification"], default="mlm")
    parser.add_argument("--train-path", type=str, default=None)
    parser.add_argument("--validation-path", type=str, default=None)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--intermediate-size", type=int, default=384)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--num-recurrent-passes", type=int, default=3)
    parser.add_argument("--mlm-probability", type=float, default=0.15)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data (CI smoke mode).")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    set_seed(args.seed)

    training_args = StellaTrainingArguments(
        objective=args.objective,
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        head_dim=args.head_dim,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=args.max_seq_length,
        local_attention_window=128,
        global_attention_layers=(3, 6),
        num_recurrent_passes=args.num_recurrent_passes,
        mlm_probability=args.mlm_probability,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )

    if args.synthetic:
        train_dataset = SyntheticTextDataset(
            num_examples=512, seq_length=args.max_seq_length, vocab_size=args.vocab_size, seed=args.seed
        )
        eval_dataset = SyntheticTextDataset(
            num_examples=64, seq_length=args.max_seq_length, vocab_size=args.vocab_size, seed=args.seed + 1
        )
    else:
        if not args.train_path:
            print("Error: --train-path required unless --synthetic is set.", file=sys.stderr)
            return 2
        data_config = DataConfig(train_path=args.train_path, validation_path=args.validation_path)
        train_dataset = load_text_dataset(args.train_path, data_config)
        eval_dataset = load_text_dataset(args.validation_path, data_config) if args.validation_path else None

    data_collator = (
        mlm_collator(
            tokenizer_mask_id=3,
            pad_id=0,
            vocab_size=args.vocab_size,
            mlm_probability=args.mlm_probability,
            special_token_ids=[1, 2, 4, 5],  # BOS, EOS, CLS, SEP
        )
        if args.objective == "mlm"
        else None
    )

    trainer = Trainer(
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    metrics = trainer.train()
    print(f"Training complete. global_step={metrics['global_step']}")
    if trainer.eval_dataset is not None:
        eval_metrics = trainer.evaluate()
        print(f"Evaluation: {eval_metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
