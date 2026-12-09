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

from stella.data.dataset import (
    DataConfig,
    build_contrastive_dataset,
    build_pair_dataset,
    build_text_dataset,
    classification_collator,
    contrastive_collator,
)
from stella.tokenizer import StellaTokenizer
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
    parser.add_argument("--tokenizer-path", type=str, default=None, help="Saved tokenizer directory")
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
    parser.add_argument(
        "--device", type=str, choices=["auto", "cpu", "cuda"], default="auto", help="Device: auto, cpu, or cuda"
    )
    parser.add_argument("--fp16", action="store_true", help="Use fp16 mixed precision (CUDA only).")
    parser.add_argument("--bf16", action="store_true", help="Use bf16 mixed precision (CUDA only).")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data (CI smoke mode).")
    return parser


def _load_tokenizer(args) -> StellaTokenizer:
    """Load a saved tokenizer for real-data training."""
    if not args.tokenizer_path:
        print(
            "Error: --tokenizer-path is required for real-data training.",
            file=sys.stderr,
        )
        sys.exit(2)
    return StellaTokenizer.load(args.tokenizer_path)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    set_seed(args.seed)

    # Resolve vocab size from the loaded tokenizer for real-data training so
    # the model embedding table matches the tokenizer vocabulary exactly.
    # Random MLM replacement tokens would otherwise exceed the embedding vocab.
    tokenizer = None
    if args.synthetic:
        vocab_size = args.vocab_size
    else:
        if not args.train_path:
            print("Error: --train-path required unless --synthetic is set.", file=sys.stderr)
            return 2
        tokenizer = _load_tokenizer(args)
        vocab_size = tokenizer.vocab_size
        if args.vocab_size != vocab_size:
            print(
                f"Error: --vocab-size ({args.vocab_size}) does not match tokenizer vocabulary size ({vocab_size}).",
                file=sys.stderr,
            )
            return 2

    training_args = StellaTrainingArguments(
        objective=args.objective,
        vocab_size=vocab_size,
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
        device=args.device,
        fp16=args.fp16,
        bf16=args.bf16,
    )

    if args.synthetic:
        train_dataset = SyntheticTextDataset(
            num_examples=512,
            seq_length=args.max_seq_length,
            vocab_size=args.vocab_size,
            seed=args.seed,
        )
        eval_dataset = SyntheticTextDataset(
            num_examples=64,
            seq_length=args.max_seq_length,
            vocab_size=args.vocab_size,
            seed=args.seed + 1,
        )
        data_collator = (
            mlm_collator(
                tokenizer_mask_id=3,
                pad_id=0,
                vocab_size=args.vocab_size,
                mlm_probability=args.mlm_probability,
                special_token_ids=[1, 2, 4, 5],
            )
            if args.objective == "mlm"
            else None
        )
    else:
        # tokenizer loaded above; vocab_size already resolved to tokenizer.vocab_size
        data_config = DataConfig(train_path=args.train_path, validation_path=args.validation_path)

        if args.objective == "mlm":
            train_dataset = build_text_dataset(args.train_path, tokenizer, args.max_seq_length, data_config)
            eval_dataset = (
                build_text_dataset(args.validation_path, tokenizer, args.max_seq_length, data_config)
                if args.validation_path
                else None
            )
            data_collator = mlm_collator(
                tokenizer_mask_id=tokenizer.mask_token_id,
                pad_id=tokenizer.pad_token_id,
                vocab_size=vocab_size,
                mlm_probability=args.mlm_probability,
                special_token_ids=[
                    tokenizer.bos_token_id,
                    tokenizer.eos_token_id,
                    tokenizer.cls_token_id,
                    tokenizer.sep_token_id,
                ],
            )
        elif args.objective == "contrastive":
            train_dataset = build_contrastive_dataset(
                args.train_path, tokenizer, args.max_seq_length, config=data_config
            )
            eval_dataset = (
                build_contrastive_dataset(
                    args.validation_path,
                    tokenizer,
                    args.max_seq_length,
                    config=data_config,
                )
                if args.validation_path
                else None
            )
            data_collator = contrastive_collator(pad_id=tokenizer.pad_token_id)
        elif args.objective == "classification":
            train_dataset = build_pair_dataset(
                args.train_path, tokenizer, args.max_seq_length, include_labels=True, config=data_config
            )
            eval_dataset = (
                build_pair_dataset(
                    args.validation_path,
                    tokenizer,
                    args.max_seq_length,
                    include_labels=True,
                    config=data_config,
                )
                if args.validation_path
                else None
            )
            data_collator = classification_collator(pad_id=tokenizer.pad_token_id)
        else:
            print(f"Error: unsupported objective {args.objective}", file=sys.stderr)
            return 2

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
