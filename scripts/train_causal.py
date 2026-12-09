"""Causal language-model training for StellaCausalLM.

Trains the Mobile English Assistant decoder on a local text corpus. No corpus
is selected or downloaded here; the caller supplies --train-path. Runs on CPU
by default and on CUDA with --device cuda (optionally --fp16).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from torch.utils.data import DataLoader, Dataset

from stella.config import StellaConfig  # noqa: F401  (kept for package parity)
from stella.model import StellaCausalLM, StellaCausalLMConfig
from stella.tokenizer import StellaTokenizer, StellaTokenizerConfig


class CausalTextDataset(Dataset):
    """Tokenizes a text file and chunks it into fixed-length blocks."""

    def __init__(self, path, tokenizer, block_size, bos_token_id, eos_token_id):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Training file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        ids = tokenizer.encode(text, add_special_tokens=False)
        # Prepend BOS / append EOS once at document level, then chunk.
        ids = [bos_token_id] + ids + [eos_token_id]
        # Drop incomplete trailing block.
        num_blocks = len(ids) // block_size
        self.blocks = ids[: num_blocks * block_size]
        self.blocks = [self.blocks[i * block_size : (i + 1) * block_size] for i in range(num_blocks)]

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        return {"input_ids": torch.tensor(self.blocks[idx], dtype=torch.long)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stella causal LM training")
    # Model config
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--num-query-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--ffn-intermediate", type=int, default=768)
    parser.add_argument("--max-position-embeddings", type=int, default=4096)
    parser.add_argument("--rope-base", type=float, default=10000.0)
    parser.add_argument("--partial-rotary-frac", type=float, default=0.25)
    parser.add_argument("--norm-eps", type=float, default=1e-6)
    parser.add_argument("--delta-layer-frac", type=float, default=0.8)
    parser.add_argument("--attn-type", type=str, choices=["mla", "gqa"], default="mla")
    parser.add_argument("--kv-lora-rank", type=int, default=64)
    parser.add_argument("--q-lora-rank", type=int, default=None)
    # Tokenizer
    parser.add_argument("--tokenizer-path", type=str, default=None, help="Saved tokenizer directory")
    parser.add_argument("--tokenizer-vocab-size", type=int, default=32000)
    # Data
    parser.add_argument("--train-path", type=str, required=True)
    parser.add_argument("--validation-path", type=str, default=None)
    parser.add_argument("--block-size", type=int, default=1024)
    # Optimization
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--lr-scheduler-type", type=str, choices=["linear", "cosine", "constant"], default="cosine")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    # Runtime
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 mixed precision (CUDA only).")
    parser.add_argument("--bf16", action="store_true", help="Use bf16 mixed precision (CUDA only).")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--config", type=str, default=None, help="YAML config file (overridden by CLI flags).")
    return parser


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5, last_epoch=-1):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


def evaluate(model, eval_loader, device, use_amp, amp_dtype):
    """Run evaluation on the validation set, returning average loss."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in eval_loader:
            input_ids = batch["input_ids"].to(device)
            labels = input_ids.clone()
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(input_ids=input_ids, labels=labels)
                    loss = out["loss"]
            else:
                out = model(input_ids=input_ids, labels=labels)
                loss = out["loss"]
            batch_size = input_ids.shape[0]
            seq_len = input_ids.shape[1]
            total_loss += loss.item() * batch_size * seq_len
            total_tokens += batch_size * seq_len
    model.train()
    return total_loss / max(1, total_tokens)


def main(argv=None) -> int:
    parser = build_parser()
    # Capture defaults so we can tell which CLI flags were explicitly set.
    defaults = {a.dest: a.default for a in parser._actions if a.dest != "help"}
    args = parser.parse_args(argv)

    # Load YAML config if provided; CLI flags override YAML values.
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f) or {}
        # Map YAML keys to argparse dest names for known mismatches.
        yaml_to_dest = {
            "num_hidden_layers": "num_layers",
        }
        for key, value in yaml_config.items():
            # Match against dest names (underscores) used by argparse.
            dest_key = yaml_to_dest.get(key, key)
            cli_key = key.replace("_", "-")
            target = dest_key if dest_key in defaults else cli_key
            if target in defaults and getattr(args, target) == defaults[target]:
                # Only override if the CLI flag is still at its default.
                setattr(args, target, value)

    # Resolve device.
    if args.device == "cuda":
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Tokenizer.
    if args.tokenizer_path:
        tokenizer = StellaTokenizer.load(args.tokenizer_path)
    else:
        tok_config = StellaTokenizerConfig(vocab_size=args.tokenizer_vocab_size)
        tokenizer = StellaTokenizer(tok_config)
        # Train a quick tokenizer on the training file if none supplied.
        with open(args.train_path, "r", encoding="utf-8") as f:
            lines = [line.rstrip("\n") for line in f if line.strip()]
        tokenizer.train_from_iterator(lines, vocab_size=args.tokenizer_vocab_size)
        print(f"Trained tokenizer vocab_size={tokenizer.vocab_size}", flush=True)

    config = StellaCausalLMConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_query_heads=args.num_query_heads,
        head_dim=args.head_dim,
        num_kv_heads=args.num_kv_heads,
        ffn_intermediate=args.ffn_intermediate,
        max_position_embeddings=args.max_position_embeddings,
        rope_base=args.rope_base,
        partial_rotary_frac=args.partial_rotary_frac,
        norm_eps=args.norm_eps,
        delta_layer_frac=args.delta_layer_frac,
        attn_type=args.attn_type,
        kv_lora_rank=args.kv_lora_rank,
        q_lora_rank=args.q_lora_rank,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    model = StellaCausalLM(config).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    train_dataset = CausalTextDataset(
        args.train_path, tokenizer, args.block_size, tokenizer.bos_token_id, tokenizer.eos_token_id
    )
    if len(train_dataset) == 0:
        raise ValueError(
            f"Training file {args.train_path} is shorter than block_size={args.block_size}; "
            "no complete blocks could be created."
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        num_workers=0,
    )

    eval_loader = None
    if args.validation_path:
        eval_dataset = CausalTextDataset(
            args.validation_path, tokenizer, args.block_size, tokenizer.bos_token_id, tokenizer.eos_token_id
        )
        if len(eval_dataset) > 0:
            eval_loader = DataLoader(
                eval_dataset,
                batch_size=args.per_device_eval_batch_size,
                shuffle=False,
                num_workers=0,
            )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    if args.lr_scheduler_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    elif args.lr_scheduler_type == "linear":

        def lr_lambda(current_step):
            if current_step < args.warmup_steps:
                return float(current_step) / float(max(1, args.warmup_steps))
            return max(0.0, (args.max_steps - current_step) / float(max(1, args.max_steps - args.warmup_steps)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None

    use_amp = (args.fp16 or args.bf16) and device.type == "cuda"
    amp_dtype = torch.float16 if args.fp16 else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda") if (args.fp16 and device.type == "cuda") else None
    # fp16 needs a GradScaler; bf16 is numerically stable without one.
    # Watch for NaNs during early training (first 200 optimizer steps).
    nan_watch_steps = 200
    nan_count = 0

    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    model.train()
    t0 = time.time()

    # Micro-steps accumulated since the last optimizer step.
    accum_steps = 0

    while global_step < args.max_steps:
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = input_ids.clone()

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(input_ids=input_ids, labels=labels)
                    loss = out["loss"] / args.gradient_accumulation_steps
                # Watch for NaN loss in early training.
                if global_step < nan_watch_steps and not torch.isfinite(loss).all():
                    nan_count += 1
                    if nan_count <= 5:
                        print(
                            f"WARNING: non-finite loss at step {global_step}; "
                            f"skipping backward (nan_count={nan_count})",
                            flush=True,
                        )
                    if nan_count > 10:
                        raise RuntimeError(
                            f"Too many non-finite losses ({nan_count}) in early training; stopping to avoid diverging."
                        )
                    optimizer.zero_grad()
                    accum_steps = 0
                    continue
                if args.fp16:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            else:
                out = model(input_ids=input_ids, labels=labels)
                loss = out["loss"] / args.gradient_accumulation_steps
                loss.backward()

            accum_steps += 1

            if accum_steps % args.gradient_accumulation_steps == 0:
                if args.fp16:
                    scaler.unscale_(optimizer)
                if args.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                if args.fp16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if scheduler:
                    scheduler.step()
                optimizer.zero_grad()
                accum_steps = 0
                global_step += 1

                if global_step % args.logging_steps == 0:
                    lr = scheduler.get_last_lr()[0] if scheduler else args.learning_rate
                    elapsed = time.time() - t0
                    print(
                        f"global_step={global_step} loss={loss.item() * args.gradient_accumulation_steps:.4f} "
                        f"lr={lr:.8f} elapsed={elapsed:.1f}s",
                        flush=True,
                    )

                if eval_loader is not None and global_step % args.save_steps == 0:
                    eval_loss = evaluate(model, eval_loader, device, use_amp, amp_dtype)
                    print(f"global_step={global_step} eval_loss={eval_loss:.4f}", flush=True)

                if global_step % args.save_steps == 0:
                    ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    model.save_pretrained(ckpt_dir)
                    tokenizer.save(ckpt_dir)
                    torch.save(
                        {
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict() if scheduler else None,
                            "global_step": global_step,
                        },
                        os.path.join(ckpt_dir, "training_state.pt"),
                    )
                    print(f"Saved checkpoint to {ckpt_dir}", flush=True)

                if global_step >= args.max_steps:
                    break

        if global_step >= args.max_steps:
            break

    # Final save.
    model.save_pretrained(args.output_dir)
    tokenizer.save(args.output_dir)
    if eval_loader is not None:
        eval_loss = evaluate(model, eval_loader, device, use_amp, amp_dtype)
        print(f"Final eval_loss={eval_loss:.4f}", flush=True)
    print(f"Training complete. Model saved to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
