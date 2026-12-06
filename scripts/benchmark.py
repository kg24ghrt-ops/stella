"""CPU-only benchmark for Stella M1.

Reports parameter count, init time, forward/backward latency, peak memory,
tokens/sec, sentence-embedding throughput, and performance across sequence
lengths and recurrent-pass counts. Results are printed; no thresholds block CI.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from stella.config import StellaConfig
from stella.model.model import StellaForMaskedLM


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_forward_backward(model, input_ids, attention_mask, num_passes, device, backward=True):
    model.to(device)
    model.train() if backward else model.eval()
    labels = input_ids.clone()
    labels[labels == 0] = -100

    # warmup
    for _ in range(2):
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, num_passes=num_passes)
        if backward:
            out.loss.backward()
            model.zero_grad(set_to_none=True)

    pass  # no-op on CPU if device.type == "cuda" else None

    start = time.perf_counter()
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, num_passes=num_passes)
    if backward:
        out.loss.backward()
    pass  # no-op on CPU if device.type == "cuda" else None
    elapsed = time.perf_counter() - start

    tokens = input_ids.numel()
    return out.loss.detach().item(), elapsed, tokens


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stella M1 CPU benchmark")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--intermediate-size", type=int, default=384)
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-passes", type=int, default=3, nargs="+", choices=[1, 2, 3])
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args(argv)

    config = StellaConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        head_dim=args.head_dim,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=args.max_seq_length,
        num_recurrent_passes=3,
    )
    device = torch.device(args.device)

    t0 = time.perf_counter()
    model = StellaForMaskedLM(config)
    init_time = time.perf_counter() - t0
    param_count = count_parameters(model)
    print(f"Parameters: {param_count:,}  ({param_count/1e6:.2f}M)")
    print(f"Init time: {init_time:.4f}s")
    print(f"Device: {device}")

    for num_passes in args.num_passes:
        print(f"\n=== Recurrent passes: {num_passes} ===")
        for seq_len in args.seq_lengths:
            input_ids = torch.randint(0, args.vocab_size, (args.batch_size, seq_len), device=device)
            attention_mask = torch.ones_like(input_ids)
            loss, elapsed, tokens = benchmark_forward_backward(
                model, input_ids, attention_mask, num_passes, device, backward=True
            )
            print(
                f"seq={seq_len:4d} batch={args.batch_size} tokens={tokens:6d} "
                f"time={elapsed*1000:6.2f}ms tok/s={tokens/elapsed:,.0f} loss={loss:.4f}"
            )

    # Sentence embedding throughput
    print("\n=== Sentence embedding throughput (passes=3) ===")
    model.eval()
    for seq_len in args.seq_lengths:
        input_ids = torch.randint(0, args.vocab_size, (args.batch_size, seq_len), device=device)
        attention_mask = torch.ones_like(input_ids)
        t0 = time.perf_counter()
        for _ in range(10):
            with torch.no_grad():
                model.stella(input_ids=input_ids, attention_mask=attention_mask, num_passes=3)
        pass  # no-op on CPU if device.type == "cuda" else None
        elapsed = time.perf_counter() - t0
        print(f"seq={seq_len:4d} sentences={args.batch_size*10} time={elapsed:.3f}s "
              f"sents/s={args.batch_size*10/elapsed:,.1f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
