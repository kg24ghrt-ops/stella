# Stella M1 CPU Optimization

## Guideline

CPU efficiency is a major requirement, but **no optimization is introduced
without measurable benefit**. All measurements are CPU-only; do not fabricate
results and do not assume GPU acceleration.

## Areas to investigate / benchmark

- PyTorch CPU execution (threading, `torch.set_num_threads`).
- Native scaled dot-product attention (`F.scaled_dot_product_attention`).
- Efficient matrix multiplication (MKL/OpenBLAS backend).
- Dynamic padding (avoid computing on pad tokens).
- Sequence-length bucketing (group similar lengths per batch).
- Efficient batching (smaller batches on 2 vCPUs).
- Tokenization throughput.
- Memory consumption.
- Inference latency.
- Recurrent-pass overhead (each extra pass roughly scales the encoder cost).

## Benchmark script

`scripts/benchmark.py` reports, CPU-only:

- Parameter count.
- Model initialization time.
- Forward-pass latency.
- Backward-pass latency.
- Tokens processed per second.
- Sentence-embedding throughput.
- Performance at different sequence lengths.
- Performance with 1, 2, and 3 recurrent passes.

Run:

```bash
python scripts/benchmark.py --seq-lengths 32 64 128 --num-passes 1 2 3
```

## Benchmark workflow

`.github/workflows/benchmark.yml` is an optional lightweight CPU performance
regression job. Timing thresholds do **not** block commits; results are tracked
for comparison.

## Memory

Target model is small (~4.3M params default) and fits comfortably in
16–18 GB RAM on CPU. Monitor peak memory during smoke tests; report regressions
in the benchmark workflow.
