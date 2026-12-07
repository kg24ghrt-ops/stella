"""Stella M1 training arguments and infrastructure.

Configuration is independent of dataset selection. A synthetic-data smoke-training
mode is provided for automated CI tests; real training is launched manually.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class StellaTrainingArguments:
    """Hyperparameters and runtime settings for training.

    All fields have defaults suitable for a small CPU smoke test. Real training
    requires manually supplying dataset paths and adjusting batch/epoch settings.
    """

    # Model / recurrent
    num_recurrent_passes: int = 3
    vocab_size: int = 8192
    hidden_size: int = 192
    num_hidden_layers: int = 6
    num_attention_heads: int = 6
    head_dim: int = 32
    intermediate_size: int = 384
    max_position_embeddings: int = 1024
    local_attention_window: int = 128
    global_attention_layers: tuple = (3, 6)

    # Objective
    objective: str = "mlm"  # mlm | contrastive | classification
    mlm_probability: float = 0.15
    contrastive_temperature: float = 0.05
    num_labels: int = 2

    # Optimization
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    warmup_steps: int = 100
    lr_scheduler_type: str = "linear"  # linear | constant
    max_steps: int = 500
    num_train_epochs: Optional[int] = None
    gradient_accumulation_steps: int = 1
    max_grad_norm: Optional[float] = 1.0

    # Data
    train_path: Optional[str] = None
    validation_path: Optional[str] = None
    test_path: Optional[str] = None
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    max_seq_length: int = 128
    dataloader_num_workers: int = 0
    remove_unused_columns: bool = True

    # Runtime / reproducibility
    seed: int = 42
    device: str = "auto"  # auto | cpu | cuda
    output_dir: str = "./outputs"
    logging_steps: int = 10
    save_steps: int = 100
    save_total_limit: int = 3
    no_cuda: bool = True
    fp16: bool = False
    bf16: bool = False

    # Checkpoint recovery
    resume_from_checkpoint: Optional[str] = None

    def __post_init__(self):
        if self.objective not in ("mlm", "contrastive", "classification"):
            raise ValueError(f"Unsupported objective: {self.objective}")
        os.makedirs(self.output_dir, exist_ok=True)
