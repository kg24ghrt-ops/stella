"""Stella M1 training loop.

CPU and CUDA-compatible training loop with interrupt-safe checkpoints,
reproducible seeds, gradient accumulation and clipping, AdamW + warmup
scheduler, and optional mixed precision (fp16) on CUDA. Synthetic-data smoke
mode is provided for CI; real training is launched manually with local datasets.
"""

from __future__ import annotations

import os
import random
import shutil
import tempfile
from dataclasses import asdict
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..config import StellaConfig
from ..model.model import (
    StellaForContrastive,
    StellaForMaskedLM,
    StellaForSentencePairClassification,
)
from .arguments import StellaTrainingArguments


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SyntheticTextDataset(Dataset):
    """Deterministic synthetic text dataset for CI smoke tests."""

    def __init__(self, num_examples: int = 256, seq_length: int = 32, vocab_size: int = 8192, seed: int = 42):
        rng = random.Random(seed)
        self.examples = [[rng.randrange(vocab_size) for _ in range(seq_length)] for _ in range(num_examples)]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return {"input_ids": torch.tensor(self.examples[idx], dtype=torch.long)}


def mlm_collator(
    tokenizer_mask_id: int,
    pad_id: int,
    vocab_size: int,
    mlm_probability: float = 0.15,
    special_token_ids: Optional[List[int]] = None,
):
    """Dynamic masking collator: masks a configurable fraction of tokens.

    Protects padding, the mask token, and all other special tokens (CLS, BOS,
    EOS, SEP) from being masked so their identities are preserved.
    """

    def collate(features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_ids_list = [f["input_ids"] for f in features]
        batch = len(input_ids_list)
        seq_len = max(s.shape[0] for s in input_ids_list)

        # Pad input_ids to max length in batch.
        input_ids = torch.full((batch, seq_len), pad_id, dtype=input_ids_list[0].dtype)
        attention_mask = torch.zeros((batch, seq_len), dtype=torch.long)
        for i, s in enumerate(input_ids_list):
            input_ids[i, : s.shape[0]] = s
            attention_mask[i, : s.shape[0]] = 1

        labels = input_ids.clone()

        # Probability matrix; exclude padding, the mask token, and all other
        # special tokens from masking.
        probability_matrix = torch.full((batch, seq_len), mlm_probability)
        special_mask = (input_ids == pad_id) | (input_ids == tokenizer_mask_id)
        if special_token_ids:
            for tid in special_token_ids:
                special_mask = special_mask | (input_ids == tid)
        probability_matrix.masked_fill_(special_mask, 0.0)

        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # ignore unmasked positions in CE loss

        # 80% mask, 10% random, 10% keep (standard MLM corruption).
        input_ids = input_ids.clone()
        indices_replaced = torch.bernoulli(torch.full((batch, seq_len), 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = tokenizer_mask_id

        indices_random = torch.bernoulli(torch.full((batch, seq_len), 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(vocab_size, (batch, seq_len), dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, last_epoch=-1):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return max(1e-7, float(current_step) / float(max(1, num_warmup_steps)))
        return max(
            0.0,
            float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


class Trainer:
    def __init__(
        self,
        args: StellaTrainingArguments,
        model=None,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        data_collator: Optional[Callable] = None,
    ):
        self.args = args
        set_seed(args.seed)
        # Resolve device: "auto" prefers CUDA when available, otherwise CPU.
        if args.device == "cuda":
            self.device = torch.device("cuda")
        elif args.device == "cpu":
            self.device = torch.device("cpu")
        else:  # "auto"
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if model is None:
            model = self._build_model()
        self.model = model.to(self.device)

        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.data_collator = data_collator

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.global_step = 0
        self.epoch = 0
        self.history: List[Dict] = []
        self.stage_step = 0

        if args.resume_from_checkpoint:
            if args.objective == "contrastive":
                # Contrastive stage starts from an MLM checkpoint: restore only
                # the compatible encoder weights, then initialize a fresh
                # optimizer/scheduler. Do not restore MLM optimizer state or
                # treat the MLM step count as contrastive progress.
                self._load_mlm_encoder_weights(args.resume_from_checkpoint)
            else:
                self.load_checkpoint(args.resume_from_checkpoint)

    def _build_model(self):
        config = StellaConfig(
            vocab_size=self.args.vocab_size,
            hidden_size=self.args.hidden_size,
            num_hidden_layers=self.args.num_hidden_layers,
            num_attention_heads=self.args.num_attention_heads,
            head_dim=self.args.head_dim,
            intermediate_size=self.args.intermediate_size,
            max_position_embeddings=self.args.max_position_embeddings,
            local_attention_window=self.args.local_attention_window,
            global_attention_layers=self.args.global_attention_layers,
            num_recurrent_passes=self.args.num_recurrent_passes,
            pad_token_id=0,
            mask_token_id=3,
            classifier_dropout=0.1,
        )
        if self.args.objective == "mlm":
            return StellaForMaskedLM(config)
        if self.args.objective == "contrastive":
            return StellaForContrastive(config)
        if self.args.objective == "classification":
            return StellaForSentencePairClassification(config, num_labels=self.args.num_labels)
        raise ValueError(f"Unsupported objective: {self.args.objective}")

    def _build_optimizer(self):
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.args.learning_rate,
            betas=(self.args.beta1, self.args.beta2),
            eps=self.args.epsilon,
            weight_decay=self.args.weight_decay,
        )

    def _build_scheduler(self):
        num_training_steps = self.args.max_steps
        if self.args.lr_scheduler_type == "linear":
            return get_linear_schedule_with_warmup(self.optimizer, self.args.warmup_steps, num_training_steps)
        return None

    # ------------------------------------------------------------------ checkpoint (interrupt-safe)
    def _checkpoint_dir(self, step: int) -> str:
        return os.path.join(self.args.output_dir, f"checkpoint-{step}")

    def save_checkpoint(self, step: Optional[int] = None) -> str:
        step = self.global_step if step is None else step
        target_dir = self._checkpoint_dir(step)
        tmp_dir = tempfile.mkdtemp(prefix="stella-ckpt-tmp-", dir=self.args.output_dir)
        try:
            self.model.save_pretrained(tmp_dir)
            self.args.output_dir and self._save_json(os.path.join(tmp_dir, "training_args.json"), asdict(self.args))
            state = {
                "global_step": self.global_step,
                "epoch": self.epoch,
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                "history": self.history,
            }
            torch.save(state, os.path.join(tmp_dir, "trainer_state.pt"))
            # Atomic rename: only visible once fully written.
            if os.path.exists(target_dir):
                shutil.rmtree(target_dir)
            os.rename(tmp_dir, target_dir)
        finally:
            if os.path.exists(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)
        self._rotate_checkpoints()
        return target_dir

    def _save_json(self, path, obj):
        import json

        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)

    def load_checkpoint(self, path: str) -> None:
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        self.model = self.model.__class__.from_pretrained(path)
        self.model.to(self.device)
        # Rebuild optimizer/scheduler so they reference the loaded model's params.
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        trainer_state = torch.load(os.path.join(path, "trainer_state.pt"), map_location=self.device)
        self.global_step = trainer_state.get("global_step", 0)
        self.epoch = trainer_state.get("epoch", 0)
        self.history = trainer_state.get("history", [])
        self.optimizer.load_state_dict(trainer_state["optimizer"])
        if self.scheduler and trainer_state.get("scheduler"):
            self.scheduler.load_state_dict(trainer_state["scheduler"])

    def _load_mlm_encoder_weights(self, mlm_checkpoint_path: str) -> None:
        """Restore compatible encoder weights from an MLM checkpoint.

        The MLM and contrastive models share the ``stella`` encoder submodule
        but have different task heads (``lm_head`` vs ``contrastive_head``).
        Only the encoder weights are transferred; the contrastive projection
        head keeps its random initialization. The source MLM checkpoint is
        only read, never modified.

        Raises:
            FileNotFoundError: if the checkpoint directory does not exist.
            RuntimeError: if essential encoder parameters are missing from the
                checkpoint or the encoder state dicts are incompatible.
        """
        if not os.path.isdir(mlm_checkpoint_path):
            raise FileNotFoundError(f"MLM checkpoint not found: {mlm_checkpoint_path}")

        mlm_model = StellaForMaskedLM.from_pretrained(mlm_checkpoint_path)
        mlm_stella_sd = mlm_model.stella.state_dict()
        contrastive_stella_sd = self.model.stella.state_dict()

        missing = [k for k in contrastive_stella_sd if k not in mlm_stella_sd]
        unexpected = [k for k in mlm_stella_sd if k not in contrastive_stella_sd]

        if missing:
            raise RuntimeError(
                "Essential encoder weights missing from MLM checkpoint; "
                f"cannot safely initialize contrastive encoder. Missing keys: {missing}"
            )

        if unexpected:
            # Non-fatal: the MLM checkpoint may carry extra buffers/keys not
            # present in the contrastive encoder (e.g. head-related buffers).
            print(
                f"Warning: MLM checkpoint contains keys not in contrastive encoder (ignored): {unexpected}",
                flush=True,
            )

        self.model.stella.load_state_dict(mlm_stella_sd, strict=True)
        self.model.to(self.device)

        # Rebuild a fresh optimizer and scheduler for the new stage so the MLM
        # optimizer state is not carried over across objectives.
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.global_step = 0
        self.epoch = 0
        self.stage_step = 0
        self.history = []

    def _rotate_checkpoints(self):
        limit = self.args.save_total_limit
        if limit is None or limit <= 0:
            return
        checkpoints = []
        for name in os.listdir(self.args.output_dir):
            full = os.path.join(self.args.output_dir, name)
            if name.startswith("checkpoint-") and os.path.isdir(full):
                try:
                    step = int(name.split("-")[1])
                except ValueError:
                    continue
                checkpoints.append((step, full))
        checkpoints.sort()
        while len(checkpoints) > limit:
            _, old_dir = checkpoints.pop(0)
            shutil.rmtree(old_dir, ignore_errors=True)

    # ------------------------------------------------------------------ train / eval
    def train(self) -> Dict:
        train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
        )

        self.model.train()
        total_loss = 0.0
        steps_in_epoch = 0

        # Optional mixed precision on CUDA. bf16 is numerically stable without
        # a loss scaler (unlike fp16), so no GradScaler is needed for bf16.
        use_amp = (self.args.fp16 or self.args.bf16) and self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if self.args.bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda") if (use_amp and self.args.fp16) else None

        while self.global_step < self.args.max_steps:
            for step, batch in enumerate(train_dataloader):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        outputs = self.model(**batch, num_passes=self.args.num_recurrent_passes)
                        loss = outputs.loss
                else:
                    outputs = self.model(**batch, num_passes=self.args.num_recurrent_passes)
                    loss = outputs.loss
                if loss is None:
                    raise ValueError("Model did not return a loss; labels may be missing.")
                # Track the true (un-divided) loss for logging; divide only for
                # gradient accumulation so the reported average is not
                # under-reported by the accumulation factor.
                true_loss = loss.detach().item()
                loss = loss / self.args.gradient_accumulation_steps
                if use_amp and self.args.fp16:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                total_loss += true_loss
                steps_in_epoch += 1
                self.stage_step += 1

                if (step + 1) % self.args.gradient_accumulation_steps == 0:
                    if use_amp and self.args.fp16:
                        scaler.unscale_(self.optimizer)
                        if self.args.max_grad_norm is not None:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                        scaler.step(self.optimizer)
                        scaler.update()
                    else:
                        if self.args.max_grad_norm is not None:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                        self.optimizer.step()
                    if self.scheduler:
                        self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                    if self.global_step % self.args.logging_steps == 0:
                        avg_loss = total_loss / max(1, steps_in_epoch)
                        lr = self._current_lr()
                        print(
                            f"global_step={self.global_step} loss={avg_loss:.6f} lr={lr:.8f}",
                            flush=True,
                        )
                        self.history.append({"step": self.global_step, "loss": avg_loss, "lr": lr})
                        total_loss = 0.0
                        steps_in_epoch = 0

                    if self.global_step % self.args.save_steps == 0:
                        self.save_checkpoint()

                    if self.global_step >= self.args.max_steps:
                        break
            self.epoch += 1

        return {"global_step": self.global_step, "epoch": self.epoch, "history": self.history}

    def _current_lr(self):
        if self.scheduler:
            return self.scheduler.get_last_lr()[0]
        return self.args.learning_rate

    def evaluate(self) -> Dict:
        if self.eval_dataset is None:
            return {}
        eval_dataloader = DataLoader(
            self.eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=self.data_collator,
        )
        self.model.eval()
        total_loss = 0.0
        count = 0
        with torch.no_grad():
            for batch in eval_dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch, num_passes=self.args.num_recurrent_passes)
                if outputs.loss is not None:
                    total_loss += outputs.loss.detach().item()
                    count += 1
        return {"eval_loss": total_loss / max(1, count)}
