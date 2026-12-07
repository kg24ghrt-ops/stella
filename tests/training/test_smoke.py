"""Training smoke tests (synthetic data only, CPU-friendly)."""

import torch

from stella.config import StellaConfig
from stella.model.model import StellaForMaskedLM
from stella.training import (
    StellaTrainingArguments,
    SyntheticTextDataset,
    Trainer,
    mlm_collator,
    set_seed,
)


def test_smoke_training_loss_and_backward():
    set_seed(42)
    config = StellaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=32,
        num_recurrent_passes=2,
        pad_token_id=0,
        mask_token_id=3,
        classifier_dropout=0.0,
    )
    model = StellaForMaskedLM(config)
    dataset = SyntheticTextDataset(num_examples=32, seq_length=16, vocab_size=256, seed=42)
    collator = mlm_collator(
        tokenizer_mask_id=3, pad_id=0, vocab_size=256, mlm_probability=0.15, special_token_ids=[1, 2, 4, 5]
    )

    args = StellaTrainingArguments(
        objective="mlm",
        max_steps=8,
        warmup_steps=2,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
        seed=42,
        output_dir="/tmp/stella-smoke-test",
        save_steps=50,
        logging_steps=1,
    )
    trainer = Trainer(args=args, model=model, train_dataset=dataset, data_collator=collator)

    # Capture params before.
    before = {n: p.clone() for n, p in model.named_parameters() if p.requires_grad}

    metrics = trainer.train()
    assert metrics["global_step"] == 8
    assert len(trainer.history) > 0
    assert all("loss" in h for h in trainer.history)

    # Verify optimizer updates changed parameters.
    changed = 0
    for n, p in model.named_parameters():
        if p.requires_grad and not torch.equal(before[n], p.detach()):
            changed += 1
    assert changed > 0, "No parameters were updated by the optimizer"


def test_device_resolution_cpu_only():
    """device="auto" and device="cpu" resolve to CPU on CPU-only environments."""
    import torch

    from stella.training import StellaTrainingArguments, Trainer

    # "cpu" always resolves to CPU.
    args_cpu = StellaTrainingArguments(
        objective="mlm",
        device="cpu",
        max_steps=1,
        per_device_train_batch_size=8,
        seed=42,
        output_dir="/tmp/stella-device-test-cpu",
    )
    trainer_cpu = Trainer(args=args_cpu)
    assert trainer_cpu.device.type == "cpu"

    # "auto" resolves to CPU when CUDA is unavailable.
    if not torch.cuda.is_available():
        args_auto = StellaTrainingArguments(
            objective="mlm",
            device="auto",
            max_steps=1,
            per_device_train_batch_size=8,
            seed=42,
            output_dir="/tmp/stella-device-test-auto",
        )
        trainer_auto = Trainer(args=args_auto)
        assert trainer_auto.device.type == "cpu"


def test_checkpoint_save_and_reload():
    set_seed(42)
    config = StellaConfig(
        vocab_size=256,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        head_dim=4,
        intermediate_size=32,
        max_position_embeddings=16,
        num_recurrent_passes=2,
        pad_token_id=0,
        mask_token_id=3,
        classifier_dropout=0.0,
    )
    model = StellaForMaskedLM(config)
    dataset = SyntheticTextDataset(num_examples=16, seq_length=8, vocab_size=256, seed=42)
    collator = mlm_collator(
        tokenizer_mask_id=3, pad_id=0, vocab_size=256, mlm_probability=0.15, special_token_ids=[1, 2, 4, 5]
    )

    args = StellaTrainingArguments(
        objective="mlm",
        max_steps=4,
        per_device_train_batch_size=8,
        seed=42,
        output_dir="/tmp/stella-ckpt-test",
        save_steps=2,
    )
    trainer = Trainer(args=args, model=model, train_dataset=dataset, data_collator=collator)
    trainer.train()
    ckpt_dir = trainer.save_checkpoint()
    assert ckpt_dir is not None

    # Reload into a fresh trainer and verify recovery.
    args2 = StellaTrainingArguments(
        objective="mlm",
        max_steps=4,
        per_device_train_batch_size=8,
        seed=42,
        output_dir="/tmp/stella-ckpt-test2",
        resume_from_checkpoint=ckpt_dir,
    )
    trainer2 = Trainer(args=args2, train_dataset=dataset, data_collator=collator)
    assert trainer2.global_step == trainer.global_step
    # Continue training should not crash.
    trainer2.train()
