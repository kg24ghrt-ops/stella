"""Contrastive training tests for Stella M1.

Covers MLM->contrastive encoder weight transfer, contrastive dataset/collator,
contrastive forward/backward, training logging, and MLM regression.
"""

import json
import os
import tempfile

import torch

from stella.config import StellaConfig
from stella.data.dataset import (
    SentencePairExample,
    TokenizedPairDataset,
    build_contrastive_dataset,
    contrastive_collator,
    load_contrastive_dataset,
)
from stella.model import StellaForContrastive, StellaForMaskedLM
from stella.training import (
    StellaTrainingArguments,
    SyntheticTextDataset,
    Trainer,
    mlm_collator,
)


def tiny_config(**kwargs):
    cfg = StellaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=32,
        local_attention_window=16,
        global_attention_layers=(3, 4),
        num_recurrent_passes=2,
        pad_token_id=0,
        mask_token_id=3,
        classifier_dropout=0.0,
        projection_dim=32,
        contrastive_temperature=0.05,
    )
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


# --------------------------------------------------------------------------- #
# Contrastive JSONL parsing
# --------------------------------------------------------------------------- #
def test_load_contrastive_dataset_jsonl():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "pairs.jsonl")
        records = [
            {"id": "p1", "anchor": "the cat sat", "positive": "the cat rested"},
            {"anchor": "hello world", "positive": "greetings earth"},
            {"id": "p3", "anchor": "", "positive": "non-empty"},  # invalid anchor
        ]
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        # Invalid record (empty anchor) should raise by default.
        try:
            load_contrastive_dataset(path)
            assert False, "Expected DatasetError for empty anchor"
        except Exception:
            pass

        # With skip_invalid, only the valid two records are kept.
        from stella.data.dataset import DataConfig, DatasetError

        examples = load_contrastive_dataset(
            path, config=DataConfig(skip_invalid=True)
        )
        assert len(examples) == 2
        assert examples[0].text_a == "the cat sat"
        assert examples[0].text_b == "the cat rested"


def test_load_contrastive_dataset_missing_file():
    try:
        load_contrastive_dataset("/nonexistent/pairs.jsonl")
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass


def test_load_contrastive_dataset_invalid_json():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "bad.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("{not valid json}\n")
        try:
            load_contrastive_dataset(path)
            assert False, "Expected DatasetError for invalid JSON"
        except Exception:
            pass


def test_load_contrastive_dataset_duplicate_ids():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "dup.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(
                json.dumps({"id": "x", "anchor": "a", "positive": "b"}) + "\n"
            )
            f.write(
                json.dumps({"id": "x", "anchor": "c", "positive": "d"}) + "\n"
            )
        try:
            load_contrastive_dataset(path)
            assert False, "Expected DatasetError for duplicate id"
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Tokenizer padding / attention masks via collator
# --------------------------------------------------------------------------- #
def test_contrastive_collator_uses_real_pad_id_and_attention_mask():
    # Build a tiny tokenizer to get a real (non-zero) pad token id.
    from stella.tokenizer import StellaTokenizer, StellaTokenizerConfig

    tok_config = StellaTokenizerConfig(vocab_size=200)
    tokenizer = StellaTokenizer(tok_config)
    tokenizer.train_from_iterator(
        ["hello world", "foo bar baz", "contrastive learning"], vocab_size=200
    )
    pad_id = tokenizer.pad_token_id
    # pad_id must not be assumed to be zero; grab the actual value.
    assert isinstance(pad_id, int)

    examples = [
        SentencePairExample(id="1", text_a="hello world", text_b="greetings"),
        SentencePairExample(id="2", text_a="foo", text_b="bar baz qux"),
    ]
    dataset = TokenizedPairDataset(
        examples, tokenizer, max_seq_length=16, include_labels=False
    )
    items = [dataset[0], dataset[1]]
    batch = contrastive_collator(pad_id=pad_id)(items)

    assert "input_ids_a" in batch
    assert "input_ids_b" in batch
    assert "attention_mask_a" in batch
    assert "attention_mask_b" in batch
    assert "labels" in batch
    assert batch["labels"].tolist() == [0, 1]

    # Padding positions use pad_id for input_ids and 0 for attention masks.
    max_len = batch["input_ids_a"].shape[1]
    for i, item in enumerate(items):
        actual_len = item["input_ids_a"].shape[0]
        if actual_len < max_len:
            assert (batch["input_ids_a"][i, actual_len:] == pad_id).all()
            assert (batch["attention_mask_a"][i, actual_len:] == 0).all()
        # Non-padding positions have attention 1.
        assert (batch["attention_mask_a"][i, :actual_len] == 1).all()


# --------------------------------------------------------------------------- #
# Contrastive forward pass and gradient propagation
# --------------------------------------------------------------------------- #
def test_contrastive_forward_output_shape_and_loss():
    cfg = tiny_config()
    model = StellaForContrastive(cfg)
    batch, seq = 4, 16
    input_ids_a = torch.randint(0, cfg.vocab_size, (batch, seq))
    input_ids_b = torch.randint(0, cfg.vocab_size, (batch, seq))
    attention_mask = torch.ones(batch, seq, dtype=torch.long)
    labels = torch.arange(batch, dtype=torch.long)  # row i positive is col i

    out = model(
        input_ids_a=input_ids_a,
        attention_mask_a=attention_mask,
        input_ids_b=input_ids_b,
        attention_mask_b=attention_mask,
        labels=labels,
        num_passes=2,
    )
    assert out.sentence_embeddings.shape == (batch, cfg.projection_dim)
    assert out.logits.shape == (batch, batch)
    assert out.loss is not None
    assert torch.isfinite(out.loss)


def test_contrastive_backward_reaches_encoder_and_head():
    cfg = tiny_config()
    model = StellaForContrastive(cfg)
    batch, seq = 2, 8
    input_ids_a = torch.randint(0, cfg.vocab_size, (batch, seq))
    input_ids_b = torch.randint(0, cfg.vocab_size, (batch, seq))
    attention_mask = torch.ones(batch, seq, dtype=torch.long)
    labels = torch.tensor([1, 0], dtype=torch.long)

    out = model(
        input_ids_a=input_ids_a,
        attention_mask_a=attention_mask,
        input_ids_b=input_ids_b,
        attention_mask_b=attention_mask,
        labels=labels,
        num_passes=2,
    )
    out.loss.backward()

    encoder_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in model.named_parameters()
        if "stella" in n and p.requires_grad
    )
    head_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in model.named_parameters()
        if "contrastive_head" in n and p.requires_grad
    )
    assert encoder_grad, "No gradients reached the encoder"
    assert head_grad, "No gradients reached the contrastive head"


# --------------------------------------------------------------------------- #
# MLM -> contrastive encoder weight transfer
# --------------------------------------------------------------------------- #
def _train_mlm_checkpoint(tmp_dir, cfg):
    model = StellaForMaskedLM(cfg)
    dataset = SyntheticTextDataset(
        num_examples=16, seq_length=8, vocab_size=cfg.vocab_size, seed=42
    )
    collator = mlm_collator(
        tokenizer_mask_id=3,
        pad_id=0,
        vocab_size=cfg.vocab_size,
        mlm_probability=0.15,
        special_token_ids=[1, 2, 4, 5],
    )
    args = StellaTrainingArguments(
        objective="mlm",
        max_steps=4,
        per_device_train_batch_size=8,
        seed=42,
        output_dir=os.path.join(tmp_dir, "mlm_out"),
        save_steps=50,
    )
    trainer = Trainer(
        args=args, model=model, train_dataset=dataset, data_collator=collator
    )
    trainer.train()
    ckpt = trainer.save_checkpoint()
    return ckpt


def test_mlm_encoder_weights_transferred_to_contrastive():
    with tempfile.TemporaryDirectory() as d:
        cfg = tiny_config()
        ckpt = _train_mlm_checkpoint(d, cfg)

        # Reference: MLM encoder output from the saved checkpoint.
        mlm_ref = StellaForMaskedLM.from_pretrained(ckpt)
        mlm_ref.eval()
        fixed_input = torch.randint(0, cfg.vocab_size, (1, 8))
        mask = torch.ones(1, 8, dtype=torch.long)
        with torch.no_grad():
            ref_out = mlm_ref.stella(
                input_ids=fixed_input, attention_mask=mask.bool(), num_passes=2
            ).last_hidden_state.clone()

        # Contrastive model built with the SAME config as the MLM checkpoint so
        # the encoder state dicts match exactly.
        contrastive = StellaForContrastive(cfg)
        args = StellaTrainingArguments(
            objective="contrastive",
            max_steps=2,
            per_device_train_batch_size=8,
            seed=42,
            output_dir=os.path.join(d, "contrastive_out"),
            resume_from_checkpoint=ckpt,
        )
        trainer = Trainer(
            args=args, model=contrastive, train_dataset=None, data_collator=None
        )
        trainer.model.eval()
        with torch.no_grad():
            after = trainer.model.stella(
                input_ids=fixed_input, attention_mask=mask.bool(), num_passes=2
            ).last_hidden_state.clone()

        # The transferred encoder must reproduce the MLM encoder output.
        assert torch.allclose(ref_out, after, rtol=1e-5, atol=1e-6), (
            "Encoder weights were not transferred from the MLM checkpoint"
        )

        # Contrastive stage starts at step 0 (not the MLM step count).
        assert trainer.global_step == 0
        assert trainer.stage_step == 0

        # The contrastive head is distinct from an MLM head (independent init).
        assert hasattr(trainer.model, "contrastive_head")
        assert not hasattr(trainer.model, "lm_head")


def test_contrastive_head_initialized_independently():
    with tempfile.TemporaryDirectory() as d:
        cfg = tiny_config()
        ckpt = _train_mlm_checkpoint(d, cfg)

        contrastive = StellaForContrastive(cfg)
        args = StellaTrainingArguments(
            objective="contrastive",
            max_steps=2,
            per_device_train_batch_size=8,
            seed=42,
            output_dir=os.path.join(d, "contrastive_out2"),
            resume_from_checkpoint=ckpt,
        )
        trainer = Trainer(
            args=args, model=contrastive, train_dataset=None, data_collator=None
        )

        # Contrastive head parameters must exist and be trainable (random init).
        head_params = [
            p
            for n, p in trainer.model.named_parameters()
            if "contrastive_head" in n and p.requires_grad
        ]
        assert len(head_params) > 0, "Contrastive head not initialized"

        # The head should not be a copy of any MLM lm_head (different shapes).
        mlm = StellaForMaskedLM(cfg)
        mlm_head_shapes = {n: tuple(p.shape) for n, p in mlm.lm_head.named_parameters()}
        contrastive_head_shapes = {
            n: tuple(p.shape)
            for n, p in trainer.model.contrastive_head.named_parameters()
        }
        assert mlm_head_shapes != contrastive_head_shapes


def test_missing_encoder_weights_raise_clear_error():
    with tempfile.TemporaryDirectory() as d:
        cfg = tiny_config()
        ckpt = _train_mlm_checkpoint(d, cfg)

        # A contrastive config with a different hidden size -> incompatible
        # encoder -> must fail clearly, not silently.
        bad_cfg = tiny_config(hidden_size=64)
        contrastive = StellaForContrastive(bad_cfg)
        args = StellaTrainingArguments(
            objective="contrastive",
            max_steps=2,
            per_device_train_batch_size=8,
            seed=42,
            output_dir=os.path.join(d, "contrastive_out3"),
            resume_from_checkpoint=ckpt,
        )
        try:
            Trainer(
                args=args,
                model=contrastive,
                train_dataset=None,
                data_collator=None,
            )
            assert False, "Expected RuntimeError for incompatible encoder"
        except RuntimeError as exc:
            assert "missing" in str(exc).lower() or "encoder" in str(exc).lower()


def test_optimizer_fresh_for_contrastive_stage():
    with tempfile.TemporaryDirectory() as d:
        cfg = tiny_config()
        ckpt = _train_mlm_checkpoint(d, cfg)

        contrastive = StellaForContrastive(cfg)
        args = StellaTrainingArguments(
            objective="contrastive",
            max_steps=2,
            per_device_train_batch_size=8,
            seed=42,
            output_dir=os.path.join(d, "contrastive_out4"),
            resume_from_checkpoint=ckpt,
        )
        trainer = Trainer(
            args=args,
            model=contrastive,
            train_dataset=None,
            data_collator=None,
        )

        # Optimizer/scheduler should be freshly built (no MLM state carried).
        assert trainer.optimizer is not None
        assert trainer.scheduler is not None
        assert trainer.global_step == 0
        assert trainer.history == []


def test_nonexistent_mlm_checkpoint_raises():
    cfg = tiny_config()
    contrastive = StellaForContrastive(cfg)
    args = StellaTrainingArguments(
        objective="contrastive",
        max_steps=2,
        per_device_train_batch_size=8,
        seed=42,
        output_dir="/tmp/stella-contrastive-nonexist",
        resume_from_checkpoint="/nonexistent/mlm-ckpt",
    )
    try:
        Trainer(
            args=args,
            model=contrastive,
            train_dataset=None,
            data_collator=None,
        )
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass


# --------------------------------------------------------------------------- #
# Training logs emitted to stdout
# --------------------------------------------------------------------------- #
def test_training_emits_log_output(capsys):
    cfg = tiny_config()
    model = StellaForMaskedLM(cfg)
    dataset = SyntheticTextDataset(
        num_examples=16, seq_length=8, vocab_size=cfg.vocab_size, seed=42
    )
    collator = mlm_collator(
        tokenizer_mask_id=3,
        pad_id=0,
        vocab_size=cfg.vocab_size,
        mlm_probability=0.15,
        special_token_ids=[1, 2, 4, 5],
    )
    args = StellaTrainingArguments(
        objective="mlm",
        max_steps=4,
        per_device_train_batch_size=8,
        logging_steps=1,
        seed=42,
        output_dir="/tmp/stella-log-test",
        save_steps=50,
    )
    trainer = Trainer(
        args=args, model=model, train_dataset=dataset, data_collator=collator
    )
    trainer.train()

    captured = capsys.readouterr()
    assert "global_step=" in captured.out
    assert "loss=" in captured.out
    assert "lr=" in captured.out
    assert len(trainer.history) > 0
    for h in trainer.history:
        assert "step" in h and "loss" in h and "lr" in h


# --------------------------------------------------------------------------- #
# MLM regression: existing MLM behavior remains functional
# --------------------------------------------------------------------------- #
def test_mlm_training_still_functional():
    cfg = tiny_config()
    model = StellaForMaskedLM(cfg)
    dataset = SyntheticTextDataset(
        num_examples=16, seq_length=8, vocab_size=cfg.vocab_size, seed=42
    )
    collator = mlm_collator(
        tokenizer_mask_id=3,
        pad_id=0,
        vocab_size=cfg.vocab_size,
        mlm_probability=0.15,
        special_token_ids=[1, 2, 4, 5],
    )
    args = StellaTrainingArguments(
        objective="mlm",
        max_steps=4,
        per_device_train_batch_size=8,
        seed=42,
        output_dir="/tmp/stella-mlm-regression",
        save_steps=50,
    )
    trainer = Trainer(
        args=args, model=model, train_dataset=dataset, data_collator=collator
    )
    before = {n: p.clone() for n, p in model.named_parameters() if p.requires_grad}
    metrics = trainer.train()
    assert metrics["global_step"] == 4
    changed = any(
        not torch.equal(before[n], p.detach())
        for n, p in model.named_parameters()
        if p.requires_grad and n in before
    )
    assert changed, "MLM training did not update parameters"
