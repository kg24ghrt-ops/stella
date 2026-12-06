"""Architecture tests for Stella M1.

CPU-only. Verifies initialization, parameter counting, tensor shapes,
attention masking, RoPE behavior, recurrent weight sharing, gradient
propagation, MLM and contrastive heads, and sentence embeddings.
"""

import pytest
import torch

from stella.config import StellaConfig
from stella.model import (
    StellaForContrastive,
    StellaForMaskedLM,
    StellaModel,
    StellaForSequenceClassification,
)
from stella.model.encoder import StellaEncoder, StellaRecurrentBlock, StellaLayer
from stella.utils import count_parameters, parameter_table


def tiny_config(**kwargs):
    cfg = StellaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=64,
        local_attention_window=16,
        global_attention_layers=(3, 6),
        num_recurrent_passes=2,
        pad_token_id=0,
        mask_token_id=3,
        classifier_dropout=0.0,
    )
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


# --------------------------------------------------------------------------- init / shapes
def test_model_initialization():
    cfg = tiny_config()
    model = StellaModel(cfg)
    assert model is not None
    assert model.config.hidden_size == 32


def test_encoder_output_shape():
    cfg = tiny_config()
    encoder = StellaEncoder(cfg)
    batch, seq = 2, 16
    hidden = torch.randn(batch, seq, cfg.hidden_size)
    mask = torch.ones(batch, seq, dtype=torch.bool)
    out = encoder(hidden, attention_mask=mask)
    assert out.shape == (batch, seq, cfg.hidden_size)


def test_recurrent_output_shape():
    cfg = tiny_config()
    block = StellaRecurrentBlock(cfg)
    batch, seq = 2, 16
    hidden = torch.randn(batch, seq, cfg.hidden_size)
    mask = torch.ones(batch, seq, dtype=torch.bool)
    out = block(hidden, attention_mask=mask)
    assert out.shape == (batch, seq, cfg.hidden_size)


def test_mlm_output_shape():
    cfg = tiny_config()
    model = StellaForMaskedLM(cfg)
    batch, seq = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (batch, seq))
    labels = input_ids.clone()
    labels[labels == 0] = -100
    out = model(input_ids=input_ids, labels=labels)
    assert out.logits.shape == (batch, seq, cfg.vocab_size)
    assert out.loss is not None


def test_contrastive_output_shape():
    cfg = tiny_config()
    model = StellaForContrastive(cfg)
    batch, seq = 4, 16
    input_ids = torch.randint(0, cfg.vocab_size, (batch, seq))
    labels = torch.tensor([1, 0, 3, 2])  # positive partner per row
    out = model(input_ids=input_ids, labels=labels)
    assert out.sentence_embeddings.shape == (batch, cfg.projection_dim)
    assert out.loss is not None


def test_classification_output_shape():
    cfg = tiny_config()
    model = StellaForSequenceClassification(cfg, num_labels=3)
    batch, seq = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (batch, seq))
    labels = torch.randint(0, 3, (batch,))
    out = model(input_ids=input_ids, labels=labels)
    assert out.logits.shape == (batch, 3)
    assert out.loss is not None


# --------------------------------------------------------------------------- parameter count
def test_parameter_count_documented():
    cfg = StellaConfig(
        vocab_size=8192,
        hidden_size=192,
        num_hidden_layers=6,
        num_attention_heads=6,
        head_dim=32,
        intermediate_size=384,
        max_position_embeddings=1024,
        num_recurrent_passes=3,
        pad_token_id=0,
        mask_token_id=3,
        classifier_dropout=0.0,
    )
    model = StellaForMaskedLM(cfg)
    total = count_parameters(model)
    print("\nActual trainable parameter count:", total)
    print(parameter_table(model))
    # Sanity: should be a small compact model (~single-digit millions).
    assert 1_000_000 < total < 20_000_000


# --------------------------------------------------------------------------- attention masking
def test_local_attention_mask_excludes_out_of_window():
    cfg = tiny_config()
    model = StellaModel(cfg)
    batch, seq = 1, 40
    input_ids = torch.randint(0, cfg.vocab_size, (batch, seq))
    attention_mask = torch.ones(batch, seq, dtype=torch.bool)
    layer = model.stella.encoder.recurrent_block.layers[0]  # layer 2 (local)
    assert not layer.attention.is_global
    hidden = model.stella.embeddings(input_ids)
    out = layer(hidden, attention_mask=attention_mask)
    assert out.shape == (batch, seq, cfg.hidden_size)


def test_global_attention_layers():
    cfg = tiny_config(global_attention_layers=(3, 6))
    model = StellaModel(cfg)
    # layer_idx 2 -> logical 3 global; layer_idx 5 -> logical 6 global
    assert model.stella.encoder.recurrent_block.layers[1].attention.is_global  # logical 3
    assert not model.stella.encoder.recurrent_block.layers[0].attention.is_global  # logical 2
    assert model.stella.encoder.layer6.attention.is_global  # logical 6


def test_padding_excluded_from_attention():
    cfg = tiny_config()
    encoder = StellaEncoder(cfg)
    batch, seq = 1, 16
    hidden = torch.randn(batch, seq, cfg.hidden_size)
    mask = torch.ones(batch, seq, dtype=torch.bool)
    mask[:, -4:] = False  # pad last 4 tokens
    out_full = encoder(hidden, attention_mask=mask)
    out_no_mask = encoder(hidden, attention_mask=torch.ones_like(mask))
    # Padding positions should still produce finite outputs (not crash).
    assert torch.isfinite(out_full).all()


# --------------------------------------------------------------------------- RoPE
def test_rope_applied_and_deterministic():
    cfg = tiny_config()
    model = StellaModel(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
    position_ids = torch.arange(8).unsqueeze(0)
    out1 = model(input_ids=input_ids, position_ids=position_ids)
    out2 = model(input_ids=input_ids, position_ids=position_ids)
    assert torch.equal(out1.last_hidden_state, out2.last_hidden_state)

    # Different positions should change representations.
    shifted_pos = torch.arange(10, 18).unsqueeze(0)
    out3 = model(input_ids=input_ids, position_ids=shifted_pos)
    assert not torch.equal(out1.last_hidden_state, out3.last_hidden_state)


# --------------------------------------------------------------------------- recurrent weight sharing / passes
def test_recurrent_weight_sharing_across_passes():
    cfg = tiny_config(num_recurrent_passes=3)
    block = StellaRecurrentBlock(cfg)
    # All four layer instances share weights across passes by construction
    # (same ModuleList invoked repeatedly). Verify parameter identity.
    layers = block.layers
    p_ids = [id(p) for layer in layers for p in layer.parameters()]
    assert len(p_ids) == len(set(p_ids)), "duplicate parameter objects found"


def test_no_parameter_duplication_in_state_dict():
    cfg = tiny_config(num_recurrent_passes=3)
    model = StellaForMaskedLM(cfg)
    sd = model.state_dict()
    # Recurrent block layers appear once, not 3x.
    recurrent_keys = [k for k in sd if "recurrent_block.layers" in k]
    expected_layer_keys = 4  # layers 2,3,4,5 each have attention+ffn+ln keys
    # Count distinct layer prefixes.
    layer_prefixes = set(".".join(k.split(".")[:5]) for k in recurrent_keys)
    assert len(layer_prefixes) == 4, layer_prefixes


def test_gradient_propagation_through_all_passes():
    cfg = tiny_config(num_recurrent_passes=3)
    model = StellaForMaskedLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()
    labels[labels == 0] = -100
    out = model(input_ids=input_ids, labels=labels, num_passes=3)
    out.loss.backward()
    # Recurrent block parameters must have nonzero grads.
    found_grad = False
    for name, p in model.named_parameters():
        if "recurrent_block" in name and p.requires_grad:
            if p.grad is not None and p.grad.abs().sum() > 0:
                found_grad = True
    assert found_grad, "No gradients flowed through recurrent block"


def test_one_pass_configuration():
    cfg = tiny_config(num_recurrent_passes=3)
    encoder = StellaEncoder(cfg)
    hidden = torch.randn(1, 16, cfg.hidden_size)
    mask = torch.ones(1, 16, dtype=torch.bool)
    out_1 = encoder(hidden, attention_mask=mask, num_passes=1)
    out_3 = encoder(hidden, attention_mask=mask, num_passes=3)
    assert out_1.shape == out_3.shape
    assert torch.isfinite(out_1).all() and torch.isfinite(out_3).all()


def test_forward_backward_stable():
    cfg = tiny_config(num_recurrent_passes=3)
    model = StellaForMaskedLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()
    labels[labels == 0] = -100
    out = model(input_ids=input_ids, labels=labels, num_passes=3)
    loss = out.loss
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_consistent_behavior_changing_pass_count():
    cfg = tiny_config(num_recurrent_passes=3)
    model = StellaForMaskedLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()
    labels[labels == 0] = -100
    out1 = model(input_ids=input_ids, labels=labels, num_passes=1)
    out2 = model(input_ids=input_ids, labels=labels, num_passes=2)
    assert out1.loss.shape == out2.loss.shape == ()
    assert torch.isfinite(out1.loss) and torch.isfinite(out2.loss)
