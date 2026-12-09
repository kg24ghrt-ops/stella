"""Tests for the Stella causal decoder streaming paths.

Covers:
- GatedDeltaNet recurrent step with past state (seq_len=1 streaming)
- GatedDeltaNet hybrid path (seq_len > 1 with past state / speculative decoding)
- MLA full latent-cache history
- GQA un-expanded KV-head cache (cache uses num_kv_heads, not num_heads)
- Attention masking with padding / left-padding
- Gradient checkpointing forces use_cache=False while training
"""

import torch

from stella.model import (
    GroupedQueryAttention,
    MultiheadLatentAttention,
    StellaCausalLM,
    StellaCausalLMConfig,
)


def _tiny_config(**kwargs):
    cfg = StellaCausalLMConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_query_heads=4,
        head_dim=8,
        num_kv_heads=2,
        ffn_intermediate=64,
        max_position_embeddings=64,
        rope_base=10000.0,
        partial_rotary_frac=0.5,
        norm_eps=1e-6,
        delta_layer_frac=0.5,
        attn_type="mla",
        kv_lora_rank=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_embeddings=True,
    )
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


# --------------------------------------------------------------------------- #
# GatedDeltaNet streaming
# --------------------------------------------------------------------------- #
def test_deltanet_recurrent_step_matches_parallel_scan():
    """A single recurrent step with past state must equal a full recompute."""
    from stella.model.deltanet import GatedDeltaNet

    cfg = _tiny_config(delta_layer_frac=1.0, attn_type="mla")
    layer = GatedDeltaNet(cfg, layer_idx=0)
    layer.eval()

    batch, seq_len = 2, 8
    hidden = torch.randn(batch, seq_len, cfg.hidden_size)
    mask = torch.ones(batch, seq_len, dtype=torch.bool)

    # Prefill all but the last token -> get state.
    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=hidden[:, :-1, :],
            attention_mask=mask[:, :-1],
            use_cache=True,
        )

    # Feed the last token alone with the prefix state.
    last_hidden = hidden[:, -1:, :]
    last_mask = mask[:, -1:]
    with torch.no_grad():
        out_step, present_step = layer(
            hidden_states=last_hidden,
            attention_mask=last_mask,
            past_key_value=present_prefix,
            use_cache=True,
        )

    # Full recompute for comparison.
    with torch.no_grad():
        out_full, _ = layer(
            hidden_states=hidden,
            attention_mask=mask,
            use_cache=False,
        )

    # The step output should match the last position of the full output.
    assert out_step.shape == (batch, 1, cfg.hidden_size)
    assert torch.allclose(out_step[:, 0, :], out_full[:, -1, :], atol=1e-5), (
        "Recurrent step output does not match full-scan last position"
    )


def test_deltanet_hybrid_scan_with_past():
    """seq_len > 1 with past state must equal recomputing from scratch."""
    from stella.model.deltanet import GatedDeltaNet

    cfg = _tiny_config(delta_layer_frac=1.0, attn_type="mla")
    layer = GatedDeltaNet(cfg, layer_idx=0)
    layer.eval()

    batch, prefix, chunk = 2, 6, 4
    full_hidden = torch.randn(batch, prefix + chunk, cfg.hidden_size)
    full_mask = torch.ones(batch, prefix + chunk, dtype=torch.bool)

    # Full recompute (no past) for the entire sequence.
    with torch.no_grad():
        out_full, present_full = layer(
            hidden_states=full_hidden,
            attention_mask=full_mask,
            use_cache=True,
        )

    # Prefill the prefix, get state.
    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=full_hidden[:, :prefix, :],
            attention_mask=full_mask[:, :prefix],
            use_cache=True,
        )

    # Hybrid: feed the chunk with the prefix state.
    with torch.no_grad():
        out_chunk, _ = layer(
            hidden_states=full_hidden[:, prefix:, :],
            attention_mask=full_mask[:, prefix:],
            past_key_value=present_prefix,
            use_cache=False,
        )

    # Chunk output must match the corresponding slice of the full output.
    assert torch.allclose(out_chunk, out_full[:, prefix:, :], atol=1e-5), (
        "Hybrid scan with past does not match full recompute"
    )


def test_deltanet_no_rope_applied():
    """DeltaNet layers must not apply RoPE (NoPE)."""
    from stella.model.deltanet import GatedDeltaNet

    cfg = _tiny_config(delta_layer_frac=1.0, attn_type="mla")
    layer = GatedDeltaNet(cfg, layer_idx=0)
    # No rotary attribute should exist.
    assert not hasattr(layer, "rotary"), "DeltaNet must not apply RoPE"


# --------------------------------------------------------------------------- #
# MLA cache
# --------------------------------------------------------------------------- #
def test_mla_cache_full_history():
    """MLA present must hold the full latent history (prefix + current)."""
    cfg = _tiny_config(delta_layer_frac=0.0, attn_type="mla")
    layer = MultiheadLatentAttention(cfg, layer_idx=0)
    layer.eval()

    batch, prefix, chunk = 2, 4, 3
    full_hidden = torch.randn(batch, prefix + chunk, cfg.hidden_size)
    full_mask = torch.ones(batch, prefix + chunk, dtype=torch.bool)

    # Full recompute.
    with torch.no_grad():
        out_full, present_full = layer(
            hidden_states=full_hidden,
            attention_mask=full_mask,
            use_cache=True,
        )
    assert present_full.shape == (batch, cfg.kv_lora_rank, prefix + chunk)

    # Prefill then chunk.
    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=full_hidden[:, :prefix, :],
            attention_mask=full_mask[:, :prefix],
            use_cache=True,
        )
        assert present_prefix.shape == (batch, cfg.kv_lora_rank, prefix)
        out_chunk, present_chunk = layer(
            hidden_states=full_hidden[:, prefix:, :],
            attention_mask=full_mask[:, prefix:],
            past_key_value=present_prefix,
            use_cache=True,
        )

    # Cache after chunk must equal the full-history cache.
    assert torch.allclose(present_chunk, present_full, atol=1e-6), "MLA chunk cache must equal full-history cache"
    assert torch.allclose(out_chunk, out_full[:, prefix:, :], atol=1e-5), (
        "MLA chunk output must match full recompute slice"
    )


# --------------------------------------------------------------------------- #
# GQA cache
# --------------------------------------------------------------------------- #
def test_gqa_cache_uses_kv_heads():
    """GQA present cache must use num_kv_heads, not num_query_heads."""
    cfg = _tiny_config(delta_layer_frac=0.0, attn_type="gqa", num_kv_heads=2)
    layer = GroupedQueryAttention(cfg, layer_idx=0)
    layer.eval()

    batch, seq_len = 2, 6
    hidden = torch.randn(batch, seq_len, cfg.hidden_size)
    mask = torch.ones(batch, seq_len, dtype=torch.bool)

    with torch.no_grad():
        _, present = layer(
            hidden_states=hidden,
            attention_mask=mask,
            use_cache=True,
        )
    assert present is not None
    k_cache, v_cache = present
    # Cache shape: (batch, num_kv_heads, seq_len, head_dim)
    assert k_cache.shape == (batch, cfg.num_kv_heads, seq_len, cfg.qk_head_dim), (
        f"GQA cache must use num_kv_heads={cfg.num_kv_heads}, got {k_cache.shape}"
    )
    assert v_cache.shape == (batch, cfg.num_kv_heads, seq_len, cfg.v_head_dim)


def test_gqa_cache_with_past_matches_full():
    """GQA chunk with past cache must equal full recompute."""
    cfg = _tiny_config(delta_layer_frac=0.0, attn_type="gqa", num_kv_heads=2)
    layer = GroupedQueryAttention(cfg, layer_idx=0)
    layer.eval()

    batch, prefix, chunk = 2, 4, 3
    full_hidden = torch.randn(batch, prefix + chunk, cfg.hidden_size)
    full_mask = torch.ones(batch, prefix + chunk, dtype=torch.bool)

    with torch.no_grad():
        out_full, present_full = layer(
            hidden_states=full_hidden,
            attention_mask=full_mask,
            use_cache=True,
        )

    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=full_hidden[:, :prefix, :],
            attention_mask=full_mask[:, :prefix],
            use_cache=True,
        )
        out_chunk, present_chunk = layer(
            hidden_states=full_hidden[:, prefix:, :],
            attention_mask=full_mask[:, prefix:],
            past_key_value=present_prefix,
            use_cache=True,
        )

    assert torch.allclose(out_chunk, out_full[:, prefix:, :], atol=1e-5), (
        "GQA chunk output must match full recompute slice"
    )
    # Cache after chunk must equal full-history cache (un-expanded heads).
    assert torch.allclose(present_chunk[0], present_full[0], atol=1e-6), (
        "GQA chunk K-cache must equal full-history K-cache"
    )


def test_gqa_single_token_step_matches_full():
    """A single-token GQA step with cache must match position-wise full recompute.

    Catches the RoPE-position bug: cached prefix keys must keep their original
    positions (0..prefix-1), not be rotated by the new token's position.
    """
    cfg = _tiny_config(delta_layer_frac=0.0, attn_type="gqa", num_kv_heads=2)
    layer = GroupedQueryAttention(cfg, layer_idx=0)
    layer.eval()

    batch, prefix = 2, 5
    full_hidden = torch.randn(batch, prefix + 1, cfg.hidden_size)
    full_mask = torch.ones(batch, prefix + 1, dtype=torch.bool)

    # Full recompute (no cache).
    with torch.no_grad():
        out_full, _ = layer(
            hidden_states=full_hidden,
            attention_mask=full_mask,
            use_cache=False,
        )

    # Prefill prefix, get RAW cache.
    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=full_hidden[:, :prefix, :],
            attention_mask=full_mask[:, :prefix],
            use_cache=True,
        )

    # Single-token step with cache — the new token is at absolute position
    # `prefix`, cached keys are at positions 0..prefix-1.
    last_hidden = full_hidden[:, -1:, :]
    last_mask = full_mask[:, -1:]
    with torch.no_grad():
        out_step, _ = layer(
            hidden_states=last_hidden,
            attention_mask=last_mask,
            past_key_value=present_prefix,
            use_cache=False,
        )

    assert out_step.shape == (batch, 1, cfg.hidden_size)
    assert torch.allclose(out_step[:, 0, :], out_full[:, -1, :], atol=1e-5), (
        "GQA single-token step with cache must match full recompute last position"
    )


def test_gqa_cache_with_attention_mask_none():
    """GQA with cache and attention_mask=None must not crash (shape mismatch)."""
    cfg = _tiny_config(delta_layer_frac=0.0, attn_type="gqa", num_kv_heads=2)
    layer = GroupedQueryAttention(cfg, layer_idx=0)
    layer.eval()

    batch, prefix, chunk = 2, 3, 2
    full_hidden = torch.randn(batch, prefix + chunk, cfg.hidden_size)

    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=full_hidden[:, :prefix, :],
            attention_mask=None,
            use_cache=True,
        )
        out_chunk, _ = layer(
            hidden_states=full_hidden[:, prefix:, :],
            attention_mask=None,
            past_key_value=present_prefix,
            use_cache=False,
        )
    assert out_chunk.shape == (batch, chunk, cfg.hidden_size)
    assert torch.isfinite(out_chunk).all()


def test_mla_cache_with_attention_mask_none():
    """MLA with cache and attention_mask=None must not crash (shape mismatch)."""
    cfg = _tiny_config(delta_layer_frac=0.0, attn_type="mla")
    layer = MultiheadLatentAttention(cfg, layer_idx=0)
    layer.eval()

    batch, prefix, chunk = 2, 3, 2
    full_hidden = torch.randn(batch, prefix + chunk, cfg.hidden_size)

    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=full_hidden[:, :prefix, :],
            attention_mask=None,
            use_cache=True,
        )
        out_chunk, _ = layer(
            hidden_states=full_hidden[:, prefix:, :],
            attention_mask=None,
            past_key_value=present_prefix,
            use_cache=False,
        )
    assert out_chunk.shape == (batch, chunk, cfg.hidden_size)
    assert torch.isfinite(out_chunk).all()


def test_mla_cache_with_past_matches_full():
    """MLA chunk with past cache must equal full recompute."""
    cfg = _tiny_config(delta_layer_frac=0.0, attn_type="mla")
    layer = MultiheadLatentAttention(cfg, layer_idx=0)
    layer.eval()

    batch, prefix, chunk = 2, 4, 3
    full_hidden = torch.randn(batch, prefix + chunk, cfg.hidden_size)
    full_mask = torch.ones(batch, prefix + chunk, dtype=torch.bool)

    with torch.no_grad():
        out_full, present_full = layer(
            hidden_states=full_hidden,
            attention_mask=full_mask,
            use_cache=True,
        )
    assert present_full.shape == (batch, cfg.kv_lora_rank, prefix + chunk)

    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=full_hidden[:, :prefix, :],
            attention_mask=full_mask[:, :prefix],
            use_cache=True,
        )
        assert present_prefix.shape == (batch, cfg.kv_lora_rank, prefix)
        out_chunk, present_chunk = layer(
            hidden_states=full_hidden[:, prefix:, :],
            attention_mask=full_mask[:, prefix:],
            past_key_value=present_prefix,
            use_cache=True,
        )

    # Cache after chunk must equal the full-history cache.
    assert torch.allclose(present_chunk, present_full, atol=1e-6), "MLA chunk cache must equal full-history cache"
    assert torch.allclose(out_chunk, out_full[:, prefix:, :], atol=1e-5), (
        "MLA chunk output must match full recompute slice"
    )


def test_mla_single_token_step_matches_full():
    """A single-token MLA step with cache must match position-wise full recompute.

    Catches the RoPE-position bug: cached prefix latents must keep their
    original positions (0..prefix-1), not be rotated by the new token's
    position.
    """
    cfg = _tiny_config(delta_layer_frac=0.0, attn_type="mla")
    layer = MultiheadLatentAttention(cfg, layer_idx=0)
    layer.eval()

    batch, prefix = 2, 5
    full_hidden = torch.randn(batch, prefix + 1, cfg.hidden_size)
    full_mask = torch.ones(batch, prefix + 1, dtype=torch.bool)

    # Full recompute (no cache).
    with torch.no_grad():
        out_full, _ = layer(
            hidden_states=full_hidden,
            attention_mask=full_mask,
            use_cache=False,
        )

    # Prefill prefix, get latent cache.
    with torch.no_grad():
        _, present_prefix = layer(
            hidden_states=full_hidden[:, :prefix, :],
            attention_mask=full_mask[:, :prefix],
            use_cache=True,
        )

    # Single-token step with cache.
    last_hidden = full_hidden[:, -1:, :]
    last_mask = full_mask[:, -1:]
    with torch.no_grad():
        out_step, _ = layer(
            hidden_states=last_hidden,
            attention_mask=last_mask,
            past_key_value=present_prefix,
            use_cache=False,
        )

    assert out_step.shape == (batch, 1, cfg.hidden_size)
    assert torch.allclose(out_step[:, 0, :], out_full[:, -1, :], atol=1e-5), (
        "MLA single-token step with cache must match full recompute last position"
    )


# --------------------------------------------------------------------------- #
# Attention masking with padding
# --------------------------------------------------------------------------- #
def test_attention_mask_with_padding():
    """Padding positions must not affect non-padding positions' logits.

    Changing a padding token's id must not change logits at valid positions,
    because padding is excluded from the causal + pad mask.
    """
    cfg = _tiny_config(delta_layer_frac=0.5, attn_type="mla")
    model = StellaCausalLM(cfg)
    model.eval()

    batch, seq_len = 2, 10
    input_ids = torch.randint(0, cfg.vocab_size, (batch, seq_len))
    # Left-pad: first two positions are padding for sequence 0.
    attention_mask = torch.ones(batch, seq_len, dtype=torch.bool)
    attention_mask[0, :2] = False

    with torch.no_grad():
        out_base = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )["logits"]

    # Change the padding token ids; non-pad logits must be unchanged.
    input_ids_modified = input_ids.clone()
    input_ids_modified[0, :2] = cfg.vocab_size - 1  # bogus pad token
    with torch.no_grad():
        out_modified = model(
            input_ids=input_ids_modified,
            attention_mask=attention_mask,
            use_cache=False,
        )["logits"]

    # All valid positions (mask=True) must have identical logits.
    valid = attention_mask.bool()
    assert torch.allclose(out_base[valid], out_modified[valid], atol=1e-5), (
        "Padding token ids must not affect valid positions' logits"
    )
    assert torch.isfinite(out_base).all()


# --------------------------------------------------------------------------- #
# Gradient checkpointing forces use_cache=False
# --------------------------------------------------------------------------- #
def test_gradient_checkpointing_disables_cache():
    """use_cache must be False while training with gradient checkpointing."""
    cfg = _tiny_config(delta_layer_frac=0.5, attn_type="mla")
    model = StellaCausalLM(cfg)
    model.gradient_checkpointing_enable()
    model.train()

    batch, seq_len = 2, 8
    input_ids = torch.randint(0, cfg.vocab_size, (batch, seq_len))
    labels = input_ids.clone()

    out = model(input_ids=input_ids, labels=labels, use_cache=True)
    assert out["past_key_values"] is None, "use_cache must be False (no cache) when gradient checkpointing + training"


# --------------------------------------------------------------------------- #
# SwiGLU sanity (unchanged)
# --------------------------------------------------------------------------- #
def test_swiglu_shapes():
    from stella.model.swiglu import SwiGLU

    cfg = _tiny_config()
    ffn = SwiGLU(cfg)
    hidden = torch.randn(2, 5, cfg.hidden_size)
    out = ffn(hidden)
    assert out.shape == (2, 5, cfg.hidden_size)
    assert torch.isfinite(out).all()
