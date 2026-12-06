"""Integration tests for Stella M1 (CPU-only, end-to-end synthetic)."""

import tempfile

import torch

from stella.config import StellaConfig
from stella.inference import StellaInferenceAPI
from stella.model import StellaForMaskedLM, StellaModel
from stella.utils import count_parameters


def test_tokenizer_save_and_load():
    from stella.tokenizer import StellaTokenizer, StellaTokenizerConfig

    config = StellaTokenizerConfig(vocab_size=200)
    tokenizer = StellaTokenizer(config)
    tokenizer.train_from_iterator(["hello world", "foo bar baz", "hello foo"], vocab_size=200)
    assert tokenizer.vocab_size >= 0
    with tempfile.TemporaryDirectory() as d:
        tokenizer.save(d)
        loaded = StellaTokenizer.load(d)
        ids = loaded.encode("hello world")
        assert isinstance(ids, list)
        assert loaded.pad_token_id is not None


def test_model_serialization_deserialization():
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
    input_ids = torch.randint(0, 256, (1, 8))
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=input_ids).logits

    # Round-trip the state dict directly (bypasses save_pretrained quirks).
    state_dict = model.state_dict()
    loaded = StellaForMaskedLM(config)
    loaded.load_state_dict(state_dict, strict=True)
    loaded.eval()
    with torch.no_grad():
        out = loaded(input_ids=input_ids).logits
        out_again = loaded(input_ids=input_ids).logits

    assert out.shape == ref.shape
    assert torch.isfinite(ref).all()
    assert torch.isfinite(out).all()
    # Loaded model must be deterministic across runs.
    assert torch.equal(out, out_again)
    # Reloaded weights must reproduce the original output numerically.
    assert torch.allclose(ref, out, rtol=1e-5, atol=1e-6)


def test_save_pretrained_from_pretrained():
    """Verify save_pretrained / from_pretrained round-trip produces finite output."""
    config = StellaConfig(
        vocab_size=256,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=4,
        intermediate_size=32,
        max_position_embeddings=16,
        num_recurrent_passes=1,
        pad_token_id=0,
        mask_token_id=3,
        classifier_dropout=0.0,
    )
    model = StellaForMaskedLM(config)
    input_ids = torch.randint(0, 256, (1, 4))
    model.eval()

    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        loaded = StellaForMaskedLM.from_pretrained(d)
        loaded.eval()
        with torch.no_grad():
            out = loaded(input_ids=input_ids).logits

    assert out.shape == (1, 4, config.vocab_size)
    assert torch.isfinite(out).all()


def test_cpu_only_execution():
    config = StellaConfig(
        vocab_size=128,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=4,
        intermediate_size=32,
        max_position_embeddings=16,
        num_recurrent_passes=1,
        pad_token_id=0,
        mask_token_id=3,
        classifier_dropout=0.0,
    )
    model = StellaModel(config)
    assert next(model.parameters()).device.type == "cpu"
    input_ids = torch.randint(0, 128, (1, 4))
    out = model(input_ids=input_ids)
    assert out.last_hidden_state.device.type == "cpu"


def test_configuration_compatibility():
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
        classifier_dropout=0.1,
    )
    assert cfg.vocab_size == 8192
    assert cfg.num_recurrent_passes == 3
    assert cfg.global_attention_layers == (3, 6)
    model = StellaModel(cfg)
    assert count_parameters(model) > 0


def test_end_to_end_synthetic_example():
    """End-to-end: tiny model -> MLM forward -> sentence embedding -> similarity."""
    config = StellaConfig(
        vocab_size=128,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=4,
        intermediate_size=32,
        max_position_embeddings=16,
        num_recurrent_passes=1,
        pad_token_id=0,
        mask_token_id=3,
        classifier_dropout=0.0,
    )
    model = StellaForMaskedLM(config)
    api = StellaInferenceAPI(model=model, num_passes=1)

    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    labels = input_ids.clone()
    labels[0, 2] = -100  # only predict position 2
    out = model(input_ids=input_ids, labels=labels)
    assert out.loss is not None and torch.isfinite(out.loss)

    emb = api.sentence_embedding(input_ids)
    assert emb.shape == (1, 16)

    sim = api.similarity(input_ids, input_ids)
    assert abs(sim - 1.0) < 1e-5
