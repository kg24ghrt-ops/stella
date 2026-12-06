"""Inference tests for Stella M1 (CPU, stateless API)."""

import torch

from stella.config import StellaConfig
from stella.inference import StellaInferenceAPI
from stella.model.model import StellaForMaskedLM, StellaForSequenceClassification


def _small_config(**kwargs):
    cfg = StellaConfig(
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
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


def test_inference_token_and_sentence_embeddings():
    config = _small_config()
    model = StellaForMaskedLM(config)
    api = StellaInferenceAPI(model=model, num_passes=2)

    input_ids = torch.tensor([[5, 7, 9, 11]])
    tok_emb = api.token_embeddings(input_ids)
    assert tok_emb.shape == (1, 4, 32)
    assert torch.isfinite(tok_emb).all()

    sent_emb = api.sentence_embedding(input_ids)
    assert sent_emb.shape == (1, 32)
    assert torch.isfinite(sent_emb).all()


def test_inference_similarity():
    config = _small_config(num_recurrent_passes=1)
    model = StellaForMaskedLM(config)
    api = StellaInferenceAPI(model=model, num_passes=1)

    a = torch.tensor([[1, 2, 3]])
    b = torch.tensor([[1, 2, 3]])
    c = torch.tensor([[9, 9, 9]])
    sim_same = api.similarity(a, b)
    sim_diff = api.similarity(a, c)
    assert -1.0 - 1e-5 <= sim_same <= 1.0 + 1e-5
    assert -1.0 - 1e-5 <= sim_diff <= 1.0 + 1e-5
    assert sim_same > sim_diff


def test_classification_inference():
    config = _small_config()
    model = StellaForSequenceClassification(config, num_labels=3)
    api = StellaInferenceAPI(model=model, num_passes=1)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    logits = api.classify(input_ids)
    assert logits.shape == (1, 3)
    assert torch.isfinite(logits).all()
