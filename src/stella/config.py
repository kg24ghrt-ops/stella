"""Stella M1 model configuration.

All hyperparameters are configurable here without modifying source code.
"""

from transformers import PretrainedConfig


class StellaConfig(PretrainedConfig):
    """Configuration for the Stella M1 recurrent hybrid encoder."""

    model_type = "stella"

    def __init__(
        self,
        vocab_size=8192,
        hidden_size=192,
        num_hidden_layers=6,
        num_attention_heads=6,
        head_dim=32,
        intermediate_size=384,
        hidden_activation="gelu",
        max_position_embeddings=1024,
        local_attention_window=128,
        global_attention_layers=(3, 6),
        num_recurrent_passes=3,
        layer_norm_eps=1e-12,
        initializer_range=0.02,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        mask_token_id=3,
        cls_token_id=4,
        sep_token_id=5,
        tie_word_embeddings=False,
        projection_dim=192,
        contrastive_temperature=0.05,
        classifier_dropout=0.1,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.hidden_activation = hidden_activation
        self.max_position_embeddings = max_position_embeddings
        self.local_attention_window = local_attention_window
        self.global_attention_layers = tuple(global_attention_layers)
        self.num_recurrent_passes = num_recurrent_passes
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        self.mask_token_id = mask_token_id
        self.cls_token_id = cls_token_id
        self.sep_token_id = sep_token_id
        self.projection_dim = projection_dim
        self.contrastive_temperature = contrastive_temperature
        self.classifier_dropout = classifier_dropout

    @property
    def attention_head_size(self):
        return self.head_dim

    @property
    def num_logical_layers(self):
        return self.num_hidden_layers

    def recurrent_layer_indices(self):
        """1-indexed logical layer numbers that belong to the recurrent block."""
        return list(range(2, self.num_hidden_layers))
