"""Configuration for the Stella Mobile English Assistant causal decoder."""

from transformers import PretrainedConfig


class StellaCausalLMConfig(PretrainedConfig):
    """Configuration for the causal Mobile English Assistant SLM.

    A decoder-only Transformer with a hybrid attention stack: mostly Gated
    DeltaNet layers (fixed-size state, no KV-cache growth) interleaved with a
    minority of compressed full-attention layers (MLA or GQA). Optimized for
    low memory and low latency on mobile and a single T4 GPU.
    """

    model_type = "stella_causal"

    def __init__(
        self,
        vocab_size=32000,
        hidden_size=256,
        num_hidden_layers=16,
        num_query_heads=8,
        head_dim=32,
        num_kv_heads=2,
        ffn_intermediate=768,
        max_position_embeddings=4096,
        rope_base=10000.0,
        partial_rotary_frac=0.25,
        norm_eps=1e-6,
        # Attention mix
        delta_layer_frac=0.8,  # fraction of layers that are Gated DeltaNet
        attn_type="mla",  # mla | gqa for full-attention layers
        kv_lora_rank=64,
        q_lora_rank=None,
        # Embedding / head
        tie_embeddings=True,
        initializer_range=0.02,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_query_heads = num_query_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.ffn_intermediate = ffn_intermediate
        self.max_position_embeddings = max_position_embeddings
        self.rope_base = rope_base
        self.partial_rotary_frac = partial_rotary_frac
        self.norm_eps = norm_eps
        self.delta_layer_frac = delta_layer_frac
        self.attn_type = attn_type
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.tie_embeddings = tie_embeddings
        self.initializer_range = initializer_range

    @property
    def full_attn_every(self) -> int:
        """Interval (in layers) at which to place a full-attention layer."""
        if self.delta_layer_frac >= 1.0:
            return 10**9
        if self.delta_layer_frac <= 0.0:
            return 1
        return max(1, int(round(1.0 / (1.0 - self.delta_layer_frac))))
