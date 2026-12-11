"""Configuration for the Mini Protein LM — a small teaching protein language model."""
from transformers.configuration_utils import PretrainedConfig


class MiniProteinLMConfig(PretrainedConfig):
    """One configuration for both members of the family.

    `causal=False` is the encoder, trained by masked language modelling (BERT / ESM-2 style).
    `causal=True`  is the decoder, trained by next-token prediction (GPT / ProtGPT2 style).
    Nothing else differs between the two.
    """

    model_type = "mini_protein_lm"

    def __init__(
        self,
        vocab_size=26,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=512,
        max_position_embeddings=302,
        layer_norm_eps=1e-5,
        causal=False,
        initializer_range=0.02,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        mask_token_id=3,
        tie_word_embeddings=True,
        use_cache=False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.layer_norm_eps = layer_norm_eps
        self.causal = causal
        self.initializer_range = initializer_range
        self.mask_token_id = mask_token_id
        self.use_cache = use_cache
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["MiniProteinLMConfig"]
