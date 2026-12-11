"""Mini Protein LM — the whole model in one readable file.

This is the transformers port of `model.py` from the course companion app
(https://github.com/masaomi/bio-llm-training, folder `mini_llm/`). The maths is identical:
the same five operations per block, in the same order, with the same parameter names.

Two models share this class. The only difference is one line in `attention_mask_for`:
the decoder adds minus infinity to the upper triangle, so a residue may only look to its left.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutput, MaskedLMOutput
from transformers.modeling_utils import PreTrainedModel

from .configuration_mini_protein_lm import MiniProteinLMConfig

NEG = -1e9


class MiniProteinLMBlock(nn.Module):
    """LayerNorm → self-attention → LayerNorm → feed-forward, each with a residual connection."""

    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.heads = config.num_attention_heads
        self.ln1 = nn.LayerNorm(d, eps=config.layer_norm_eps)
        self.qkv = nn.Linear(d, 3 * d)          # query, key and value projections, stacked
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d, eps=config.layer_norm_eps)
        self.fc1 = nn.Linear(d, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, d)

    def forward(self, x, mask):
        B, T, D = x.shape
        dh = D // self.heads
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, dh).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(dh) + mask     # (B, heads, T, T)
        att = att.softmax(-1)                                      # these are the attention weights
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, D))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x, att


class MiniProteinLMPreTrainedModel(PreTrainedModel):
    config_class = MiniProteinLMConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _supports_sdpa = False
    _supports_flash_attn = False

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            bound = 1 / math.sqrt(module.in_features)
            nn.init.uniform_(module.weight, -bound, bound)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


class MiniProteinLMModel(MiniProteinLMPreTrainedModel):
    """The trunk: token ids in, one vector per position out."""

    def __init__(self, config):
        super().__init__(config)
        d = config.hidden_size
        self.tok = nn.Embedding(config.vocab_size, d)
        self.pos = nn.Embedding(config.max_position_embeddings, d)
        self.blocks = nn.ModuleList(MiniProteinLMBlock(config) for _ in range(config.num_hidden_layers))
        self.ln = nn.LayerNorm(d, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.tok

    def set_input_embeddings(self, value):
        self.tok = value

    def attention_mask_for(self, input_ids, attention_mask):
        B, T = input_ids.shape
        keep = attention_mask if attention_mask is not None else (input_ids != self.config.pad_token_id).long()
        mask = torch.zeros(B, 1, T, T, device=input_ids.device, dtype=self.tok.weight.dtype)
        mask = mask.masked_fill(keep[:, None, None, :] == 0, NEG)        # never look at padding
        if self.config.causal:                                           # <- encoder becomes decoder here
            mask = mask + torch.full((T, T), NEG, device=input_ids.device, dtype=mask.dtype).triu(1)
        return mask

    def forward(self, input_ids, attention_mask=None, output_attentions=False,
                output_hidden_states=False, return_dict=True, **kwargs):
        B, T = input_ids.shape
        if T > self.config.max_position_embeddings:
            raise ValueError("this model was trained for at most %d tokens, got %d"
                             % (self.config.max_position_embeddings, T))
        mask = self.attention_mask_for(input_ids, attention_mask)
        x = self.tok(input_ids) + self.pos(torch.arange(T, device=input_ids.device))
        hiddens, attentions = [], []
        for block in self.blocks:
            if output_hidden_states:
                hiddens.append(x)
            x, att = block(x, mask)
            if output_attentions:
                attentions.append(att)
        x = self.ln(x)
        if output_hidden_states:
            hiddens.append(x)
        if not return_dict:
            return tuple(v for v in (x, tuple(hiddens) or None, tuple(attentions) or None) if v is not None)
        return BaseModelOutput(last_hidden_state=x,
                               hidden_states=tuple(hiddens) if output_hidden_states else None,
                               attentions=tuple(attentions) if output_attentions else None)


class _WithOutputLayer(MiniProteinLMPreTrainedModel):
    """Shared head: the output layer reuses the input embedding matrix, plus one bias per token."""

    def __init__(self, config):
        super().__init__(config)
        self.model = MiniProteinLMModel(config)
        self.output_bias = nn.Parameter(torch.zeros(config.vocab_size))
        self.post_init()

    def get_input_embeddings(self):
        return self.model.tok

    def set_input_embeddings(self, value):
        self.model.tok = value

    def get_output_embeddings(self):
        return None

    def logits_from(self, hidden):
        return F.linear(hidden, self.model.tok.weight, self.output_bias)


class MiniProteinLMForMaskedLM(_WithOutputLayer):
    """The encoder: recover residues replaced by <mask>."""

    def forward(self, input_ids, attention_mask=None, labels=None, output_attentions=False,
                output_hidden_states=False, return_dict=True, **kwargs):
        out = self.model(input_ids, attention_mask=attention_mask, output_attentions=output_attentions,
                         output_hidden_states=output_hidden_states, return_dict=True)
        logits = self.logits_from(out.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), labels.view(-1), ignore_index=-100)
        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)
        return MaskedLMOutput(loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions)


class MiniProteinLMForCausalLM(_WithOutputLayer, GenerationMixin):
    """The decoder: predict the next residue. Start the prompt with <cyto> or <memb> to steer it."""

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        # No key/value cache: the model is small enough that a full pass per token is cheap,
        # and leaving the cache out keeps this file readable.
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def forward(self, input_ids, attention_mask=None, labels=None, output_attentions=False,
                output_hidden_states=False, return_dict=True, **kwargs):
        out = self.model(input_ids, attention_mask=attention_mask, output_attentions=output_attentions,
                         output_hidden_states=output_hidden_states, return_dict=True)
        logits = self.logits_from(out.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, self.config.vocab_size),
                                   labels[:, 1:].reshape(-1), ignore_index=self.config.pad_token_id)
        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)
        return CausalLMOutput(loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions)


__all__ = ["MiniProteinLMPreTrainedModel", "MiniProteinLMModel",
           "MiniProteinLMForMaskedLM", "MiniProteinLMForCausalLM"]
