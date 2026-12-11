"""A minimal protein language model: the whole architecture in one short file.

The same class is used twice in this folder:

* ``causal=False``  -> an *encoder* (BERT / ESM-2 style), trained by masked
  language modelling. Every residue sees the whole sequence.
* ``causal=True``   -> a *decoder* (GPT / ProtGPT2 style), trained by next-token
  prediction. Every residue only sees what is on its left.

The only difference between the two is one line: the attention mask.
``app/model.js`` is a line-by-line port of ``forward`` to JavaScript.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- tokenizer (nb01): one token per amino acid, plus a few special tokens ------------
SPECIALS = ["<pad>", "<cls>", "<eos>", "<mask>", "<cyto>", "<memb>"]
AMINO = list("ACDEFGHIKLMNPQRSTVWY")
VOCAB = SPECIALS + AMINO
PAD, CLS, EOS, MASK, CYTO, MEMB = range(6)
STOI = {t: i for i, t in enumerate(VOCAB)}
MAX_RESIDUES = 300
MAX_LEN = MAX_RESIDUES + 2  # first token + residues + <eos>


def encode(seq, first=CLS):
    """'MKV' -> [first, M, K, V, <eos>]"""
    return [first] + [STOI[a] for a in seq] + [EOS]


def decode(ids):
    return "".join(VOCAB[i] for i in ids if i >= len(SPECIALS))


# --- transformer block ----------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)  # query, key and value projections, stacked
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x, mask):
        B, T, D = x.shape
        dh = D // self.heads
        # self-attention: each position builds a query, compares it with every key ...
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, dh).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(dh) + mask  # (B, heads, T, T)
        att = att.softmax(-1)  # ... and these are the attention weights we visualise
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, D))
        # feed-forward network, applied to each position separately
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x, att


class MiniProteinLM(nn.Module):
    def __init__(self, causal, d=128, layers=4, heads=4):
        super().__init__()
        self.causal = causal
        self.tok = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Embedding(MAX_LEN, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.bias = nn.Parameter(torch.zeros(len(VOCAB)))
        for emb in (self.tok, self.pos):  # small initial embeddings (GPT-2 style)
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, ids):
        """ids: (B, T) token ids -> logits (B, T, vocab), hidden (B, T, d), attentions."""
        B, T = ids.shape
        mask = torch.zeros(B, 1, T, T, device=ids.device)
        mask = mask.masked_fill((ids == PAD)[:, None, None, :], -1e9)  # never look at padding
        if self.causal:  # <- the one line that turns an encoder into a decoder
            mask = mask + torch.full((T, T), -1e9, device=ids.device).triu(1)
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device))
        attentions = []
        for block in self.blocks:
            x, att = block(x, mask)
            attentions.append(att)
        hidden = self.ln(x)
        logits = hidden @ self.tok.weight.T + self.bias  # output layer shares the embedding
        return logits, hidden, attentions

    @torch.no_grad()
    def embed(self, seq):
        """Sequence-level embedding: mean of the residue embeddings (nb02)."""
        ids = torch.tensor([encode(seq)], device=self.bias.device)
        return self(ids)[1][0, 1:-1].mean(0)
