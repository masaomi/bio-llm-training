---
license: cc-by-4.0
library_name: transformers
tags:
  - protein-language-model
  - biology
  - proteins
  - educational
  - tiny
pipeline_tag: fill-mask
---

# mini-protein-lm-mlm — encoder, masked language modelling

> **These weights are not on the Hugging Face Hub.** Nothing has been uploaded to huggingface.co.
> This folder *is* the repository, and it lives in GitHub at
> <https://github.com/masaomi/bio-llm-training/tree/main/mini_llm/hf/mini-protein-lm-mlm>.
> `from_pretrained` therefore takes a path, not a model id. Re-run
> `python hf/export_hf.py --hub-id <user>/mini-protein-lm` before uploading, so that these cards name the
> real repository.


A **teaching** protein language model: 835,354 parameters, 4 layers, 4 heads, width 128,
one token per amino acid. It is small enough to read end to end, retrain in about twenty minutes on a
laptop, and run in a web page with no installation.

It is **not** a research model. The smallest ESM-2 is about ten times larger and saw roughly a thousand
times more sequences. Use ESM-2, the Nucleotide Transformer or REXzyme for real work.

## What it is for

Seeing how a protein language model is made and what pretraining changes. The companion app shows
tokenization, masked prediction, embeddings, attention, classification and generation on these exact
weights, in the browser, with a switch between trained and random weights:
<https://github.com/masaomi/bio-llm-training> (folder `mini_llm/`).

It was built alongside the SIB course *Biological LLMs for Bioinformatics* (December 2026).

## The family

| Repository | Training task | Use it for |
|---|---|---|
| `mini-protein-lm-mlm` | masked language modelling | embeddings, attention, a frozen classifier head |
| `mini-protein-lm-clm` | next-token prediction | generating sequences, steered by a control token |

Both come from one class with one difference: the decoder's attention mask hides everything to the right.

## Usage

```python
from transformers import AutoTokenizer, AutoModelForMaskedLM

source = "mini_llm/hf/mini-protein-lm-mlm"   # or wherever you cloned it to
tokenizer = AutoTokenizer.from_pretrained(source)
model = AutoModelForMaskedLM.from_pretrained(source, trust_remote_code=True).eval()
import torch

ids = tokenizer("MKRKTLPLLALVATSLFLSA", return_tensors="pt")
with torch.no_grad():
    out = model(**ids, output_attentions=True, output_hidden_states=True)

# a sequence-level embedding, as in the course notebook nb02
embedding = out.hidden_states[-1][0, 1:-1].mean(0)      # (128,)
attention = out.attentions[3][0, 2]                     # layer 4, head 3
```

## Training data

59,728 reviewed bacterial proteins from UniProtKB (50–300 residues, subcellular location annotated
as cytoplasm or membrane), 11,882,582 residues, retrieved on 11 December 2026 by `fetch_data.py`.
57,728 sequences for training, 2,000 held out. The 120 proteins of the course's
`cytoplasm_membrane_data/` were removed first, by accession **and** by exact sequence.

Homologues from other species were **not** removed, so any evaluation on those 120 proteins is
optimistic. UniProtKB is distributed under CC BY 4.0.

## Training

4,000 steps of batch 128, AdamW, learning rate 1e-3 with 300 warm-up steps and a cosine schedule,
about 20 minutes on an Apple laptop GPU (about 35 minutes on a CPU).
Validation perplexity on the 2,000 held-out sequences: **26.71 → 12.77**
(amino-acid frequencies alone give 17.5; a blind guess gives 20).

## Tokenizer

26 tokens: `<pad> <cls> <eos> <mask> <cyto> <memb>` and the 20 standard amino acids.
Anything else — including `X`, `B`, `Z`, `U` and `O` — becomes `<mask>`.
`<cyto>` and `<memb>` are control tokens used only by the `-clm` member; put one at the
front of the prompt to steer generation.

## What this model cannot do

- It knows bacterial proteins of 50–300 residues, and nothing about structure.
- Generated sequences are untested samples. Nothing here says they would fold or function.
- There is no evaluation beyond the one teaching task in the companion app.

## Citation

Built on the SIB course material at <https://github.com/sib-swiss/bio-llm-training> (CC BY 4.0).
Model weights: CC BY 4.0.
