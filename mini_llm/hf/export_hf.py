#!/usr/bin/env python3
"""Turn the two trained checkpoints into two Hugging Face model repositories.

    python hf/export_hf.py                      # writes hf/<name>-mlm/ and hf/<name>-clm/
    python hf/export_hf.py --name picoprot      # a different repository name

Each folder is a complete repository: config.json, model.safetensors, the tokenizer, the two
modeling files (loaded with trust_remote_code=True) and a model card. No .gitattributes: Hugging Face
writes its own, and one with `filter=lfs` inside this repository would need git-lfs to check out.
The script then loads each one back with transformers and checks it against `model.py`,
so the folder is never written without being verified.

Nothing is uploaded: without --hub-id the model cards say so and show how to load from a path.
To publish:  hf auth login, then this script with --hub-id <user>/<name>, then
             hf upload <user>/<folder-name> hf/<folder-name> .
"""
import argparse
import json
import pathlib
import shutil
import sys

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, processors

HERE = pathlib.Path(__file__).parent
MINI = HERE.parent
sys.path.insert(0, str(MINI))
from model import AMINO, MAX_LEN, SPECIALS, VOCAB, MiniProteinLM, encode  # noqa: E402

CARD = """---
license: cc-by-4.0
library_name: transformers
tags:
  - protein-language-model
  - biology
  - proteins
  - educational
  - tiny
pipeline_tag: {pipeline}
---

# {repo} — {role}
{where}

A **teaching** protein language model: {params} parameters, {layers} layers, {heads} heads, width {width},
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
| `{base}-mlm` | masked language modelling | embeddings, attention, a frozen classifier head |
| `{base}-clm` | next-token prediction | generating sequences, steered by a control token |

Both come from one class with one difference: the decoder's attention mask hides everything to the right.

## Usage

```python
from transformers import AutoTokenizer, {auto_class}

{load}
tokenizer = AutoTokenizer.from_pretrained(source)
model = {auto_class}.from_pretrained(source, trust_remote_code=True).eval()
{example}
```

## Training data

{n_seq:,} reviewed bacterial proteins from UniProtKB (50–300 residues, subcellular location annotated
as cytoplasm or membrane), {n_res:,} residues, retrieved on 11 December 2026 by `fetch_data.py`.
{n_train:,} sequences for training, 2,000 held out. The 120 proteins of the course's
`cytoplasm_membrane_data/` were removed first, by accession **and** by exact sequence.

Homologues from other species were **not** removed, so any evaluation on those 120 proteins is
optimistic. UniProtKB is distributed under CC BY 4.0.

## Training

{steps:,} steps of batch 128, AdamW, learning rate 1e-3 with 300 warm-up steps and a cosine schedule,
about {minutes} minutes on an Apple laptop GPU (about 35 minutes on a CPU).
Validation perplexity on the 2,000 held-out sequences: **{ppl_start} → {ppl_end}**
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
"""

MLM_EXAMPLE = """
import torch

ids = tokenizer("MKRKTLPLLALVATSLFLSA", return_tensors="pt")
with torch.no_grad():
    out = model(**ids, output_attentions=True, output_hidden_states=True)

# a sequence-level embedding, as in the course notebook nb02
embedding = out.hidden_states[-1][0, 1:-1].mean(0)      # (128,)
attention = out.attentions[3][0, 2]                     # layer 4, head 3
"""

CLM_EXAMPLE = """
import torch

prompt = torch.tensor([[tokenizer.convert_tokens_to_ids("<memb>")]])   # or "<cyto>", or "<cls>"
out = model.generate(prompt, do_sample=True, temperature=1.0, top_k=0,
                     max_new_tokens=200, eos_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(out[0], skip_special_tokens=True))
"""

def build_tokenizer(out):
    """Character-level: BPE with no merges splits a sequence into single letters."""
    vocab = {t: i for i, t in enumerate(VOCAB)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<mask>"))
    tok.post_processor = processors.TemplateProcessing(
        single="<cls> $A <eos>", pair="<cls> $A <eos> $B:1 <eos>:1",
        special_tokens=[("<cls>", vocab["<cls>"]), ("<eos>", vocab["<eos>"])])
    tok.decoder = decoders.Fuse()
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": MAX_LEN,
        "pad_token": "<pad>", "cls_token": "<cls>", "bos_token": "<cls>",
        "eos_token": "<eos>", "sep_token": "<eos>", "mask_token": "<mask>", "unk_token": "<mask>",
        "additional_special_tokens": ["<cyto>", "<memb>"],   # control tokens, skipped when decoding
        "clean_up_tokenization_spaces": False,
    }, indent=1), encoding="utf-8")
    (out / "special_tokens_map.json").write_text(json.dumps({
        "pad_token": "<pad>", "cls_token": "<cls>", "bos_token": "<cls>",
        "eos_token": "<eos>", "mask_token": "<mask>", "unk_token": "<mask>",
        "additional_special_tokens": ["<cyto>", "<memb>"],
    }, indent=1), encoding="utf-8")
    # vocab.txt is not read by this tokenizer; it is there so a human can see the 26 tokens
    (out / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")


def state_dict_for(model):
    """The checkpoint of model.py, renamed to the layout of modeling_mini_protein_lm.py."""
    out = {}
    for k, v in model.state_dict().items():
        out[("output_bias" if k == "bias" else "model." + k)] = v.contiguous().clone()
    return out


NOT_ON_HUB = """
> **These weights are not on the Hugging Face Hub.** Nothing has been uploaded to huggingface.co.
> This folder *is* the repository, and it lives in GitHub at
> <https://github.com/masaomi/bio-llm-training/tree/main/mini_llm/hf/{repo}>.
> `from_pretrained` therefore takes a path, not a model id. Re-run
> `python hf/export_hf.py --hub-id <user>/{base}` before uploading, so that these cards name the
> real repository.
"""


def write_repo(out, causal, facts, name, base, hub_id=None):
    out.mkdir(parents=True, exist_ok=True)
    model = MiniProteinLM(causal=causal)
    model.load_state_dict(torch.load(MINI / "data" / ("decoder.pt" if causal else "encoder.pt"), map_location="cpu"))
    model.eval()
    save_file(state_dict_for(model), str(out / "model.safetensors"),
              metadata={"format": "pt", "source": "mini_llm/model.py"})

    cls = "MiniProteinLMForCausalLM" if causal else "MiniProteinLMForMaskedLM"
    config = {
        "architectures": [cls],
        "model_type": "mini_protein_lm",
        "auto_map": {
            "AutoConfig": "configuration_mini_protein_lm.MiniProteinLMConfig",
            "AutoModel": "modeling_mini_protein_lm.MiniProteinLMModel",
            ("AutoModelForCausalLM" if causal else "AutoModelForMaskedLM"):
                "modeling_mini_protein_lm." + cls,
        },
        "vocab_size": len(VOCAB), "hidden_size": 128, "num_hidden_layers": 4,
        "num_attention_heads": 4, "intermediate_size": 512, "max_position_embeddings": MAX_LEN,
        "layer_norm_eps": 1e-5, "causal": causal, "initializer_range": 0.02,
        "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "mask_token_id": 3,
        "tie_word_embeddings": True, "use_cache": False, "torch_dtype": "float32",
        "transformers_version": "5.0.0",
    }
    (out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    if causal:
        (out / "generation_config.json").write_text(json.dumps(
            {"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
             "do_sample": True, "temperature": 1.0, "max_new_tokens": 200, "use_cache": False},
            indent=1), encoding="utf-8")
    build_tokenizer(out)
    for f in ("configuration_mini_protein_lm.py", "modeling_mini_protein_lm.py"):
        shutil.copy(HERE / f, out / f)

    hist = facts["curves"]["decoder" if causal else "encoder"]
    source = ('name = "%s-%s"' % (hub_id, "clm" if causal else "mlm") if hub_id
              else 'source = "mini_llm/hf/%s"   # or wherever you cloned it to' % out.name)
    if hub_id:
        source = source.replace("name = ", "source = ")
    (out / "README.md").write_text(CARD.format(
        where="" if hub_id else NOT_ON_HUB.format(repo=out.name, base=base),
        load=source, repo=out.name, base=base, role="decoder, next-token prediction" if causal else "encoder, masked language modelling",
        pipeline="text-generation" if causal else "fill-mask",
        auto_class="AutoModelForCausalLM" if causal else "AutoModelForMaskedLM",
        example=(CLM_EXAMPLE if causal else MLM_EXAMPLE).strip(),
        params=f"{facts['parameters']:,}", layers=4, heads=4, width=128,
        n_seq=facts["corpus_sequences"], n_res=facts["corpus_residues"], n_train=facts["train_sequences"],
        steps=facts["steps"]["decoder" if causal else "encoder"], minutes=16 if causal else 20,
        ppl_start=hist[0][1], ppl_end=hist[-1][1]), encoding="utf-8")
    return model


def verify(out, causal, reference):
    """Load the folder back through transformers and compare with model.py."""
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer
    auto = AutoModelForCausalLM if causal else AutoModelForMaskedLM
    tok = AutoTokenizer.from_pretrained(str(out), trust_remote_code=True)
    hf = auto.from_pretrained(str(out), trust_remote_code=True).eval()

    seq = "MKRKTLPLLALVATSLFLSACDDRSDDLKAISKFKDLTPPRFSDVVSRQDDVSEEWSQVGFSSGLTLQVLRTRE"
    ids_ref = torch.tensor([encode(seq)])
    ids_tok = tok(seq, return_tensors="pt")["input_ids"]
    if not torch.equal(ids_ref, ids_tok):
        sys.exit("tokenizer mismatch for %s:\n  model.py %s\n  hf       %s" % (out.name, ids_ref, ids_tok))
    back = tok.decode(ids_tok[0], skip_special_tokens=True)
    if back != seq:
        sys.exit("decode mismatch for %s: %r" % (out.name, back))
    with torch.no_grad():
        want = reference(ids_ref)[0]
        got = hf(input_ids=ids_ref, output_attentions=True).logits
        att_want = reference(ids_ref)[2][3][0, 2]
        att_got = hf(input_ids=ids_ref, output_attentions=True).attentions[3][0, 2]
    d_logits = (want - got).abs().max().item()
    d_att = (att_want - att_got).abs().max().item()
    extra = ""
    if causal:
        torch.manual_seed(0)
        gen = hf.generate(torch.tensor([[VOCAB.index("<memb>")]]), do_sample=True, temperature=1.0,
                          max_new_tokens=40, eos_token_id=2, pad_token_id=0)
        extra = "  generate() -> %s…" % tok.decode(gen[0], skip_special_tokens=True)[:28]
    ok = d_logits < 1e-5 and d_att < 1e-6
    print("  %-26s logits %.2e  attention %.2e  %s%s"
          % (out.name, d_logits, d_att, "ok" if ok else "MISMATCH", extra))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mini-protein-lm", help="base name of the two folders")
    ap.add_argument("--hub-id", default=None, metavar="USER/NAME",
                    help="the Hugging Face id the weights will be uploaded to; without it the model "
                         "cards say they are not on the Hub and show how to load from a path")
    args = ap.parse_args()
    facts = json.loads((MINI / "deck" / "facts.json").read_text())
    good = True
    for causal, suffix in ((False, "mlm"), (True, "clm")):
        out = HERE / f"{args.name}-{suffix}"
        reference = write_repo(out, causal, facts, out.name, args.name, args.hub_id)
        good &= verify(out, causal, reference)
        print("  %-26s %s" % ("", ", ".join(sorted(p.name for p in out.iterdir()))))
    if not good:
        sys.exit("the exported model does not match model.py")
    print("both repositories verified against model.py")


if __name__ == "__main__":
    main()
