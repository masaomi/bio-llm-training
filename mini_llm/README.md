# Mini Protein LM — the course in one small model

A companion to the notebooks, for revising after the course. It is a protein
language model small enough that you can read all of its code, retrain it in
a coffee break, and run it by opening a web page.

**It is a teaching model.** It is roughly ten times smaller than the smallest
ESM-2 and was trained on about a thousand times fewer sequences. Use it to see
how the pieces work, not to analyse your data.

## Open the app

Open `app/index.html` in a browser (double-click it). That is all: no
installation, no server, no internet connection. The model runs inside the
page, in plain JavaScript, and nothing you paste leaves your computer.

| Tab | What you can see | Notebook |
|---|---|---|
| Tokens | the sequence turned into integers; the whole 26-token vocabulary | nb01 |
| Masked prediction | click a residue to hide it; what the model expects there | nb02 |
| Embeddings | which amino acids the model treats alike; the 120 course proteins as it sees them | nb02 |
| Attention | all 16 attention heads; encoder next to decoder | nb02 |
| Classify | cytoplasm or membrane, with the contribution of every residue | nb02, nb03 |
| Generate | new sequences steered by a control tag, scored by perplexity | nb04 |
| How it was made | training curves, model card, limits | – |

Every tab has a short "Try this" list of experiments and says where the topic
is in the slides and notebooks. Three tabs have a switch between the weights
after training and random weights, to see what training changed.

The sequence box at the top is shared by all tabs. Paste your own protein
(20 standard amino acids, up to 300 residues) or pick one of the 24 held-out
test proteins of `../cytoplasm_membrane_data`.

## What is in this folder

| File | Role |
|---|---|
| `model.py` | the whole architecture, about 100 lines of PyTorch |
| `fetch_data.py` | downloads the pretraining sequences from UniProt |
| `train.py` | pretraining: masked language modelling, or next-token with `--causal` |
| `export.py` | fits the classifier head, compares representations, writes `app/weights.js` |
| `check_parity.mjs` | checks that the JavaScript model gives the same numbers as PyTorch |
| `check_tags.mjs` | checks that the control tag steers the generator |
| `app/model.js` | the same forward pass as `model.py`, in JavaScript |
| `app/app.js`, `app/index.html` | the interface |
| `app/weights.js` | both trained models as text (16-bit floats, base64) |
| `deck/` | the slide deck on how this is built, and the narrated video |
| `hf/` | both models in Hugging Face repository format — local only, not uploaded |
| `index.html` | the landing page for the published copy |

Two models are trained from the same class. The **encoder** is trained to
recover hidden residues and is used for embeddings, attention and
classification. The **decoder** is trained to predict the next residue and is
used for generation. The only difference in the code is one line: the decoder's
attention mask hides everything to the right.

## Slides and a video

[`deck/deck.html`](deck/deck.html) is a slide deck on how the app is built and how each tab maps onto
the course: 11 main slides, a details page behind each claim, and an appendix. Press <kbd>↑</kbd> for
an index of every page, <kbd>→</kbd> to advance.

[`deck/video/mini_protein_lm.mp4`](deck/video/) is the same deck as an eight-minute narrated video
with subtitles. The narration text is in `deck/narration.md`; `deck/build_talk.py` captures the slide
animations frame by frame and assembles the video.

Every number in the deck is computed by `deck/facts.py` from the files in this folder — none is typed
in, so retraining the model changes the slides too. `deck/SOURCES.md` lists where each one comes from.
`deck/kit.py`, `viz.py`, `check.py`, `render.py` and `make_narration.py` are general-purpose tools
copied in from the author's own deck kit; they carry nothing specific to this project.

## The weights, in Hugging Face format

**Nothing has been uploaded to huggingface.co.** `hf/` holds both models in the Hub's repository
format — config, safetensors, tokenizer, model card, and the modeling code loaded through
`trust_remote_code` — so `from_pretrained` works from a path, not from a model id:

```bash
python hf/export_hf.py        # rebuilds both folders and checks them against model.py
```

```python
# from the mini_llm folder, or give the full path
from transformers import AutoTokenizer, AutoModelForMaskedLM

path = "hf/mini-protein-lm-mlm"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForMaskedLM.from_pretrained(path, trust_remote_code=True)
```

The `-clm` folder is the decoder and supports `model.generate()`; start the prompt with the
`<memb>` or `<cyto>` token to steer it.

To publish them one day: `hf auth login`, then
`python hf/export_hf.py --hub-id <user>/mini-protein-lm` so that the model cards name the real
repository, then `hf upload <user>/mini-protein-lm-mlm hf/mini-protein-lm-mlm .` for each.

## Train it yourself

```bash
cd mini_llm
python -m venv .venv && source .venv/bin/activate
pip install torch numpy scikit-learn        # add `transformers` for the ESM-2 comparison row
python fetch_data.py                        # ~60 000 sequences from UniProt
python train.py                             # encoder
python train.py --causal                    # decoder
python export.py                            # writes app/weights.js
node check_parity.mjs                       # optional: JavaScript vs PyTorch
```

Then reload `app/index.html`.

Things to try, in rising order of effort:

1. Train for fewer steps (`--steps 500`) and look at the Embeddings and Attention tabs again. What is already there, what is missing?
2. Change the width, the number of layers or heads in `model.py`, retrain, and watch every tab change.
3. Fine-tune the encoder on the cytoplasm/membrane task instead of freezing it (nb03), or add LoRA adapters to the `qkv` and `proj` layers (nb03b). Does it beat the frozen model on 24 test proteins? Can you tell?
4. Replace the control tags by something richer, for example the first digit of the EC number.

## Results on the course dataset

Measured on the weights shipped in `app/weights.js` (training logs, `export.py`, `check_tags.mjs`).

**Pretraining** (4 000 and 3 000 steps of 128 sequences, about 20 minutes for both on an Apple M-series laptop). Perplexity on 2 000 held-out sequences; 20 is a blind guess and 17.5 is what you get from amino-acid frequencies alone.

| Model | Task | Perplexity |
|---|---|---|
| encoder | recover hidden residues | 12.8 |
| decoder | predict the next residue | 10.4 |

**Cytoplasm or membrane**, logistic regression on frozen representations, fitted on 6 000 labelled UniProt proteins, tested on the 120 course proteins:

| Representation | Parameters | Accuracy | ROC AUC |
|---|---|---|---|
| amino-acid composition | – | 80.0 % | 0.84 |
| mini encoder, random weights | 0.84 M | 85.8 % | 0.91 |
| mini encoder, pretrained (the app) | 0.84 M | 90.0 % | 0.96 |
| ESM-2 8M, as used in nb02 | 7.4 M | 97.5 % | 0.97 |

One protein is 0.8 points of accuracy. All rows are somewhat optimistic for the reason given under "Data and licence". With the recipe of nb02 itself (72 training proteins, 24 test proteins) the mini encoder reaches 67 %, the same as amino-acid composition, against 83 % for ESM-2: with so few labelled examples the small model's embeddings are not good enough, which is why the app's head is fitted on more data.

**Control tags** (20 generated sequences per setting, temperature 1, judged by the classifier above): 16 of 20 called membrane with `<memb>`, 0 of 20 with `<cyto>`, 5 of 20 without a tag.

**JavaScript against PyTorch**: logits, embeddings, attention weights and classifier output agree to within 2 × 10⁻⁵ (`check_parity.mjs`). The Hugging Face export agrees with `model.py` to within 2 × 10⁻⁶ (`hf/export_hf.py`).

**Speed**: a 147-residue forward pass takes about 150 ms in the browser and 4 ms in PyTorch on a CPU; generation is 0.6 ms per residue. **No GPU is needed to use the app.** Training needs about 20 minutes on a laptop GPU, or 35 minutes on a CPU.

Not measured: anything about whether generated sequences fold or function; any browser other than Chrome on macOS.

## Data and licence

Pretraining sequences are reviewed UniProtKB entries (bacteria, 50–300
residues, subcellular location cytoplasm or membrane), retrieved with
`fetch_data.py`; UniProt is distributed under CC BY 4.0. The 120 proteins of
`../cytoplasm_membrane_data` were removed from the pretraining set by accession
and by exact sequence. Close relatives from other species were not removed, so
the test proteins are not "unseen" in a strict sense. The same caveat is stated
for ESM-2 in that dataset's README.
