# Sources — one row per number or claim on a slide

Not for publication. Every number in `deck.html` comes from `facts.json`, which `facts.py` computes from
the files below. No number is typed into `make_deck.py`. To re-check: `python facts.py` and compare.

| Slide | Number / claim | Where it comes from |
|-------|----------------|---------------------|
| 1, 3, 4, 7 | 0.84 M parameters, 4 layers, 4 heads, width 128, 26 tokens | `app/weights.js` → `config`, written by `export.py` from the checkpoint |
| 2 | the four models and their sizes | read out of the notebooks: `nb01` (`InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`, `zhihan1996/DNABERT-2-117M`), `nb02` (`facebook/esm2_t6_8M_UR50D`, revision `c731040f…`), `nb03`/`nb03b` (`zhihan1996/DNA_bert_6`), `nb04` (`AI4PD/REXzyme`, `checkpoint-90000`). Parameter counts are the model names' own (50 M, 8 M, 117 M); ESM-2's 7,409,081 is counted in `export.py` |
| 4 | 95 lines in `model.py` | counted by `facts.py` |
| 5 | 59,728 sequences, 11,882,582 residues | counted by `facts.py` from `data/corpus.tsv`, which `fetch_data.py` downloaded from UniProtKB on 11 Dec 2026 |
| 5 | 57,728 training sequences, 2,000 held out | `train.py` (`n_val = 2000`), recorded in `app/weights.js` → `history` |
| 5 | 120 course proteins removed first | `fetch_data.py`, by accession **and** by exact sequence, from `cytoplasm_membrane_data/proteins.csv` |
| 5 | 4,000 + 3,000 steps, batch 128 | `data/encoder_history.json`, `data/decoder_history.json` |
| 5 | ≈ 20 minutes each, laptop GPU | wall time in the training logs: encoder 1,180 s, decoder 987 s, Apple M5 Pro, `device = "mps"`. The two ran side by side; 36 minutes of GPU time in total (D5) |
| 5, 6, A4 | `app/weights.js` is 4.5 MB | file size, `facts.py` |
| 6 | 186 lines in `app/model.js` | counted by `facts.py` |
| 6 | worst difference 1.44 × 10⁻⁵ | `check_parity.mjs`, nine quantities, run by `facts.py` at build time |
| 6 | 147 residues → 146 ms forward, 0.59 ms per generated token | the same run of `check_parity.mjs`, Node on an Apple M5 Pro, single-threaded |
| 7 | the two 20 × 20 matrices | cosine similarity of `encoder.tok.weight` rows, decoded from `app/weights.js`; "before training" is one draw from the distribution the app's untrained model uses (normal, s.d. 0.02) — `facts.py`, `group_structure` |
| 7 | inside a group 0.003 → +0.114; across groups 0.004 → −0.024 | `facts.py`, 26 within-group pairs and 164 across-group pairs over the six chemical groups |
| 8 | 80.0 / 85.8 / 90.0 / 97.5 % and the AUC column | `export.py`: `StandardScaler` + logistic regression, C chosen on 1,000 validation proteins, fitted on 6,000 labelled UniProt proteins, tested on the 120 course proteins |
| 8 | "one protein is 0.8 points" | 1 / 120 |
| 8 | "relatives sit in every model's training data" | `cytoplasm_membrane_data/README.md` states this for ESM-2; `fetch_data.py` removes only exact matches |
| 8 | ESM-2 saw 65 M sequences | UniRef50, as given in the ESM-2 model card for `esm2_t6_8M_UR50D`. **Not** measured here |
| 9 | 16 / 20, 5 / 20, 0 / 20 and the hydrophobicity means | `check_tags.mjs` → `data/tag_experiment.json`, 20 sequences per setting, fixed seed, temperature 1 |
| 9 | Kyte–Doolittle scale | the table in `app/app.js` (`KD`), the same one nb02 uses |
| 10 | "ESM-2's smallest is 10 × larger" | 7,409,081 / 835,354 = 8.9 — written as "10 ×"; the exact ratio is in D8's table |
| 10 | "~1000 × more sequences" | 65 M / 59,728 = 1,088 |
| A2 | perplexity 26.71 → 12.77 and 27.68 → 10.36; 17.5 for frequencies alone | the two training histories in `app/weights.js`, measured on the 2,000 held-out sequences by `train.py` |

## Assets

- No images, icons or photographs from anywhere. Every figure is SVG drawn by `make_deck.py` and `viz.py`.
- Fonts: the system sans-serif and the system monospace. Nothing is downloaded.
- `kit.py`, `viz.py`, `check.py`, `render.py` come from the author's own `layered_visual_pitch_deck` kit
  (KairosChain_2026, not part of this repository's history). Decide before committing them here.

## What has no source row, and therefore no number

- How well the app teaches. Nobody has used it yet.
- Whether a generated sequence folds. Untested, and slide 10 says so.
- Browsers other than Chrome 160 on macOS.
