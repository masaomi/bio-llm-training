# Rehearsal notes — Mini Protein LM

Not for publication. The narration in `narration.md` is the spoken version of the same thing;
this table is for presenting the deck live.

| # | Time | The one sentence to land | Do | Avoid |
|---|------|--------------------------|----|-------|
| 1 | 0:25 | "You can read all of it, train it in twenty minutes, and open it as a web page." | Say "companion", not "replacement". | Calling it a model "for" anything. |
| 2 | 0:40 | "The one step you cannot watch is the step that makes a language model." | Name the four models by notebook. | Implying the course hides something — it does not; pretraining is simply not watchable. |
| 3 | 0:35 | "Six tabs, six ideas, one set of weights." | Point at the arrow: the weights feed every tab. | Reading all six cards aloud. |
| 4 | 0:40 | "Encoder-only and decoder-only are one line apart." | Pause on the mask grids; let the triangle land. | Saying the two are "the same model" — same class, different training. |
| 5 | 0:35 | "Four commands, and you can run them again after changing anything." | Mention that the 120 course proteins are removed first. | Promising 20 minutes on any machine; it was an Apple laptop GPU. |
| 6 | 0:35 | "A readable port, checked number by number against PyTorch." | Say why not ONNX: readability is the point. | Claiming it is fast. It is not. |
| 7 | 0:40 | "Nobody gave this model a chemistry table." | Name the three groups you can see: I/L/V, F/Y/W, D/E. | Calling it a substitution matrix. |
| 8 | 0:35 | "Read it downwards: that is the argument for pretraining and for scale." | Read the orange caveat line out loud, not silently. | Presenting 90 % as a result. |
| 9 | 0:30 | "One token at the front. Nothing else changed." | Tie it to REXzyme's reaction prompt in nb04. | Suggesting the sequences are proteins. |
| 10 | 0:30 | "Being small is the feature. Being right is not the claim." | Say that each limit is also inside the app. | Apologising for the model; the limits are the teaching content. |
| 11 | 0:25 | "Open it, break it, retrain it." | Point at `facts.py`: the slides change when the model does. | Ending on the numbers instead of the invitation. |

Total ≈ 6½ minutes of speech, 8 minutes with pauses.

## Never say

- "accurate", "validated", "benchmark" — none of the numbers support those words.
- "better than ESM-2" in any form. Slide 8 says the opposite and is the honest version.
- "the model understands chemistry". It groups amino acids that occur in similar contexts.
- "unseen test set". Homologues are in every model's training data; slide 8 and D8 say so.

## Expected questions

**Participants (P)**

- **P1 "Can I use this on my own proteins?"** → No. Two classes, bacterial proteins, a toy model. The app says so on tab 5. Point at slide 10.
- **P2 "Why is the untrained model already at 86 %?"** → A random projection of a sequence still carries composition, and the linear head is fitted on 6,000 proteins. That row is in the deck precisely so the 90 % is not over-read. D8.
- **P3 "Could I train this on DNA instead?"** → Yes: `fetch_data.py` is one query and the tokenizer is 26 symbols. k-mer tokenization would be the interesting change — that is nb01's topic. A3.
- **P4 "How do I get the attention maps out as data?"** → `model.js` returns them; in Python, `model(ids)` returns `(logits, hidden, attentions)`. Same shapes as `output_attentions=True` in nb02.

**Lecturers (L)**

- **L1 "Does this contradict nb02's numbers?"** → No. With nb02's own 72 training proteins the mini encoder gets 67 %, the same as composition. That is in D8, with the reason: too few labels for a weak representation.
- **L2 "Where did the pretraining data come from, and is it clean?"** → UniProtKB, reviewed, bacteria, 50–300 aa, one query in `fetch_data.py`. The 120 course proteins are removed by accession and by exact sequence. Homologues are not removed, and the deck says so twice.
- **L3 "Can this go in the course repository?"** → That is a decision for the course owners. It is one folder, no new dependency for participants (the app needs only a browser), and 4.5 MB of weights. The training scripts need torch, numpy and scikit-learn.
- **L4 "Who checked it?"** → The author and Claude Code in one session, by re-running the scripts the numbers come from. `check_parity.mjs` and `check_tags.mjs` can be re-run by anyone. No independent review. D10 says this.

**The question everyone asks (G)**

- **G1 "How long does it take a student to get value out of it?"** → Opening the file: zero. The six "Try this" lists: about thirty minutes. Retraining: twenty minutes plus the download.

## If the live demo fails

Open `mini_llm/app/index.html` from the local disk — it needs nothing. If the browser is not available,
`mini_llm/docs/app_embeddings.png` and `app_attention.png` are screenshots of the same app; say so.
