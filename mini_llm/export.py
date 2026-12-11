"""Turn the trained models into app/weights.js, and evaluate them on the course dataset.

    python export.py

* weights are rounded to 16-bit floats and written as base64 text
* a logistic-regression head is fitted on frozen embeddings (the idea of nb02), using
  6 000 labelled UniProt proteins, and tested on the 120 proteins of the course dataset
* the same recipe is run on three reference representations, for an honest comparison
* data/reference.json holds PyTorch outputs that check_parity.mjs compares with model.js
"""
import base64
import csv
import json
import pathlib

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import AMINO, MAX_LEN, MEMB, SPECIALS, VOCAB, MiniProteinLM, encode

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
ESM_ID, ESM_REV = "facebook/esm2_t6_8M_UR50D", "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"


def load(name, causal):
    model = MiniProteinLM(causal=causal)
    state = torch.load(DATA / f"{name}.pt", map_location="cpu")
    state = {k: v.half().float() for k, v in state.items()}  # what the browser will see
    model.load_state_dict(state)
    return model.eval(), state


def pack(state):
    return {k: {"shape": list(v.shape), "data": base64.b64encode(v.half().numpy().tobytes()).decode()}
            for k, v in state.items()}


def composition(seqs):
    return np.array([[s.count(a) / len(s) for a in AMINO] for s in seqs], dtype=np.float32)


def embed_all(model, seqs):
    return np.stack([model.embed(s).numpy() for s in seqs])


def esm_embeddings(seqs):
    try:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(ESM_ID, revision=ESM_REV)
        esm = AutoModel.from_pretrained(ESM_ID, revision=ESM_REV, add_pooling_layer=False).eval()
    except Exception as e:  # optional comparison: needs `transformers` and a download
        print("ESM-2 comparison skipped:", e)
        return None, None
    out = []
    with torch.inference_mode():
        for i in range(0, len(seqs), 16):
            batch = tok(seqs[i:i + 16], padding=True, return_tensors="pt")
            out.append(esm(**batch).last_hidden_state[:, 0].numpy())  # <cls> pooling, as in nb02
    return np.concatenate(out), sum(p.numel() for p in esm.parameters())


def fit_probe(x_fit, y_fit, x_val, y_val, x_test, y_test):
    """StandardScaler + logistic regression; C chosen on a validation set (as in nb02)."""
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=42))
        clf.fit(x_fit, y_fit)
        score = roc_auc_score(y_val, clf.predict_proba(x_val)[:, 1])
        if best is None or score > best[0]:
            best = (score, C, clf)
    val_auc, C, clf = best
    prob = clf.predict_proba(x_test)[:, 1]
    pred = prob >= 0.5
    return clf, {"C": C, "val_auc": round(val_auc, 3), "test_accuracy": round(accuracy_score(y_test, pred), 3),
                 "test_balanced_accuracy": round(balanced_accuracy_score(y_test, pred), 3),
                 "test_auc": round(roc_auc_score(y_test, prob), 3), "n_fit": len(y_fit), "n_test": len(y_test)}


def labelled_sample(n_fit=3000, n_val=500):
    """Balanced sample of the pretraining corpus, with its UniProt location labels."""
    rows = [line.split("\t") for line in (DATA / "corpus.tsv").read_text().splitlines()]
    rng = np.random.default_rng(0)
    fit, val = [], []
    for label, y in (("cyto", 0), ("memb", 1)):
        seqs = [s for l, s in rows if l == label]
        pick = rng.permutation(len(seqs))[: n_fit + n_val]
        fit += [(seqs[i], y) for i in pick[:n_fit]]
        val += [(seqs[i], y) for i in pick[n_fit:]]
    return fit, val


def main():
    torch.manual_seed(0)
    encoder, enc_state = load("encoder", causal=False)
    decoder, dec_state = load("decoder", causal=True)
    proteins = list(csv.DictReader(open(HERE.parent / "cytoplasm_membrane_data" / "proteins.csv")))
    seqs = [p["sequence"] for p in proteins]
    y = np.array([int(p["label"]) for p in proteins])

    # The head is fitted on labelled proteins from the pretraining corpus and tested on the
    # 120 course proteins, which were removed from that corpus (fetch_data.py).
    fit, val = labelled_sample()
    fit_seqs, y_fit = [s for s, _ in fit], np.array([l for _, l in fit])
    val_seqs, y_val = [s for s, _ in val], np.array([l for _, l in val])
    everything = fit_seqs + val_seqs + seqs
    a, b = len(fit_seqs), len(fit_seqs) + len(val_seqs)

    # ---- representations to compare --------------------------------------------------
    n_params = sum(p.numel() for p in encoder.parameters())
    reps = [("Amino-acid composition", composition(everything), 0),
            ("Mini encoder, untrained (random weights)", embed_all(MiniProteinLM(causal=False).eval(), everything), n_params),
            ("Mini encoder, pretrained (this app)", embed_all(encoder, everything), n_params)]
    esm, esm_params = esm_embeddings(everything)
    if esm is not None:
        reps.append(("ESM-2 8M (nb02)", esm, esm_params))
    metrics, probe, mini = [], None, None
    for name, x, n in reps:
        clf, m = fit_probe(x[:a], y_fit, x[a:b], y_val, x[b:], y)
        metrics.append({"representation": name, "parameters": n, "dim": int(x.shape[1]), **m})
        print(metrics[-1])
        if "this app" in name:
            probe, mini = clf, x[b:]

    # ---- maps for the app -------------------------------------------------------------
    pca = PCA(2, random_state=0).fit(mini)
    xy = pca.transform(mini)
    scaler, lr = probe.named_steps["standardscaler"], probe.named_steps["logisticregression"]
    prob = probe.predict_proba(mini)[:, 1]

    history = {n: json.loads((DATA / f"{n}_history.json").read_text()) for n in ("encoder", "decoder")}
    bundle = {
        "config": {"d": encoder.tok.weight.shape[1], "layers": len(encoder.blocks), "heads": encoder.blocks[0].heads,
                   "vocab": len(VOCAB), "maxLen": MAX_LEN,
                   "tokens": VOCAB, "nSpecial": len(SPECIALS), "parameters": n_params},
        "encoder": pack(enc_state),
        "decoder": pack(dec_state),
        "history": history,
        "probe": {"mean": scaler.mean_.round(5).tolist(), "scale": scaler.scale_.round(5).tolist(),
                  "coef": lr.coef_[0].round(5).tolist(), "intercept": round(float(lr.intercept_[0]), 5)},
        "metrics": metrics,
        "pca": {"mean": pca.mean_.round(5).tolist(), "components": pca.components_.round(5).tolist(),
                "explained": pca.explained_variance_ratio_.round(3).tolist()},
        "proteins": [{"acc": p["accession"], "name": p["name"], "desc": p["protein_name"], "label": int(p["label"]),
                      "split": p["split"], "seq": p["sequence"], "x": round(float(c[0]), 3), "y": round(float(c[1]), 3),
                      "prob": round(float(q), 4)} for p, c, q in zip(proteins, xy, prob)],
    }
    js = "/* generated by export.py - do not edit */\nglobalThis.MINI_LLM = " + json.dumps(bundle, separators=(",", ":")) + ";\n"
    (HERE / "app" / "weights.js").write_text(js)
    print(f"wrote app/weights.js ({len(js) / 1e6:.1f} MB)")

    # ---- reference outputs for the JavaScript parity check ------------------------------
    split = np.array([p["split"] for p in proteins])
    first = int(np.flatnonzero(split == "test")[0])
    seq = seqs[first]
    with torch.no_grad():
        e_logits, e_hidden, e_att = encoder(torch.tensor([encode(seq)]))
        d_logits, _, d_att = decoder(torch.tensor([encode(seq, MEMB)]))
    (DATA / "reference.json").write_text(json.dumps({
        "seq": seq,
        "encoder_logits": e_logits[0].flatten().tolist(),
        "encoder_hidden": e_hidden[0].flatten().tolist(),
        "encoder_att_l3_h2": e_att[3][0, 2].flatten().tolist(),
        "decoder_logits": d_logits[0].flatten().tolist(),
        "decoder_att_l0_h1": d_att[0][0, 1].flatten().tolist(),
        "embedding": mini[first].tolist(),
        "prob": float(prob[first]),
        "pca_xy": xy[first].tolist(),
    }))
    print("wrote data/reference.json")


if __name__ == "__main__":
    main()
