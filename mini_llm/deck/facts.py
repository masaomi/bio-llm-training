"""Every number on the deck, computed from the files in mini_llm/ — none typed in by hand.

    python facts.py        # writes facts.json, read by make_deck.py
"""
import base64
import json
import pathlib
import subprocess

import numpy as np

HERE = pathlib.Path(__file__).parent
MINI = HERE.parent
AA_ORDER = "AVILMFYWSTNQKRHDEGPC"  # grouped by chemistry, same order as the app


def bundle():
    txt = (MINI / "app" / "weights.js").read_text()
    head = "globalThis.MINI_LLM ="
    return json.loads(txt[txt.index(head) + len(head):].strip().rstrip(";"))


def tensor(b, model, name):
    t = b[model][name]
    return np.frombuffer(base64.b64decode(t["data"]), dtype=np.float16).astype(np.float32).reshape(t["shape"])


def cosine(E):
    n = E / np.linalg.norm(E, axis=1, keepdims=True)
    return np.round(n @ n.T, 3).tolist()


GROUPS = [("hydrophobic", "AVILM"), ("aromatic", "FYW"), ("polar", "STNQ"),
          ("positive", "KRH"), ("negative", "DE"), ("special", "GPC")]


def group_structure(S):
    """Mean cosine similarity for pairs inside one chemical group, and for pairs across groups."""
    of = {a: gi for gi, (_, members) in enumerate(GROUPS) for a in members}
    inside, across = [], []
    for i, a in enumerate(AA_ORDER):
        for j, bb in enumerate(AA_ORDER):
            if j <= i:
                continue
            (inside if of[a] == of[bb] else across).append(S[i][j])
    return {"inside": round(float(np.mean(inside)), 3), "across": round(float(np.mean(across)), 3),
            "n_inside": len(inside), "n_across": len(across)}


def main():
    b = bundle()
    cfg = b["config"]
    aa_rows = [cfg["tokens"].index(a) for a in AA_ORDER]
    trained = tensor(b, "encoder", "tok.weight")[aa_rows]
    # the app's untrained model draws its embeddings the same way: normal, standard deviation 0.02
    random = np.random.default_rng(0).normal(0, 0.02, trained.shape).astype(np.float32)

    corpus = (MINI / "data" / "corpus.tsv").read_text().splitlines()
    parity = subprocess.run(["node", "check_parity.mjs"], cwd=MINI, capture_output=True, text=True).stdout
    worst = parity.strip().splitlines()[-1].split("(worst difference ")[1].rstrip(")")
    speed = [ln for ln in parity.splitlines() if "per token" in ln][0]

    facts = {
        "parameters": cfg["parameters"],
        "layers": cfg["layers"], "heads": cfg["heads"], "width": cfg["d"], "vocab": cfg["vocab"],
        "corpus_sequences": len(corpus),
        "corpus_residues": sum(len(ln.split("\t")[1]) for ln in corpus),
        "held_out": len(b["proteins"]),
        "train_sequences": b["history"]["encoder"]["train_sequences"],
        "steps": {k: b["history"][k]["steps"] for k in ("encoder", "decoder")},
        "batch": b["history"]["encoder"]["batch"],
        "minutes": round(sum(b["history"][k]["seconds"] for k in ("encoder", "decoder")) / 60),
        "unigram_ppl": round(b["history"]["encoder"]["unigram_ppl"], 1),
        "curves": {k: [(p["step"], round(p["val_ppl"], 2)) for p in b["history"][k]["history"]] for k in ("encoder", "decoder")},
        "weights_mb": round((MINI / "app" / "weights.js").stat().st_size / 1e6, 1),
        "model_py_lines": len((MINI / "model.py").read_text().splitlines()),
        "model_js_lines": len((MINI / "app" / "model.js").read_text().splitlines()),
        "parity_worst": worst,
        "parity_speed": speed.strip(),
        "metrics": b["metrics"],
        "aa_order": AA_ORDER,
        "sim_trained": cosine(trained),
        "sim_random": cosine(random),
        "groups": [g[0] for g in GROUPS],
        "group_members": {g[0]: g[1] for g in GROUPS},
        "structure": {"trained": group_structure(cosine(trained)), "random": group_structure(cosine(random))},
        "tags": json.loads((MINI / "data" / "tag_experiment.json").read_text()),
    }
    (HERE / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps({k: v for k, v in facts.items() if k not in ("sim_trained", "sim_random", "curves", "metrics", "tags")}, indent=1))
    print("metrics:", [(m["representation"], m["test_accuracy"], m["parameters"]) for m in facts["metrics"]])
    print("structure:", facts["structure"])
    print("tags:", [(t["tag"], t["temperature"], f"{t['membrane']}/{t['n']}", t["hydropathy"]) for t in facts["tags"]])


if __name__ == "__main__":
    main()
