"""Layered deck: how the Mini Protein LM app is built, and how it maps onto the course.

    python facts.py && python make_deck.py && python check.py deck.html && python render.py deck.html

Main slides carry one claim and one figure, keywords only. Everything in prose lives on the
details pages (D*) and the appendix (A*). Every number comes from facts.json, which is computed
from the files in mini_llm/ — see facts.py.
"""
import json
import pathlib

import kit
from kit import hslide, page, vslide
from viz import (A, CYAN, GREY, LCYAN, LGREY, NAVY, ORANGE, WHITE, T, arrow_path, badge, block,
                 cloud, doc, flow, gear, laptop, pill, server)

F = json.loads((pathlib.Path(__file__).parent / "facts.json").read_text())
kit.FOOT_TITLE = "Mini Protein LM · companion to SIB Biological LLMs for Bioinformatics · Dec 2026"
REPO = "https://github.com/sib-swiss/bio-llm-training"
GH = REPO + "/blob/main"
MAIN_TOTAL = 11
AA = F["aa_order"]
SIM_MAX = max(F["sim_trained"][i][j] for i in range(20) for j in range(20) if i != j)
# the six chemical groups are contiguous blocks of AA_ORDER, so each is one box on the diagonal
BLOCKS, _at = [], 0
for _name in F["groups"]:
    _n = len(F["group_members"][_name])
    BLOCKS.append((_name, _at, _at + _n - 1))
    _at += _n


def pg(n):
    return f"{n} / {MAIN_TOTAL}"


def acc(key):
    return next(m for m in F["metrics"] if key in m["representation"])


def tag(name, temp=1):
    return next(t for t in F["tags"] if t["tag"] == name and t["temperature"] == temp)


# ---------------------------------------------------------------- drawing helpers
def card(x, y, w, h, title, lines, accent=NAVY, fill=WHITE, tag_text=None, cls="a-pop", d=0.0,
         tsize=19, lsize=15, lh=22):
    """A titled card. Text and its rect sit in one group, so check.py measures the overflow."""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{accent}" stroke-width="2.5"/>']
    ty = y + 34
    if tag_text:
        out.append(pill(x + w / 2, y + 22, min(w - 28, 13 + 8.4 * len(tag_text)), 24, tag_text, ORANGE, WHITE, 14))
        ty = y + 64
    out.append(T(x + w / 2, ty, title, tsize, accent, "middle", 800))
    for k, ln in enumerate(lines):
        mono = ln.startswith("`")
        out.append(T(x + w / 2, ty + 30 + k * lh, ln.strip("`"), lsize, GREY, "middle", 500,
                     extra='font-family="ui-monospace,Menlo,Consolas,monospace"' if mono else ""))
    return A("".join(out), cls, d)


def heat(x0, y0, M, cell=17, gap=1.6, maxv=None, cls="a-fade", d=0.0, boxes=True):
    """20 x 20 similarity matrix. Colour = navy opacity, one scale for both matrices."""
    maxv = maxv or SIM_MAX
    s = cell + gap
    out = []
    for i, a in enumerate(AA):
        out.append(T(x0 - 7, y0 + i * s + cell * 0.72, a, 11, GREY, "end", 700,
                     extra='font-family="ui-monospace,Menlo,Consolas,monospace"'))
        out.append(T(x0 + i * s + cell / 2, y0 - 7, a, 11, GREY, "middle", 700,
                     extra='font-family="ui-monospace,Menlo,Consolas,monospace"'))
        for j in range(20):
            x, y = x0 + j * s, y0 + i * s
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell}" height="{cell}" rx="2" fill="#fff" stroke="#e1e6ec" stroke-width=".6"/>')
            if i == j:
                out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell}" height="{cell}" rx="2" fill="#eef1f4"/>')
                continue
            o = max(0.0, min(1.0, M[i][j] / maxv))
            if o > 0.04:
                out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell}" height="{cell}" rx="2" fill="{NAVY}" fill-opacity="{o:.2f}"/>')
    if boxes:
        for _, lo, hi in BLOCKS:
            if hi == lo:
                continue
            out.append(f'<rect x="{x0 + lo * s - 2:.1f}" y="{y0 + lo * s - 2:.1f}" width="{(hi - lo + 1) * s + 1:.1f}" '
                       f'height="{(hi - lo + 1) * s + 1:.1f}" rx="4" fill="none" stroke="{ORANGE}" stroke-width="2.5"/>')
    return A("".join(out), cls, d)


def mask_grid(x0, y0, n=11, cell=21, gap=2, causal=False, cls="a-pop", d=0.0):
    """The attention mask as a grid. The full square appears, then the decoder's upper half is covered."""
    s = cell + gap
    keep, cover = [], []
    for i in range(n):
        for j in range(n):
            x, y = x0 + j * s, y0 + i * s
            keep.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="3" fill="{NAVY}" fill-opacity=".82"/>')
            if causal and j > i:
                cover.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="3" fill="#f5f7fa" fill-opacity=".88"/>')
    out = A("".join(keep), cls, d)
    if cover:
        out += A("".join(cover), "a-fade", d + 0.9)
    return out


def bar_row(y, label, sub, value, vmax, h=42, x0=352, w=790, color=NAVY, d=0.0, note=None):
    ln = w * value / vmax
    return (T(x0 - 18, y + 1, label, 19, NAVY, "end", 800)
            + T(x0 - 18, y + 23, sub, 14, GREY, "end", 500)
            + A(f'<rect x="{x0}" y="{y - 26}" width="{ln:.0f}" height="{h}" rx="5" fill="{color}"/>', "a-grow", d)
            + A(T(x0 + ln + 14, y + 4, f"{value:.1f} %", 24, NAVY, "start", 800)
                + (pill(x0 + ln + 160, y - 3, 96, 26, note, "#fff", ORANGE, 14, ORANGE) if note else ""), "a-fade", d + 0.5))


def dots(x0, y, n, filled, step=40, r=13, d=0.0):
    out = []
    for k in range(n):
        f = k < filled
        out.append(A(f'<circle cx="{x0 + k * step}" cy="{y}" r="{r}" fill="{ORANGE if f else "#fff"}" '
                     f'stroke="{ORANGE if f else LGREY}" stroke-width="2.5"/>', "a-pop", d + 0.035 * k))
    return "".join(out)


def mono(x, y, s, size=17, color=NAVY, anchor="start", weight=600):
    return T(x, y, s, size, color, anchor, weight, extra='font-family="ui-monospace,Menlo,Consolas,monospace"')


def link(url, inner):
    return f'<a href="{url}" target="_blank" rel="noopener">{inner}</a>'


# ---------------------------------------------------------------- 1 cover
def cover():
    b = [A(cloud(170, 110, 1.15, LCYAN, "#0a2d4d") + T(170, 185, "UniProt", 19, LCYAN), "a-fade", 0.1),
         arrow_path("M250 110 H370", LCYAN, 3, cls="a-draw", delay=0.5),
         A(gear(430, 110, 38, LCYAN, "#0a2d4d") + T(430, 185, "train", 19, LCYAN), "a-pop", 0.8),
         arrow_path("M490 110 H610", LCYAN, 3, cls="a-draw", delay=1.1),
         A(f'<rect x="618" y="62" width="104" height="96" rx="12" fill="#0a2d4d" stroke="{ORANGE}" stroke-width="3"/>'
           + T(670, 100, "0.84 M", 20, "#fff", "middle", 800) + T(670, 126, "parameters", 15, LCYAN)
           + T(670, 185, "one model", 19, ORANGE, "middle", 800), "a-pop", 1.4),
         arrow_path("M732 110 H852", LCYAN, 3, cls="a-draw", delay=1.8),
         A(laptop(930, 105, 1.15, LCYAN) + T(930, 185, "your browser", 19, LCYAN), "a-pop", 2.1),
         A(T(1075, 95, "no install", 17, "#c3ccd6", "start", 600) + T(1075, 121, "no server", 17, "#c3ccd6", "start", 600)
           + T(1075, 147, "no network", 17, "#c3ccd6", "start", 600), "a-fade", 2.5),
         A(f'<rect x="150" y="248" width="980" height="92" rx="12" fill="rgba(255,255,255,.06)" stroke="rgba(255,255,255,.25)" stroke-width="1.5"/>'
           + T(640, 284, "tokens · masked prediction · embeddings · attention · classification · generation",
               21, "#c3ccd6", "middle", 600)
           + T(640, 318, "six tabs · six ideas of the course · one set of weights", 19, LCYAN, "middle", 700), "a-fade", 2.9)]
    return (f'<section class="slide s-title" data-key="m1"><div class="mh">'
            f'<h1>Mini Protein LM<span class="h1d">the whole course, in one model you can open</span></h1>'
            f'<p class="sub">A self-study companion to <b style="color:#fff">Biological LLMs for Bioinformatics</b> · SIB · December 2026</p></div>'
            f'{kit.svg("".join(b), 390)}'
            f'<div class="foot"><span class="ft">{kit.FOOT_TITLE}</span><span class="pg">{pg(1)}</span></div></section>')


# ---------------------------------------------------------------- 2 the course's models
def m2():
    models = [("nb01", "Tokenization", ["Nucleotide", "Transformer v2", "`50 M · DNA`"]),
              ("nb02", "Embeddings", ["ESM-2", "`8 M · protein`", "attention"]),
              ("nb03", "Fine-tuning", ["DNABERT", "`117 M · 6-mer`", "+ LoRA"]),
              ("nb04", "Generation", ["REXzyme", "`encoder-decoder`", "reaction → enzyme"])]
    b = [A(cloud(596, 60, 1.3, GREY, "#fff")
           + T(700, 54, "pretrained elsewhere", 21, NAVY, "start", 800)
           + T(700, 80, "months ago, on a cluster, on data you cannot open", 16, GREY, "start", 500), "a-fade", 0.0)]
    for k, (nb, title, lines) in enumerate(models):
        x = 60 + k * 305
        b.append(arrow_path(f"M{596 - (1.5 - k) * 10} 104 C{596 - (1.5 - k) * 10} 150 {x + 122} 140 {x + 122} 184",
                            LGREY, 2.5, cls="a-draw", delay=0.3 + 0.1 * k))
        b.append(card(x, 192, 245, 186, title, lines, NAVY, WHITE, nb, "a-pop", 0.5 + 0.12 * k))
    b.append(A(pill(640, 440, 560, 46, "you download the weights · you never see them made", NAVY, WHITE, 19), "a-fade", 1.2))
    b.append(A(T(640, 518, "The lecture opens these models.", 21, GREY, "middle", 600)
               + T(640, 548, "It cannot show them being built.", 21, NAVY, "middle", 700), "a-fade", 1.6))
    return vslide("m2", "Four notebooks, four pretrained models — none of them yours", "".join(b), pg(2), detail="d2")


# ---------------------------------------------------------------- 3 what the app is
def m3():
    tabs = [("1", "Tokens", "letters → integers", "nb01"), ("2", "Masked prediction", "M K ? V → ?", "nb02"),
            ("3", "Embeddings", "20 vectors · 120 proteins", "nb02"), ("4", "Attention", "4 layers × 4 heads", "nb02"),
            ("5", "Classify", "frozen + linear head", "nb02 · nb03"), ("6", "Generate", "⟨memb⟩ → MKKIALLL…", "nb04")]
    b = [A(f'<rect x="60" y="104" width="330" height="326" rx="14" fill="#fff" stroke="{ORANGE}" stroke-width="3"/>'
           + T(225, 156, "one model", 26, NAVY, "middle", 800)
           + T(225, 190, "you trained yourself", 17, GREY), "a-pop", 0.0)]
    for k in range(4):  # a small transformer stack inside the box
        b.append(A(f'<rect x="130" y="{222 + k * 40}" width="190" height="32" rx="6" fill="#e6f4fa" stroke="{CYAN}" stroke-width="2"/>'
                   + T(225, 244 + k * 40, f"layer {4 - k}", 14, NAVY), "a-left", 0.3 + 0.08 * k))
    b.append(A(T(225, 408, "0.84 M parameters · 26 tokens", 15, GREY, "middle", 700), "a-fade", 0.7))
    b.append(arrow_path("M400 266 H480", NAVY, 3.5, cls="a-draw", delay=0.8))
    for k, (n, name, kw, nb) in enumerate(tabs):
        x, y = 500 + (k % 3) * 250, 96 + (k // 3) * 178
        b.append(A(f'<rect x="{x}" y="{y}" width="228" height="162" rx="9" fill="#fff" stroke="{NAVY}" stroke-width="2"/>'
                   + f'<circle cx="{x + 28}" cy="{y + 32}" r="15" fill="{NAVY}"/>' + T(x + 28, y + 38, n, 16, WHITE)
                   + T(x + 54, y + 38, name, 18, NAVY, "start", 800)
                   + T(x + 114, y + 86, kw, 14, GREY, "middle", 500)
                   + pill(x + 114, y + 128, 112, 26, nb, "#fff", ORANGE, 14, ORANGE), "a-pop", 1.0 + 0.1 * k))
    b.append(A(T(640, 510, "The weights behind every one of these tabs were made by the four commands on the next slides.",
                 21, GREY, "middle", 600)
               + T(640, 552, "Each tab also carries three experiments to try, and the slide and notebook it comes from.",
                   19, NAVY, "middle", 600), "a-fade", 1.8))
    return vslide("m3", "The app: the same six ideas, on a model you made", "".join(b), pg(3), detail="d3")


# ---------------------------------------------------------------- 4 architecture
def m4():
    b = [A(f'<rect x="455" y="14" width="370" height="62" rx="10" fill="#fff" stroke="{NAVY}" stroke-width="2.5"/>'
           + mono(640, 42, "class MiniProteinLM", 19, NAVY, "middle", 700)
           + T(640, 64, f"{F['model_py_lines']} lines · 4 layers · 4 heads · width 128", 14, GREY), "a-pop", 0.0),
         arrow_path("M560 80 C560 120 330 110 330 150", NAVY, 3, cls="a-draw", delay=0.4),
         arrow_path("M720 80 C720 120 950 110 950 150", ORANGE, 3, cls="a-draw", delay=0.4)]
    for side, (cx, causal, name, sub, col, dly) in enumerate(
            [(330, False, "encoder", "every residue sees all", NAVY, 0.8), (950, True, "decoder", "only what is on its left", ORANGE, 0.8)]):
        b.append(A(T(cx, 178, name, 28, col, "middle", 800) + T(cx, 204, sub, 17, GREY), "a-fade", dly))
        b.append(mask_grid(cx - 126, 222, 11, 21, 2, causal, "a-pop", dly + 0.2))
        b.append(A(T(cx, 492, "trained to " + ("recover hidden residues" if not causal else "predict the next residue"),
                     18, col, "middle", 700)
                   + mono(cx, 520, "M K ? V L  →  ?" if not causal else "⟨memb⟩ M K  →  V", 18, GREY, "middle"), "a-fade", dly + 1.2))
    b.append(A(T(640, 250, "the only", 16, GREY) + T(640, 270, "difference", 16, GREY), "a-fade", 1.9))
    b.append(A(f'<rect x="498" y="292" width="284" height="46" rx="23" fill="#fdf0e6" stroke="{ORANGE}" stroke-width="2.5"/>'
               + mono(640, 322, "mask += triu(1) · −∞", 19, ORANGE, "middle", 700), "a-stamp", 2.1))
    b.append(A(T(640, 380, "one line", 20, ORANGE, "middle", 800), "a-fade", 2.4))
    return vslide("m4", "One class. Two models. One line of code apart.", "".join(b), pg(4), detail="d4")


# ---------------------------------------------------------------- 5 the pipeline
def m5():
    steps = [("fetch_data.py", cloud(0, 0, 1.0, NAVY, "#fff"),
              [f"{F['corpus_sequences']:,} sequences", f"{F['corpus_residues'] / 1e6:.1f} M residues",
               f"{F['held_out']} course proteins", "removed first"]),
             ("train.py", gear(0, 0, 32, NAVY, "#fff"),
              [f"{F['steps']['encoder']:,} + {F['steps']['decoder']:,} steps", f"batch {F['batch']}",
               "≈ 20 min each", "laptop GPU"]),
             ("export.py", doc(0, 0, 1.0, NAVY),
              ["float16 → base64", f"weights.js · {F['weights_mb']} MB", "+ logistic head", "+ the 120 proteins"]),
             ("app/index.html", laptop(0, 0, 1.0, NAVY),
              ["double-click", "no install", "no server", "no network"])]
    b = []
    for k, (name, icon, lines) in enumerate(steps):
        x = 58 + k * 300
        b.append(A(f'<g transform="translate({x + 122},92)">{icon}</g>', "a-pop", 0.1 + 0.15 * k))
        b.append(card(x, 150, 244, 196, name, lines, NAVY, WHITE, None, "a-up", 0.3 + 0.15 * k, 19, 15, 24))
        if k:
            b.append(arrow_path(f"M{x - 52} 248 H{x - 8}", NAVY, 3, cls="a-draw", delay=0.25 + 0.15 * k))
            b.append(flow(f"M{x - 52} 248 H{x - 8}", ORANGE, 2, 1.6, 5, 1.0))
    b.append(A(pill(640, 408, 760, 44, "python fetch_data.py · python train.py · python train.py --causal · python export.py",
                    "#fff", NAVY, 17, NAVY), "a-fade", 1.3))
    b.append(A(T(640, 486, "Change the width or the number of layers in model.py,", 21, GREY, "middle", 600)
               + T(640, 514, "run the four commands again, and every tab of the app changes.", 21, GREY, "middle", 600), "a-fade", 1.7))
    return vslide("m5", "Four commands: UniProt → your own weights → a web page", "".join(b), pg(5), detail="d5")


# ---------------------------------------------------------------- 6 inference in the browser
def m6():
    ops = ["LayerNorm", "Q · Kᵀ / √d", "softmax", "· V", "feed-forward"]
    b = [card(52, 120, 215, 150, "app/weights.js", [f"`{F['weights_mb']} MB of text`", "float16 → base64", "no binary file"],
              NAVY, WHITE, None, "a-left", 0.0),
         arrow_path("M278 195 H330", NAVY, 3, cls="a-draw", delay=0.4),
         card(342, 120, 200, 150, "Float32Array", ["decoded once", "in the page", "`atob() + loops`"],
              NAVY, WHITE, None, "a-pop", 0.6)]
    for k, op in enumerate(ops):
        b.append(A(f'<rect x="608" y="{104 + k * 56}" width="268" height="44" rx="7" fill="#e6f4fa" stroke="{CYAN}" stroke-width="2"/>'
                   + mono(742, 132 + k * 56, op, 17, NAVY, "middle"), "a-right", 0.9 + 0.12 * k))
    b.append(A(f'<rect x="590" y="86" width="304" height="302" rx="12" fill="none" stroke="{NAVY}" stroke-width="2.5" stroke-dasharray="7 5"/>'
               + T(742, 414, f"app/model.js · {F['model_js_lines']} lines", 17, NAVY, "middle", 800)
               + T(742, 438, f"a port of model.py ({F['model_py_lines']} lines)", 15, GREY), "a-fade", 1.6))
    b.append(arrow_path("M900 237 H960", NAVY, 3, cls="a-draw", delay=1.7))
    b.append(card(972, 120, 232, 150, "what you see", ["logits", "embeddings", "attention weights"],
                  NAVY, WHITE, None, "a-pop", 1.9))
    b.append(A(badge(120, 420, 34, "ok") + T(168, 414, "PyTorch vs JavaScript", 19, NAVY, "start", 800)
               + mono(168, 442, f"worst difference {F['parity_worst']}", 16, GREY), "a-stamp", 2.2))
    b.append(A(T(640, 520, F["parity_speed"].replace("147 residues:", "147 residues →"), 20, GREY, "middle", 600), "a-fade", 2.5))
    return vslide("m6", "The forward pass runs in the page — and it is readable", "".join(b), pg(6), detail="d6")


# ---------------------------------------------------------------- 7 pretraining made visible
def m7():
    st, rn = F["structure"]["trained"], F["structure"]["random"]
    b = [A(T(338, 44, "before training", 22, GREY, "middle", 800) + T(338, 68, "random weights", 15, GREY), "a-fade", 0.0),
         heat(150, 92, F["sim_random"], 17, 1.6, cls="a-fade", d=0.2),
         A(T(928, 44, "after training", 22, NAVY, "middle", 800) + T(928, 68, "0.84 M parameters · 20 minutes", 15, GREY), "a-fade", 0.8),
         heat(740, 92, F["sim_trained"], 17, 1.6, cls="a-fade", d=1.0),
         A(T(640, 300, "same", 15, ORANGE, "middle", 800) + T(640, 320, "boxes", 15, ORANGE, "middle", 800), "a-fade", 1.6)]
    rows = [("inside a chemical group", rn["inside"], st["inside"], f"{rn['n_inside']} pairs"),
            ("across groups", rn["across"], st["across"], f"{rn['n_across']} pairs")]
    for k, (name, before, after, n) in enumerate(rows):
        y = 512 + k * 42
        b.append(A(T(430, y, name, 19, NAVY, "end", 700) + T(430, y + 20, n, 13, GREY, "end", 500)
                   + mono(500, y, f"{before:+.3f}", 20, GREY, "middle")
                   + arrow_path(f"M560 {y - 6} H640", LGREY, 2.5, head=True)
                   + mono(716, y, f"{after:+.3f}", 22, ORANGE if k == 0 else GREY, "middle", 800), "a-fade", 1.9 + 0.2 * k))
    b.append(A(T(800, 512, "mean similarity of the", 15, GREY, "start", 500)
               + T(800, 532, "input vectors the model", 15, GREY, "start", 500)
               + T(800, 552, "learned — nobody gave it", 15, GREY, "start", 500)
               + T(800, 572, "a chemistry table", 15, GREY, "start", 500), "a-fade", 2.3))
    return vslide("m7", "Switch training off, and the chemistry disappears", "".join(b), pg(7), detail="d7")


# ---------------------------------------------------------------- 8 scale
def m8():
    rows = [("Amino-acid composition", "20 numbers · no model", acc("composition"), GREY, None),
            ("Mini encoder, untrained", "0.84 M · random weights", acc("untrained"), LGREY, None),
            ("Mini encoder, pretrained", "0.84 M · 20 minutes", acc("this app"), ORANGE, "this app"),
            ("ESM-2 8M", "7.4 M · 65 M sequences", acc("ESM-2"), NAVY, "nb02")]
    b = []
    for k, (name, sub, m, col, note) in enumerate(rows):
        b.append(bar_row(128 + k * 96, name, sub, m["test_accuracy"] * 100, 100, 42, 352, 720, col, 0.3 + 0.25 * k, note))
    b.append(A(f'<line x1="712" y1="84" x2="712" y2="476" stroke="{LGREY}" stroke-width="2" stroke-dasharray="6 5"/>'
               + T(712, 72, "coin flip", 15, GREY), "a-fade", 1.5))
    b.append(A(T(640, 524, "Same task, same linear head, same 120 test proteins — only the representation changes.",
                 21, GREY, "middle", 600)
               + T(640, 556, "120 proteins: one protein is 0.8 points.  Relatives sit in every model's training data.",
                   17, ORANGE, "middle", 600), "a-fade", 1.9))
    return vslide("m8", "More pretraining, more signal — read the ladder downwards", "".join(b), pg(8), detail="d8")


# ---------------------------------------------------------------- 9 steering
def m9():
    rows = [("⟨memb⟩", tag("<memb>"), ORANGE), ("no tag", tag("<cls>"), GREY), ("⟨cyto⟩", tag("<cyto>"), NAVY)]
    b = []
    for k, (name, t, col) in enumerate(rows):
        y = 150 + k * 130
        b.append(A(f'<rect x="56" y="{y - 28}" width="180" height="56" rx="28" fill="#fff" stroke="{col}" stroke-width="2.5"/>'
                   + mono(146, y + 7, name, 21, col, "middle", 700), "a-left", 0.1 + 0.15 * k))
        b.append(dots(286, y, 20, t["membrane"], 39, 13, 0.4 + 0.3 * k))
        b.append(A(T(1146, y + 1, f"{t['membrane']} / {t['n']}", 26, NAVY, "middle", 800)
                   + T(1146, y + 26, f"hydrophobicity {t['hydropathy']:+.2f}".replace("-", "−"), 14, GREY, "middle", 500),
                   "a-fade", 1.2 + 0.3 * k))
    b.append(A(T(1146, 72, "classifier of tab 5", 15, GREY, "middle", 600)
               + T(1146, 92, "says membrane", 15, GREY, "middle", 600), "a-fade", 0.1))
    b.append(A(T(640, 506, "One token in front of the sequence.  Nothing else changes.", 22, NAVY, "middle", 700), "a-fade", 2.2))
    b.append(A(T(640, 544, "20 sequences per setting · temperature 1 · a filled dot is one sequence", 17, GREY, "middle", 500)
               + T(640, 572, "Hydrophobicity is Kyte–Doolittle, averaged over the sequence — the classifier never sees it.",
                   17, GREY, "middle", 500), "a-fade", 2.5))
    return vslide("m9", "One tag at the front changes what the model writes", "".join(b), pg(9), detail="d9")


# ---------------------------------------------------------------- 10 limits
def m10():
    lim = [("Not a research model", ["ESM-2's smallest is", "10 × larger and saw", "~1000 × more sequences"]),
           ("Not an unseen test", ["relatives of the 120", "proteins sit in every", "model's training data"]),
           ("Not designed proteins", ["generated sequences are", "untested samples — nb04", "lists the real checks"])]
    b = []
    for k, (title, lines) in enumerate(lim):
        b.append(card(60 + k * 395, 44, 365, 172, title, lines, ORANGE, "#fdf0e6", None, "a-pop", 0.2 + 0.15 * k, 21, 16, 26))
    b.append(A(f'<rect x="60" y="252" width="1160" height="188" rx="12" fill="#fff" stroke="{NAVY}" stroke-width="3"/>'
               + T(640, 296, "What it is for", 24, NAVY, "middle", 800)
               + T(640, 338, "Seeing the mechanism:  the tokenizer, the mask, the embedding, the head you can read,", 20, GREY, "middle", 600)
               + T(640, 368, "the training run you started yourself, and the numbers that change when you change it.", 20, GREY, "middle", 600)
               + T(640, 414, "Every limit above is printed on the page it applies to, not only in these slides.", 18, ORANGE, "middle", 700), "a-up", 0.9))
    b.append(A(T(640, 502, "For real work: use ESM-2, the Nucleotide Transformer or REXzyme — the models of the course.",
                 22, NAVY, "middle", 700), "a-fade", 1.5)
              + A(T(640, 548, "Being small is the feature.  Being right is not the claim.", 20, GREY, "middle", 600), "a-fade", 1.9))
    return vslide("m10", "A teaching model — and the slide says so, not only the notes", "".join(b), pg(10), detail="d10")


# ---------------------------------------------------------------- 11 closing
def m11():
    cmds = ["python fetch_data.py", "python train.py", "python train.py --causal", "python export.py"]
    b = [A(T(640, 48, "mini_llm/", 26, NAVY, "middle", 800)
           + T(640, 76, "one folder in the course repository", 16, GREY), "a-fade", 0.0)]
    for k, c in enumerate(cmds):
        b.append(A(f'<rect x="{96 + k * 275}" y="104" width="252" height="52" rx="8" fill="#fff" stroke="{NAVY}" stroke-width="2"/>'
                   + mono(222 + k * 275, 136, c, 15, NAVY, "middle"), "a-pop", 0.2 + 0.12 * k))
    b.append(A(T(640, 196, "then open  app/index.html", 24, ORANGE, "middle", 800), "a-fade", 0.8))
    refs = [("slides 01–04", f"{REPO}/tree/main/slides"), ("notebooks nb01–nb04", f"{REPO}/tree/main/notebooks"),
            ("the course repository", REPO)]
    for k, (name, url) in enumerate(refs):
        x = 112 + k * 360
        b.append(link(url, A(f'<rect x="{x}" y="250" width="336" height="58" rx="8" fill="#e6f4fa" stroke="{CYAN}" stroke-width="2"/>'
                             + T(x + 168, 285, name, 19, NAVY, "middle", 700), "a-pop", 1.0 + 0.1 * k)))
    b.append(A(T(640, 348, "github.com/sib-swiss/bio-llm-training · CC BY 4.0", 17, GREY, "middle", 600), "a-fade", 1.5))
    b.append(A(f'<rect x="200" y="400" width="880" height="96" rx="12" fill="#fff" stroke="{NAVY}" stroke-width="2.5"/>'
               + T(640, 440, "Every number in this deck was computed from the files in that folder", 21, NAVY, "middle", 700)
               + mono(640, 472, "python facts.py  →  facts.json  →  make_deck.py", 17, GREY, "middle"), "a-up", 1.8))
    b.append(A(T(640, 552, "Open it.   Break it.   Retrain it.", 26, ORANGE, "middle", 800), "a-fade", 2.2))
    return vslide("m11", "Where it lives, and how to run it yourself", "".join(b), pg(11), detail="a5")


# ---------------------------------------------------------------- details pages
def nb_link(name, path, text):
    return f'<a href="{GH}/{path}" target="_blank" rel="noopener"><b>{name}</b></a> {text}'


def d2():
    body = ('<table class="tbl"><tr><th>Notebook</th><th>Model on Hugging Face</th><th>Size</th><th>What the course does with it</th></tr>'
            '<tr><td><b>nb01</b> tokenization</td><td><code>InstaDeepAI/nucleotide-transformer-v2-50m-multi-species</code><br>'
            '<code>zhihan1996/DNABERT-2-117M</code> (exercise)</td><td>50 M<br>117 M</td>'
            '<td>loads the tokenizer only; compares k-mer and learned sub-word splitting of DNA</td></tr>'
            '<tr><td><b>nb02</b> embeddings, attention</td><td><code>facebook/esm2_t6_8M_UR50D</code><br>'
            '<small>revision <code>c731040f…</code>, pinned</small></td><td>8 M</td>'
            '<td>masked prediction, residue and sequence embeddings, attention maps, a logistic head on 72 proteins</td></tr>'
            '<tr><td><b>nb03 / nb03b</b> fine-tuning</td><td><code>zhihan1996/DNA_bert_6</code></td><td>117 M</td>'
            '<td>promoter classification: full fine-tuning, then LoRA adapters; probing before and after</td></tr>'
            '<tr><td><b>nb04</b> generation</td><td><code>AI4PD/REXzyme</code> <small>checkpoint-90000</small></td><td>encoder–decoder</td>'
            '<td>reaction SMILES in, enzyme sequence out; scored by conditional perplexity</td></tr></table>'
            '<div class="two" style="margin-top:14px"><div class="box"><h3>Why this matters for the app</h3>'
            '<p>All four are <b>pretrained</b>. The course can open them — attention maps, embeddings, probing — but the '
            'pretraining itself happened on someone else\'s cluster, months ago, on data you cannot inspect. '
            'The one thing a participant cannot watch is the step that makes a language model a language model.</p></div>'
            '<div class="box o"><h3>What the app does not replace</h3><p>Nothing. ESM-2 still wins the task on slide 8, '
            'and REXzyme actually conditions on chemistry. The app is a second, smaller lens on the same ideas — '
            'useful because it is small, not because it is good.</p></div></div>')
    return hslide("d2", "Details · slide 2", "The four pretrained models of the course", body, "D2", back="m2")


def d3():
    rows = [("1 Tokens", "one token per amino acid; the 26-token vocabulary; paste DNA and see it mis-read",
             "slides 02", "02_tokenization_architectures", "nb01", "nb01_Intro_to_HuggingFace_and_tokenization"),
            ("2 Masked prediction", "hide any residue, see the 20 probabilities; compare with random weights",
             "slides 03", "03_embeddings_attention", "nb02", "nb02_embedding_and_attention"),
            ("3 Embeddings", "similarity of the 20 amino-acid vectors; PCA of 120 proteins",
             "slides 03", "03_embeddings_attention", "nb02", "nb02_embedding_and_attention"),
            ("4 Attention", "all 16 heads; encoder and decoder side by side; square-root colour scale",
             "slides 03", "03_embeddings_attention", "nb02", "nb02_embedding_and_attention"),
            ("5 Classify", "frozen embedding + logistic head; per-residue contributions next to hydrophobicity",
             "slides 04", "04_fine_tuning", "nb03", "nb03_fine_tuning"),
            ("6 Generate", "control tag, temperature, perplexity, then the classifier of tab 5",
             "slides 04", "04_fine_tuning", "nb04", "nb04_rexzyme_enzyme_generation")]
    tr = "".join(f'<tr><td><b>{a}</b></td><td>{b}</td>'
                 f'<td><a href="{GH}/slides/{d}.md" target="_blank">{c}</a> · '
                 f'<a href="{GH}/slides/{d}_notes.md" target="_blank">notes</a></td>'
                 f'<td><a href="{GH}/notebooks/{f}.ipynb" target="_blank">{e}</a></td></tr>'
                 for a, b, c, d, e, f in rows)
    body = (f'<table class="tbl"><tr><th>Tab</th><th>What you can do there</th><th>Slides</th><th>Notebook</th></tr>{tr}</table>'
            '<p class="note">Each tab also carries a short <b>Try this</b> list — three experiments and the place in the '
            'course where the topic is taught. The deck does not repeat them; the app is the place for them.</p>')
    return hslide("d3", "Details · slide 3", "Six tabs, and where each one comes from", body, "D3", back="m3")


def d4():
    body = ('<div class="two"><div class="box c"><h3>Encoder — masked language modelling</h3>'
            '<ul><li>15 % of residues are chosen; 80 % become <code>&lt;mask&gt;</code>, 10 % a random amino acid, 10 % stay.</li>'
            '<li>The loss is the cross-entropy on the chosen positions only.</li>'
            '<li>Used by tabs 2–5: embeddings, attention, classification.</li>'
            '<li>The recipe and the family (BERT, ESM-2) are the ones in slides 02.</li></ul></div>'
            '<div class="box o"><h3>Decoder — next-token prediction</h3>'
            '<ul><li>Every position predicts the next token; padding is ignored.</li>'
            '<li>The first token is a control tag: <code>&lt;cyto&gt;</code>, <code>&lt;memb&gt;</code>, or '
            '<code>&lt;cls&gt;</code> 10 % of the time, so the model also learns to write without one.</li>'
            '<li>Used by tab 6, and by the decoder view of tab 4.</li></ul></div></div>'
            f'<p class="note" style="margin-top:14px"><b>The shared code.</b> <code>model.py</code> is {F["model_py_lines"]} lines: '
            'a token and a position embedding, four blocks of (LayerNorm → self-attention → LayerNorm → feed-forward), '
            'a final LayerNorm, and an output layer that reuses the token embedding matrix. '
            'The only branch on <code>causal</code> is the attention mask.</p>'
            '<p class="note"><b>Generation keeps a cache.</b> <code>startGeneration()</code> / <code>step()</code> in '
            '<code>app/model.js</code> store the keys and values of earlier tokens, so each new residue costs one position '
            'instead of a whole forward pass. <code>check_parity.mjs</code> checks the cached path against the full one.</p>')
    return hslide("d4", "Details · slide 4", "One class, two training tasks", body, "D4", back="m4")


def d5():
    e, d = F["curves"]["encoder"], F["curves"]["decoder"]
    body = (f'<div class="two"><div class="box"><h3>The pretraining data</h3>'
            f'<ul><li>UniProtKB, reviewed, bacteria, 50–300 residues, annotated cytoplasm <i>or</i> membrane.</li>'
            f'<li><b>{F["corpus_sequences"]:,}</b> sequences, <b>{F["corpus_residues"]:,}</b> residues; '
            f'{F["train_sequences"]:,} for training, 2,000 held out.</li>'
            f'<li>The {F["held_out"]} proteins of <code>cytoplasm_membrane_data/</code> are removed by accession '
            f'<i>and</i> by exact sequence before training.</li>'
            f'<li>Homologues from other species are <b>not</b> removed — the same caveat that dataset\'s README states for ESM-2.</li></ul></div>'
            f'<div class="box"><h3>The two runs</h3><table class="tbl sm"><tr><th></th><th>steps</th>'
            f'<th>perplexity, start → end</th><th>wall time</th></tr>'
            f'<tr><td><b>encoder</b></td><td>{F["steps"]["encoder"]:,}</td><td>{e[0][1]} → <b>{e[-1][1]}</b></td><td>20 min</td></tr>'
            f'<tr><td><b>decoder</b></td><td>{F["steps"]["decoder"]:,}</td><td>{d[0][1]} → <b>{d[-1][1]}</b></td><td>16 min</td></tr></table>'
            f'<p class="note">Batch {F["batch"]}, AdamW, cosine schedule with 300 warm-up steps, on Apple MPS. '
            f'The two ran side by side, so about 20 minutes of waiting and {F["minutes"]} minutes of GPU time. '
            f'Perplexity is on the 2,000 held-out sequences; <b>{F["unigram_ppl"]}</b> is what amino-acid frequencies alone give you.</p></div></div>'
            f'<p class="note" style="margin-top:12px"><b>What <code>export.py</code> writes.</b> Both state dicts rounded to '
            f'float16 and base64-encoded, the configuration, the two training histories, the fitted logistic head with its '
            f'scaler, the PCA of the protein embeddings, the four comparison rows of slide 8, and the 120 proteins with their '
            f'coordinates — one file, <code>app/weights.js</code>, {F["weights_mb"]} MB.</p>')
    return hslide("d5", "Details · slide 5", "What the four commands actually do", body, "D5", back="m5")


def d6():
    body = ('<div class="two"><div class="box"><h3>Why plain JavaScript</h3>'
            '<ul><li><code>app/model.js</code> is a line-by-line port of <code>model.py</code>: the same five operations, '
            'written as loops over <code>Float32Array</code>.</li>'
            '<li>A reader who followed nb02 can find <code>softmax</code>, the attention matrix and the residual additions by eye.</li>'
            '<li>ONNX Runtime Web or transformers.js would be faster and completely opaque — the opposite of the point.</li>'
            '<li>No build step, no bundler, no network: <code>file://</code> is enough.</li></ul></div>'
            f'<div class="box c"><h3>Checked against PyTorch</h3>'
            f'<p><code>check_parity.mjs</code> compares nine quantities on a held-out protein: encoder logits and hidden states, '
            f'two attention heads, the pooled embedding, the classifier probability, the PCA position, the decoder logits, '
            f'and the cached token-by-token path.</p>'
            f'<p><b>Worst absolute difference: {F["parity_worst"]}</b> — the rounding to float16, nothing else.</p>'
            f'<p class="note">{F["parity_speed"]} on an Apple M-series laptop, single-threaded.</p></div></div>'
            '<p class="note" style="margin-top:14px"><b>What it does not show.</b> The parity check uses one sequence and one '
            'random seed; it proves the port, not the model. Speed was measured in Node, not in a browser, and only on macOS. '
            'The app was rendered and screenshotted in headless Chrome; clicking and hovering were not tested automatically.</p>')
    return hslide("d6", "Details · slide 6", "A readable port, checked number by number", body, "D6", back="m6")


def d7():
    st, rn = F["structure"]["trained"], F["structure"]["random"]
    body = (f'<div class="two"><div class="box"><h3>What the matrix is</h3>'
            f'<p>Each amino acid has one input vector of 128 numbers — the row of the embedding table the tokenizer looks up. '
            f'The cell (i, j) is the cosine similarity of row i and row j. The 20 letters are ordered by chemical group, so a '
            f'group is a block on the diagonal; the orange boxes mark the same six blocks in both matrices.</p>'
            f'<table class="tbl sm"><tr><th></th><th>inside a group<br><small>{st["n_inside"]} pairs</small></th>'
            f'<th>across groups<br><small>{st["n_across"]} pairs</small></th></tr>'
            f'<tr><td>before training</td><td>{rn["inside"]:+.3f}</td><td>{rn["across"]:+.3f}</td></tr>'
            f'<tr class="hl"><td><b>after training</b></td><td><b>{st["inside"]:+.3f}</b></td><td><b>{st["across"]:+.3f}</b></td></tr></table></div>'
            f'<div class="box o"><h3>What it does not show</h3>'
            f'<ul><li>Not a substitution matrix. The groups here are a convenient reading order; BLOSUM was not used, '
            f'and the model has no notion of mutation.</li>'
            f'<li>The strongest learned pairs are I–L, D–E and V–I at about {max(F["sim_trained"][i][j] for i in range(20) for j in range(20) if i != j):.2f} — '
            f'far from 1. This is a weak signal read off a small model.</li>'
            f'<li>"Before training" is one random draw from the same distribution the app uses, not a second trained model.</li>'
            f'<li>Cysteine stays apart from everything: with no structure in the input, the model cannot see a disulfide bond.</li></ul></div></div>'
            '<p class="note" style="margin-top:12px">In the app this is tab 3, with the switch between the two sets of weights '
            'directly above the figure, and the six most similar pairs printed underneath.</p>')
    return hslide("d7", "Details · slide 7", "Reading the amino-acid similarity matrix", body, "D7", back="m7")


def d8():
    rows = "".join(f'<tr{" class=hl" if "this app" in m["representation"] else ""}><td>{m["representation"]}</td>'
                   f'<td>{m["parameters"]:,}</td><td>{m["dim"]}</td><td>{m["test_accuracy"] * 100:.1f} %</td>'
                   f'<td>{m["test_auc"]:.3f}</td><td>{m["C"]}</td></tr>' for m in F["metrics"])
    body = (f'<table class="tbl"><tr><th>Representation</th><th>Parameters</th><th>Dimensions</th>'
            f'<th>Accuracy</th><th>ROC AUC</th><th>C</th></tr>{rows}</table>'
            '<div class="two" style="margin-top:14px"><div class="box"><h3>The protocol</h3>'
            '<ul><li>Representation frozen; <code>StandardScaler</code> + logistic regression on top.</li>'
            '<li>Fitted on <b>6,000</b> labelled UniProt proteins, C chosen on 1,000 more, tested on the '
            f'<b>{F["held_out"]}</b> proteins of the course dataset.</li>'
            '<li>The same code path produces all four rows (<code>export.py</code>).</li></ul></div>'
            '<div class="box o"><h3>Two honest caveats</h3>'
            '<ul><li><b>Not nb02\'s protocol.</b> With nb02\'s own 72 training proteins the mini encoder reaches 67 %, '
            'the same as composition, against 83 % for ESM-2. With so few labels the small model\'s embeddings are not '
            'good enough — which is itself worth showing. The app fits on more data so that the ladder is readable.</li>'
            '<li><b>Not an unseen test.</b> Homologues of these proteins are in the pretraining data of every row, '
            'including ESM-2. Every number here is optimistic.</li></ul></div></div>')
    return hslide("d8", "Details · slide 8", "Four representations, one linear head", body, "D8", back="m8")


def d9():
    rows = "".join(f'<tr><td><code>{t["tag"]}</code></td><td>{t["temperature"]}</td>'
                   f'<td>{t["membrane"]} / {t["n"]}</td><td>{t["hydropathy"]:+.2f}</td>'
                   f'<td>{t["perplexity"]}</td><td>{t["length"]}</td></tr>' for t in F["tags"])
    body = (f'<table class="tbl"><tr><th>Tag</th><th>Temperature</th><th>Called membrane</th>'
            f'<th>Mean hydrophobicity</th><th>Mean perplexity</th><th>Mean length</th></tr>{rows}</table>'
            '<div class="two" style="margin-top:14px"><div class="box"><h3>How this was measured</h3>'
            '<ul><li><code>check_tags.mjs</code>: 20 sequences per setting, sampled with a fixed seed, '
            'then scored by the classifier of tab 5 — which never saw the generator.</li>'
            '<li>Lower temperature → lower perplexity and more repetition; the 0.3 row writes '
            '<code>AGAGAGAG…</code> stretches, which is why its hydrophobicity is extreme.</li></ul></div>'
            '<div class="box o"><h3>What it does not show</h3>'
            '<ul><li>That the sequences are proteins. Perplexity means "typical for this model", nothing more.</li>'
            '<li>That the classifier is right — two toy models agreeing is not evidence about biology.</li>'
            '<li>nb04 lists what a real design has to pass: structure prediction, ProteinMPNN consistency, '
            'biophysical filters, catalytic residues.</li></ul></div></div>')
    return hslide("d9", "Details · slide 9", "The control-tag experiment, in full", body, "D9", back="m9")


def d10():
    body = ('<div class="two"><div class="box o"><h3>Where each limit is written in the app</h3>'
            '<ul><li><b>Tab 2</b>: "a model this small mostly learns which amino acids are frequent… ESM-2 is far sharper".</li>'
            '<li><b>Tab 3</b>: with random weights, "whatever pattern you see here is chance".</li>'
            '<li><b>Tab 5</b>: "one protein is 0.8 points… every row is somewhat optimistic".</li>'
            '<li><b>Tab 6</b>: "samples from a toy model… nothing here says they would fold or function".</li>'
            '<li><b>Tab 7</b>: the model card, with "what it is not" as its own heading.</li></ul></div>'
            '<div class="box"><h3>Risks this creates, and the answer</h3>'
            '<ul><li><i>A participant takes the 90 % as a result.</i> → The number sits next to ESM-2\'s 97.5 % and a '
            'composition baseline of 80 %, with the caveat on the same line.</li>'
            '<li><i>Someone pastes their own protein and believes the answer.</i> → The page says the head knows two classes '
            'and bacterial proteins only, and will answer anyway.</li>'
            '<li><i>Generated sequences are shared as designs.</i> → Tab 6 points back to nb04\'s checklist.</li></ul></div></div>'
            '<p class="note" style="margin-top:12px"><b>Who checked this.</b> The app, the deck and every number in them were '
            'produced in one session by the author and Claude Code, and verified by re-running the scripts they come from. '
            'No independent review; no participant has used the app yet.</p>')
    return hslide("d10", "Details · slide 10", "The limits, and where the app states them", body, "D10", back="m10")


# ---------------------------------------------------------------- appendix
def a1():
    b = [A(T(60, 54, "Why not just use ESM-2 for all of this?", 26, NAVY, "start", 800), "a-fade", 0.0),
         A(T(60, 104, "You should — for anything real.  The app answers a different question.", 21, GREY, "start", 600), "a-fade", 0.3)]
    rows = [("Where do the weights come from?", "a download", "20 minutes you watched"),
            ("What is in the training data?", "65 M sequences, elsewhere", "59,728 sequences, listed"),
            ("What does untrained look like?", "cannot be shown", "one switch"),
            ("How big is the forward pass?", "a library call", "186 lines you can read"),
            ("Is it any good at the task?", "97.5 %", "90.0 %")]
    for k, (q, esm, mini) in enumerate(rows):
        y = 168 + k * 72
        b.append(A(T(60, y, q, 19, NAVY, "start", 700)
                   + f'<g><rect x="560" y="{y - 26}" width="300" height="40" rx="7" fill="#eef1f4"/>'
                   + T(710, y + 2, esm, 17, GREY) + "</g>"
                   + f'<g><rect x="884" y="{y - 26}" width="330" height="40" rx="7" fill="#fdf0e6" stroke="{ORANGE}" stroke-width="1.5"/>'
                   + T(1049, y + 2, mini, 17, ORANGE, "middle", 700) + "</g>", "a-up", 0.5 + 0.12 * k))
    b.append(A(T(710, 136, "ESM-2 8M", 17, NAVY, "middle", 800) + T(1049, 136, "Mini Protein LM", 17, ORANGE, "middle", 800), "a-fade", 0.4))
    b.append('<a href="#m8">' + A(pill(1140, 560, 170, 32, "back to slide 8", "#fff", NAVY, 15, NAVY), "a-fade", 1.3) + "</a>")
    return vslide("a1", "Appendix A1 · The app does not compete with ESM-2", "".join(b), "A1")


def a2():
    e, d = F["curves"]["encoder"], F["curves"]["decoder"]
    x0, y0, w, h = 150, 110, 480, 330
    lo, hi = 9, 28

    def curve(pts, col, xoff):
        sx = lambda s: xoff + w * s / pts[-1][0]
        sy = lambda v: y0 + h * (hi - v) / (hi - lo)
        d_ = " ".join(("M" if k == 0 else "L") + f"{sx(s):.0f} {sy(v):.0f}" for k, (s, v) in enumerate(pts))
        out = [f'<path d="{d_}" fill="none" stroke="{col}" stroke-width="3.5" stroke-linejoin="round"/>']
        out += [f'<circle cx="{sx(s):.0f}" cy="{sy(v):.0f}" r="5" fill="{col}"/>' for s, v in pts]
        out.append(T(sx(pts[-1][0]) - 12, sy(pts[-1][1]) - 18, f"{pts[-1][1]}", 20, col, "end", 800))
        return "".join(out)

    b = []
    for xoff, lbl in ((150, "encoder · masked prediction"), (700, "decoder · next token")):
        b.append(A(f'<rect x="{xoff}" y="{y0}" width="{w}" height="{h}" rx="8" fill="#fff" stroke="#d5dbe2" stroke-width="1.5"/>'
                   + T(xoff + w / 2, y0 - 14, lbl, 19, NAVY, "middle", 800), "a-fade", 0.0))
        for v in (10, 15, 20, 25):
            y = y0 + h * (hi - v) / (hi - lo)
            b.append(f'<line x1="{xoff}" y1="{y:.0f}" x2="{xoff + w}" y2="{y:.0f}" stroke="#eef1f4" stroke-width="1.5"/>'
                     + T(xoff - 10, y + 5, str(v), 14, GREY, "end", 500))
        yu = y0 + h * (hi - F["unigram_ppl"]) / (hi - lo)
        b.append(f'<line x1="{xoff}" y1="{yu:.0f}" x2="{xoff + w}" y2="{yu:.0f}" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="6 5"/>')
        b.append(T(xoff + w - 8, yu - 10, f"amino-acid frequencies alone: {F['unigram_ppl']}", 14, ORANGE, "end", 600))
    b.append(A(curve(e, NAVY, 150), "a-fade", 0.4))
    b.append(A(curve(d, CYAN, 700), "a-fade", 0.7))
    b.append(A(T(640, 492, "Perplexity ≈ how many amino acids the model is still hesitating between.", 20, GREY, "middle", 600)
               + T(640, 520, "20 is a blind guess.  The two tasks differ, so the two panels are not comparable with each other.",
                   17, GREY, "middle", 500), "a-fade", 1.0))
    b.append(A(T(640, 462, "training steps  →", 15, GREY, "middle", 500), "a-fade", 1.0))
    b.append('<a href="#m5">' + A(pill(1140, 560, 170, 32, "back to slide 5", "#fff", NAVY, 15, NAVY), "a-fade", 1.2) + "</a>")
    return vslide("a2", "Appendix A2 · Does 0.84 M parameters learn anything at all?", "".join(b), "A2")


def a3():
    body = ('<div class="two"><div class="box"><h3>Change the model</h3>'
            '<ul><li><b>Train for 500 steps</b> instead of 4,000, re-export, and look at tabs 3 and 4 again: '
            'which structure is already there, and which is not?</li>'
            '<li><b>Change <code>d</code>, <code>layers</code> or <code>heads</code></b> in <code>model.py</code>. '
            '<code>export.py</code> reads the shapes back from the checkpoint, so the app follows.</li>'
            '<li><b>Drop the control tags</b> and watch slide 9\'s experiment collapse to chance.</li></ul></div>'
            '<div class="box"><h3>Change the task</h3>'
            '<ul><li><b>Fine-tune instead of freezing</b> (nb03), or add LoRA adapters to <code>qkv</code> and '
            '<code>proj</code> (nb03b). Does it beat the frozen model on 120 proteins? Can you tell?</li>'
            '<li><b>Richer conditioning</b>: replace the two tags with the first digit of the EC number, and you have a '
            'toy REXzyme (nb04).</li>'
            '<li><b>Swap the corpus</b>: <code>fetch_data.py</code> is one UniProt query. Train on one phylum, test on another.</li></ul></div></div>'
            '<p class="note" style="margin-top:14px">Each of these changes one number on slide 7, 8 or 9 — which is the point '
            'of having the numbers computed by <code>facts.py</code> rather than typed into the slides.</p>')
    return hslide("a3", "Appendix A3 · What to change first", "Exercises the app is built for", body, "A3", back="m11")


def a4():
    body = ('<div class="two"><div class="box"><h3>Nothing leaves the page</h3>'
            '<ul><li>The app is three files plus the weights, opened over <code>file://</code>. '
            'There is no fetch, no analytics, no font or script from a CDN.</li>'
            '<li>A sequence pasted into the box is read by JavaScript in that tab and nowhere else — '
            'which is the honest reason a page like this can be handed to people working with unpublished data.</li>'
            '<li>The only network access in the whole folder is <code>fetch_data.py</code>, which talks to UniProt '
            'when <i>you</i> run it.</li></ul></div>'
            '<div class="box"><h3>Size and compatibility</h3>'
            f'<ul><li><code>app/weights.js</code> is {F["weights_mb"]} MB of base64 text — large for a repository file, '
            'small for a model. Both models are in it.</li>'
            '<li>Rendered and screenshotted in headless Chrome 160 on macOS. Firefox and Safari were not tested.</li>'
            '<li>A 300-residue protein needs about 0.15 s for a forward pass; the attention tab runs 16 of them.</li></ul></div></div>'
            '<p class="note" style="margin-top:14px"><b>If it is ever put on a web server</b>, the same three files work '
            'unchanged, and the privacy claim still holds — but then it is worth saying on the page who is hosting it.</p>')
    return hslide("a4", "Appendix A4 · Privacy, size, browsers", "What running it locally does and does not mean", body, "A4", back="m6")


def a5():
    nb = [("nb01", "nb01_Intro_to_HuggingFace_and_tokenization", "tokenization, Hugging Face, datasets"),
          ("nb02", "nb02_embedding_and_attention", "ESM-2, embeddings, attention, classification"),
          ("nb03", "nb03_fine_tuning", "fine-tuning DNABERT, probing, mutagenesis"),
          ("nb03b", "nb03b_fine_tuning_lora", "LoRA adapters"),
          ("nb04", "nb04_rexzyme_enzyme_generation", "generation, perplexity, design filters")]
    sl = [("01", "01_intro_landscape", "the landscape of biological LLMs"),
          ("02", "02_tokenization_architectures", "tokenization and architectures"),
          ("03", "03_embeddings_attention", "embeddings and attention"),
          ("04", "04_fine_tuning", "fine-tuning")]
    nbs = "".join(f'<div><a href="{GH}/notebooks/{f}.ipynb" target="_blank"><b>{n}</b></a> — {t}</div>' for n, f, t in nb)
    sls = "".join(f'<div><a href="{GH}/slides/{f}.md" target="_blank"><b>slides {n}</b></a> · '
                  f'<a href="{GH}/slides/{f}_notes.md" target="_blank">notes</a> — {t}</div>' for n, f, t in sl)
    body = (f'<div class="two"><div class="box"><h3>Course material</h3><div class="src" style="columns:1">{sls}{nbs}'
            f'<div style="margin-top:6px"><a href="https://github.com/sib-swiss/bio-llm-training" target="_blank">'
            f'github.com/sib-swiss/bio-llm-training</a> — CC BY 4.0</div>'
            f'<div style="margin-top:6px">Written and taught by <b>Wandrille Duchemin</b>, '
            f'SIB Swiss Institute of Bioinformatics. This deck and the app are an unofficial '
            f'addition by a participant.</div></div></div>'
            f'<div class="box"><h3>The app, file by file</h3><div class="src" style="columns:1">'
            f'<div><code>model.py</code> — the architecture, {F["model_py_lines"]} lines</div>'
            f'<div><code>fetch_data.py</code> — the UniProt query</div>'
            f'<div><code>train.py</code> — both training tasks</div>'
            f'<div><code>export.py</code> — head, comparisons, <code>app/weights.js</code></div>'
            f'<div><code>check_parity.mjs</code> — JavaScript vs PyTorch</div>'
            f'<div><code>check_tags.mjs</code> — the experiment of slide 9</div>'
            f'<div><code>app/model.js</code> — the port, {F["model_js_lines"]} lines</div>'
            f'<div><code>app/app.js</code>, <code>app/index.html</code> — the interface</div>'
            f'<div><code>deck/facts.py</code> — every number in this deck</div></div>'
            f'<p class="note">The app is in <code>mini_llm/</code> of this fork of the course repository. '
            f'It is not part of the upstream SIB material.</p></div></div>'
            f'<p class="note" style="margin-top:12px"><b>Models named in the deck:</b> '
            f'<code>facebook/esm2_t6_8M_UR50D</code> (revision pinned in nb02 and in <code>export.py</code>), '
            f'<code>InstaDeepAI/nucleotide-transformer-v2-50m-multi-species</code>, <code>zhihan1996/DNABERT-2-117M</code>, '
            f'<code>zhihan1996/DNA_bert_6</code>, <code>AI4PD/REXzyme</code>. '
            f'Pretraining sequences: UniProtKB, retrieved by <code>fetch_data.py</code>, CC BY 4.0.</p>')
    return hslide("a5", "Appendix A5 · Links and sources", "Where every claim in this deck comes from", body, "A5", back="m11")


if __name__ == "__main__":
    slides = [cover(), m2(), m3(), m4(), m5(), m6(), m7(), m8(), m9(), m10(), m11(),
              d2(), d3(), d4(), d5(), d6(), d7(), d8(), d9(), d10(),
              a1(), a2(), a3(), a4(), a5()]
    html = page("Mini Protein LM — how it is built", slides)
    pathlib.Path("deck.html").write_text(html, encoding="utf-8")
    print(f"deck.html written: {len(slides)} slides ({MAIN_TOTAL} main), {len(html) / 1024:.0f} kB")
