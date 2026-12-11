/* User interface for the mini protein language model. All model maths is in model.js. */
(function () {
  "use strict";
  const B = globalThis.MINI_LLM, { MiniLM, makeTokenizer, softmax } = globalThis.MiniLM;
  const cfg = B.config, tok = makeTokenizer(cfg.tokens, cfg.nSpecial);
  const D = cfg.d, V = cfg.vocab, NS = cfg.nSpecial, AMINO = cfg.tokens.slice(NS);
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  let encoder, decoder; // decoded from base64 the first time they are needed
  const enc = () => encoder || (encoder = new MiniLM(B.encoder, cfg, false));
  const dec = () => decoder || (decoder = new MiniLM(B.decoder, cfg, true));

  // The same architecture before any training: random weights, drawn the way PyTorch draws them.
  function randomTensors(template, seed) {
    let a = seed >>> 0;
    const rnd = () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
    const out = {};
    for (const k in template) {
      const shape = template[k].shape, arr = new Float32Array(shape.reduce((x, y) => x * y, 1));
      if (/ln\d?\.weight$/.test(k)) arr.fill(1);
      else if (k === "tok.weight" || k === "pos.weight") for (let i = 0; i < arr.length; i++) arr[i] = 0.02 * gauss();
      else if (shape.length === 2) { const bound = 1 / Math.sqrt(shape[1]); for (let i = 0; i < arr.length; i++) arr[i] = (2 * rnd() - 1) * bound; }
      out[k] = { array: arr }; // biases stay at zero
    }
    return out;
  }
  let randomEncoder, randomDecoder;
  // the model shown in the "before / after training" tabs
  const viewEnc = () => (state.weights === "trained" ? enc() : randomEncoder || (randomEncoder = new MiniLM(randomTensors(B.encoder, 1), cfg, false)));
  const viewDec = () => (state.weights === "trained" ? dec() : randomDecoder || (randomDecoder = new MiniLM(randomTensors(B.decoder, 2), cfg, true)));

  const CLASS_OF = {}; // amino-acid property classes, used for the embedding map
  const CLASSES = [["hydrophobic", "AVLIMFWY"], ["polar", "STNQ"], ["positive", "KRH"], ["negative", "DE"], ["special", "GPC"]];
  CLASSES.forEach(([c, s]) => Array.from(s).forEach((a) => (CLASS_OF[a] = c)));
  const KD = { A: 1.8, R: -4.5, N: -3.5, D: -3.5, C: 2.5, Q: -3.5, E: -3.5, G: -0.4, H: -3.2, I: 4.5, L: 3.8, K: -3.9, M: 1.9, F: 2.8, P: -1.6, S: -0.8, T: -0.7, W: -0.9, Y: -1.3, V: 4.2 };
  const LABEL = ["cytoplasm", "membrane"];

  const state = { weights: "trained", seq: "", tab: "tokens", masked: null, attModel: "encoder", attLayer: 3, attHead: 0, genTag: "<memb>", generating: false };

  // ---------- small helpers ---------------------------------------------------------
  const NSVG = "http://www.w3.org/2000/svg";
  function el(tag, attrs, kids) {
    const svg = ["svg", "g", "rect", "circle", "line", "path", "text", "polyline", "polygon"].includes(tag);
    const e = svg ? document.createElementNS(NSVG, tag) : document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === "text") e.textContent = attrs[k];
      else if (k === "html") e.innerHTML = attrs[k];
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), attrs[k]);
      else e.setAttribute(k, attrs[k]);
    }
    (kids || []).forEach((c) => c && e.appendChild(c));
    return e;
  }
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const fmt = (x, n) => Number(x).toFixed(n === undefined ? 2 : n);
  const tip = $("tip");
  function showTip(ev, html) {
    tip.innerHTML = html;
    tip.style.display = "block";
    const w = tip.offsetWidth, x = Math.min(ev.clientX + 14, window.innerWidth - w - 8);
    tip.style.left = x + "px";
    tip.style.top = ev.clientY + 16 + "px";
  }
  const hideTip = () => (tip.style.display = "none");
  function tipOn(node, html) {
    node.addEventListener("mousemove", (ev) => showTip(ev, typeof html === "function" ? html(ev) : html));
    node.addEventListener("mouseleave", hideTip);
    return node;
  }
  function busy(msg, fn) { // let the browser paint the message before a heavy computation
    $("busy").textContent = msg;
    setTimeout(() => { try { fn(); } finally { $("busy").textContent = ""; } }, 15);
  }
  const tokLabel = (ids, t) => (ids[t] < NS ? cfg.tokens[ids[t]] : cfg.tokens[ids[t]] + t);

  // ---------- running the encoder on the current sequence -----------------------------
  const cache = new Map();
  function analyse(seq) {
    if (cache.has(seq)) return cache.get(seq);
    const ids = tok.encode(seq), out = enc().forward(ids), L = seq.length, P = B.probe;
    const emb = new Float32Array(D), contrib = new Float32Array(L);
    for (let t = 1; t <= L; t++) {
      let c = 0;
      for (let i = 0; i < D; i++) {
        const h = out.hidden[t * D + i];
        emb[i] += h / L;
        c += (P.coef[i] * (h - P.mean[i])) / P.scale[i];
      }
      contrib[t - 1] = c;
    }
    const logit = P.intercept + contrib.reduce((a, b) => a + b, 0) / L;
    const xy = B.pca.components.map((comp) => comp.reduce((s, c, i) => s + c * (emb[i] - B.pca.mean[i]), 0));
    const r = { ids, out, emb, contrib, logit, prob: 1 / (1 + Math.exp(-logit)), xy };
    if (cache.size > 6) cache.delete(cache.keys().next().value);
    cache.set(seq, r);
    return r;
  }
  function hydropathy(seq, win) {
    const half = win >> 1, out = [];
    for (let i = 0; i < seq.length; i++) {
      let s = 0, n = 0;
      for (let j = Math.max(0, i - half); j <= Math.min(seq.length - 1, i + half); j++) { s += KD[seq[j]]; n++; }
      out.push(s / n);
    }
    return out;
  }

  // ---------- tab: tokens ---------------------------------------------------------------
  function chip(id) {
    return el("div", { class: "chip" + (id < NS ? " special" : ""), html: esc(cfg.tokens[id]) + "<small>" + id + "</small>" });
  }
  function renderTokens() {
    const ids = tok.encode(state.seq);
    $("tokcount").textContent = state.seq.length + " residues become " + ids.length + " tokens (token above, integer id below)";
    $("chips").replaceChildren(...ids.map(chip));
    $("vocab").replaceChildren(...cfg.tokens.map((_, i) => chip(i)));
  }

  // ---------- tab: masked prediction ------------------------------------------------------
  function renderResidues() {
    const groups = [];
    for (let g = 0; g < state.seq.length; g += 10) {
      const buttons = Array.from(state.seq.slice(g, g + 10), (a, k) => {
        const i = g + k;
        return el("button", { class: i === state.masked ? "masked" : "", text: i === state.masked ? "?" : a, "aria-label": "mask residue " + a + (i + 1), onclick: () => { state.masked = i; renderMask(); } });
      });
      groups.push(el("span", { class: "grp" }, [el("i", { text: String(g + 1) }), el("span", {}, buttons)]));
    }
    $("residues").replaceChildren(...groups);
  }
  function renderMask() {
    if (state.masked === null || state.masked >= state.seq.length) state.masked = Math.min(state.seq.length - 1, Math.floor(state.seq.length / 2));
    renderResidues();
    const pos = state.masked, truth = state.seq[pos];
    busy("running the encoder…", () => {
      const ids = tok.encode(state.seq);
      ids[pos + 1] = tok.stoi["<mask>"];
      const out = viewEnc().forward(ids);
      const p = softmax(out.logits.subarray((pos + 1) * V, (pos + 2) * V));
      const rows = AMINO.map((a, i) => ({ a, p: p[NS + i] })).sort((x, y) => y.p - x.p);
      const rank = rows.findIndex((r) => r.a === truth) + 1;
      $("masktitle").textContent = "Position " + (pos + 1) + " hidden — what does the model expect?";
      const W = 460, rowH = 17, x0 = 26, xmax = W - 150, top = Math.max(rows[0].p, 0.15);
      const svg = el("svg", { viewBox: "0 0 " + W + " " + (rows.length * rowH + 4), role: "img", "aria-label": "Predicted probability of each amino acid" });
      rows.forEach((r, i) => {
        const y = i * rowH + 2, w = Math.max(1, (r.p / top) * (xmax - x0)), isTrue = r.a === truth;
        const g = el("g", {}, [
          el("text", { x: 8, y: y + 12, class: isTrue ? "strong" : "", "text-anchor": "middle", style: "font-family:var(--mono);font-size:12px", text: r.a }),
          el("rect", { x: x0, y: y + 2, width: w, height: rowH - 5, rx: 3, fill: "var(--series-1)" }),
          i < 3 || isTrue ? el("text", { x: x0 + w + 6, y: y + 12, class: isTrue ? "strong" : "", text: fmt(r.p * 100, 1) + " %" + (isTrue ? "  ← the real residue" : "") }) : null,
          el("rect", { x: 0, y: y, width: W, height: rowH, fill: "transparent" }),
        ]);
        svg.appendChild(tipOn(g, "<b>" + r.a + "</b> (" + CLASS_OF[r.a] + ")<br>probability " + fmt(r.p * 100, 1) + " %"));
      });
      $("maskchart").replaceChildren(svg);
      $("masknote").textContent = "The real residue " + truth + " is ranked " + rank + " of 20 (" + fmt(rows[rank - 1].p * 100, 1) + " %). " + (state.weights === "trained"
        ? "A model this small mostly learns which amino acids are frequent and which kinds sit together, so expect modest confidence. ESM-2 is far sharper."
        : "With random weights every amino acid gets about 1 in 26 (the vocabulary size): this is what knowing nothing looks like.");
    });
  }

  // ---------- tab: embeddings ---------------------------------------------------------------
  function scatter(points, opts) {
    const W = 460, H = 380, m = { l: 34, r: 14, t: 10, b: 30 };
    const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
    const pad = (a, b) => [a - (b - a) * 0.06, b + (b - a) * 0.06];
    const [x0, x1] = pad(Math.min(...xs), Math.max(...xs)), [y0, y1] = pad(Math.min(...ys), Math.max(...ys));
    const sx = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r), sy = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
    const svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.label });
    svg.appendChild(el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "none", stroke: "var(--line)" }));
    svg.appendChild(el("text", { x: (W + m.l) / 2, y: H - 8, "text-anchor": "middle", text: opts.xlab }));
    svg.appendChild(el("text", { x: 12, y: (H - m.b) / 2, "text-anchor": "middle", transform: "rotate(-90 12 " + (H - m.b) / 2 + ")", text: opts.ylab }));
    points.forEach((p) => svg.appendChild(opts.mark(p, sx(p.x), sy(p.y))));
    return svg;
  }
  function legend(node, items) {
    node.replaceChildren(...items.map(([color, text, square]) => el("span", { html: '<span class="dot' + (square ? " sq" : "") + '" style="background:' + color + '"></span>' + esc(text) })));
  }
  const AA_ORDER = "AVILMFYWSTNQKRHDEGPC"; // grouped by chemistry, so that blocks are visible
  const AA_GROUPS = [["hydrophobic", 8], ["polar", 4], ["+", 3], ["−", 2], ["special", 3]];
  let simMax = 0;
  function renderSimilarity() {
    const E = viewEnc().w["tok.weight"], n = AA_ORDER.length;
    const vec = Array.from(AA_ORDER, (a) => E.subarray(tok.stoi[a] * D, (tok.stoi[a] + 1) * D));
    const norm = vec.map((v) => Math.sqrt(v.reduce((q, x) => q + x * x, 0)));
    const S = vec.map((a, i) => vec.map((b, j) => a.reduce((q, x, k) => q + x * b[k], 0) / (norm[i] * norm[j])));
    const pairs = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push([S[i][j], AA_ORDER[i], AA_ORDER[j]]);
    pairs.sort((a, b) => b[0] - a[0]);
    if (state.weights === "trained") simMax = pairs[0][0];
    const max = simMax || pairs[0][0]; // one colour scale for both sets of weights
    const ramp = heatColors(), W = 460, m = { l: 26, t: 46 }, cell = (W - m.l - 4) / n;
    const svg = el("svg", { viewBox: "0 0 " + W + " " + (m.t + n * cell + 4), role: "img", "aria-label": "Cosine similarity between amino-acid embeddings" });
    for (let i = 0; i < n; i++) {
      svg.appendChild(el("text", { x: m.l - 8, y: m.t + (i + 0.5) * cell + 4, "text-anchor": "middle", style: "font:12px var(--mono)", class: "strong", text: AA_ORDER[i] }));
      svg.appendChild(el("text", { x: m.l + (i + 0.5) * cell, y: m.t - 6, "text-anchor": "middle", style: "font:12px var(--mono)", class: "strong", text: AA_ORDER[i] }));
      for (let j = 0; j < n; j++) {
        const r = el("rect", { x: m.l + j * cell + 1, y: m.t + i * cell + 1, width: cell - 2, height: cell - 2, rx: 2, fill: i === j ? "var(--surface-2)" : rampCss(ramp, Math.max(0, S[i][j]) / max) });
        svg.appendChild(i === j ? r : tipOn(r, "<b>" + AA_ORDER[i] + " and " + AA_ORDER[j] + "</b><br>similarity " + fmt(S[i][j])));
      }
    }
    let start = 0;
    AA_GROUPS.forEach(([name, size]) => {
      const x0 = m.l + start * cell, x1 = x0 + size * cell;
      svg.appendChild(el("text", { x: (x0 + x1) / 2, y: 12, "text-anchor": "middle", text: name }));
      svg.appendChild(el("line", { x1: x0 + 3, x2: x1 - 3, y1: 18, y2: 18, stroke: "var(--text-secondary)", "stroke-width": 1.5 }));
      start += size;
    });
    $("aamap").replaceChildren(svg);
    $("aamax").textContent = fmt(max) + " (most similar pair after training)";
    $("aanote").textContent = "Most similar pairs: " + pairs.slice(0, 6).map((q) => q[1] + "–" + q[2] + " " + fmt(q[0])).join(", ") + ". " + (state.weights === "trained"
      ? "Dark cells off the diagonal are amino acids the model has learned to treat alike, only from seeing which residues occur in which contexts."
      : "Random vectors: whatever pattern you see here is chance.");
  }
  function renderEmbed() {
    if (!simMax && state.weights !== "trained") { const w = state.weights; state.weights = "trained"; renderSimilarity(); state.weights = w; }
    renderSimilarity();
    legend($("protlegend"), [["var(--series-1)", "cytoplasm"], ["var(--series-2)", "membrane"], ["var(--text-primary)", "current sequence (diamond)"]]);
    busy("running the encoder…", () => {
      const cur = analyse(state.seq);
      const pts = B.proteins.map((p) => ({ x: p.x, y: p.y, p })).concat([{ x: cur.xy[0], y: cur.xy[1], cur: true }]);
      const ex = B.pca.explained;
      $("protmap").replaceChildren(scatter(pts, {
        label: "Protein embeddings", xlab: "PC 1 (" + fmt(ex[0] * 100, 0) + " % of variance)", ylab: "PC 2 (" + fmt(ex[1] * 100, 0) + " %)",
        mark: (q, x, y) => {
          if (q.cur) return tipOn(el("polygon", { points: [x, y - 9, x + 8, y, x, y + 9, x - 8, y].join(" "), fill: "var(--text-primary)", stroke: "var(--surface-1)", "stroke-width": 2 }),
            "<b>current sequence</b><br>P(membrane) " + fmt(cur.prob));
          const p = q.p, c = el("circle", { cx: x, cy: y, r: 5, fill: "var(--series-" + (p.label + 1) + ")", stroke: "var(--surface-1)", "stroke-width": 2, style: "cursor:pointer" });
          c.addEventListener("click", () => setSequence(p.seq, p));
          return tipOn(c, "<b>" + esc(p.name) + "</b> · " + LABEL[p.label] + "<br>" + esc(p.desc) + "<br>" + p.seq.length + " aa · " + p.split + " split");
        },
      }));
    });
  }

  // ---------- tab: attention -------------------------------------------------------------------
  function heatColors() {
    return [0, 1, 2, 3, 4, 5].map((i) => {
      const h = css("--heat-" + i).replace("#", "");
      return [0, 2, 4].map((o) => parseInt(h.substr(o, 2), 16));
    });
  }
  function rampRgb(ramp, f) { // f in 0..1 -> colour along the six-step ramp
    const v = Math.max(0, Math.min(1, f)) * 5, k = Math.min(4, Math.floor(v)), t = v - k, a = ramp[k], b = ramp[k + 1];
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  }
  const rampCss = (ramp, f) => "rgb(" + rampRgb(ramp, f).map(Math.round).join(",") + ")";
  function drawHeat(canvas, att, T, ramp) {
    let max = 0;
    for (let i = 0; i < att.length; i++) if (att[i] > max) max = att[i];
    canvas.width = T; canvas.height = T;
    const ctx = canvas.getContext("2d"), img = ctx.createImageData(T, T);
    for (let i = 0; i < att.length; i++) {
      const c = rampRgb(ramp, Math.sqrt(att[i] / max)); // square root, so that weak attention stays visible
      img.data[4 * i] = c[0]; img.data[4 * i + 1] = c[1]; img.data[4 * i + 2] = c[2]; img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return max;
  }
  function meanDistance(att, T) {
    let s = 0;
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) s += att[i * T + j] * Math.abs(i - j);
    return s / T;
  }
  let attRun = null;
  function renderAtt() {
    Array.from($("attmodel").children).forEach((b) => b.setAttribute("aria-pressed", b.dataset.m === state.attModel));
    busy("running the " + state.attModel + "…", () => {
      const key = state.attModel + state.weights + state.seq;
      if (!attRun || attRun.key !== key) {
        const ids = tok.encode(state.seq, "<cls>");
        attRun = { key, ids, atts: (state.attModel === "encoder" ? viewEnc() : viewDec()).forward(ids).atts };
      }
      const T = attRun.ids.length, ramp = heatColors(), figs = [];
      for (let l = 0; l < cfg.layers; l++) for (let h = 0; h < cfg.heads; h++) {
        const c = el("canvas"), att = attRun.atts[l][h];
        drawHeat(c, att, T, ramp);
        figs.push(el("figure", { "aria-current": l === state.attLayer && h === state.attHead, tabindex: 0, onclick: () => { state.attLayer = l; state.attHead = h; renderAtt(); } },
          [c, el("figcaption", { text: "L" + (l + 1) + " H" + (h + 1) + " · dist " + fmt(meanDistance(att, T), 1) })]));
      }
      $("heads").replaceChildren(...figs);
      const att = attRun.atts[state.attLayer][state.attHead], big = $("attBig");
      const max = drawHeat(big, att, T, ramp);
      $("rampmax").textContent = fmt(max) + " (largest weight of the selected head)";
      $("atttitle").textContent = "Layer " + (state.attLayer + 1) + ", head " + (state.attHead + 1) + " — " + state.attModel + (state.weights === "trained" ? "" : ", random weights") + ", " + T + " × " + T + " tokens";
      big.onmousemove = (ev) => {
        const r = big.getBoundingClientRect(), j = Math.min(T - 1, Math.floor(((ev.clientX - r.left) / r.width) * T)), i = Math.min(T - 1, Math.floor(((ev.clientY - r.top) / r.height) * T));
        showTip(ev, "<b>" + esc(tokLabel(attRun.ids, i)) + "</b> looks at <b>" + esc(tokLabel(attRun.ids, j)) + "</b><br>weight " + fmt(att[i * T + j], 3));
      };
      big.onmouseleave = hideTip;
    });
  }

  // ---------- tab: classification ---------------------------------------------------------------
  function track(values, opts) {
    const W = 1000, H = opts.h || 120, m = { l: 40, r: 10, t: 8, b: 18 }, L = values.length;
    const sorted = values.map(Math.abs).sort((a, b) => a - b);
    const lim = opts.lim || (opts.bars ? sorted[Math.floor(0.97 * (L - 1))] : sorted[L - 1]) || 1; // bars: ignore the few extremes
    const sx = (i) => m.l + (i / L) * (W - m.l - m.r), sy = (v) => m.t + (1 - (v + lim) / (2 * lim)) * (H - m.t - m.b);
    const svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": opts.label });
    [lim, -lim].forEach((v) => svg.appendChild(el("text", { x: m.l - 6, y: sy(v) + (v > 0 ? 8 : 0), "text-anchor": "end", text: fmt(v, 1) })));
    for (let i = 49; i < L; i += 50) svg.appendChild(el("text", { x: sx(i + 0.5), y: H - 4, "text-anchor": "middle", text: String(i + 1) }));
    if (opts.bars) {
      const bw = (W - m.l - m.r) / L;
      values.forEach((v, i) => {
        const c = Math.max(-lim, Math.min(lim, v)), x = sx(i) + (bw > 3 ? 0.5 : 0), w = Math.max(0.6, bw - (bw > 3 ? 1 : 0));
        svg.appendChild(el("rect", { x, y: Math.min(sy(c), sy(0)), width: w, height: Math.abs(sy(c) - sy(0)), fill: v >= 0 ? "var(--series-2)" : "var(--series-1)" }));
        if (c !== v) svg.appendChild(el("rect", { x, y: sy(c) - 1.5, width: w, height: 3, fill: "var(--text-primary)" })); // cut-off marker
      });
    } else {
      svg.appendChild(el("polyline", { points: values.map((v, i) => sx(i + 0.5) + "," + sy(v)).join(" "), fill: "none", stroke: "var(--text-primary)", "stroke-width": 2, "stroke-linejoin": "round" }));
    }
    svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: sy(0), y2: sy(0), stroke: "var(--text-secondary)", "stroke-width": 1 }));
    const cursor = el("line", { y1: m.t, y2: H - m.b, stroke: "var(--text-secondary)", "stroke-dasharray": "3 3", visibility: "hidden" });
    const hit = el("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" });
    hit.addEventListener("mousemove", (ev) => {
      const r = hit.getBoundingClientRect(), i = Math.max(0, Math.min(L - 1, Math.floor(((ev.clientX - r.left) / r.width) * L)));
      cursor.setAttribute("x1", sx(i + 0.5)); cursor.setAttribute("x2", sx(i + 0.5)); cursor.setAttribute("visibility", "visible");
      showTip(ev, opts.tip(i, values[i]));
    });
    hit.addEventListener("mouseleave", () => { cursor.setAttribute("visibility", "hidden"); hideTip(); });
    svg.appendChild(cursor); svg.appendChild(hit);
    return svg;
  }
  function renderMetrics() {
    const rows = B.metrics.map((m) => "<tr" + (m.representation.includes("this app") ? ' class="me"' : "") + "><td>" + esc(m.representation) + '</td><td class="num">' + (m.parameters ? fmt(m.parameters / 1e6, 2) + " M" : "–") + '</td><td class="num">' + fmt(m.test_accuracy * 100, 1) + ' %</td><td class="num">' + fmt(m.test_auc) + "</td></tr>").join("");
    $("metrics").innerHTML = '<table><tr><th>Representation</th><th class="num">Model size</th><th class="num">Accuracy</th><th class="num">ROC AUC</th></tr>' + rows + "</table>" +
      '<p class="note">Read down the table: random weights already beat plain composition, pretraining adds more, and a model nine times larger adds more again. With 120 proteins, one protein is 0.8 points of accuracy. Close relatives of these proteins from other species were in the training data of all models, so every row is somewhat optimistic.</p>';
  }
  function renderClass() {
    renderMetrics();
    busy("running the encoder…", () => {
      const a = analyse(state.seq), seq = state.seq, known = state.example;
      const pm = a.prob, call = pm >= 0.5 ? 1 : 0;
      $("verdict").innerHTML = '<div class="big">' + fmt(pm * 100, 0) + ' %</div><div>probability of <b>membrane</b>-associated</div>' +
        '<div class="meter" role="img" aria-label="membrane ' + fmt(pm * 100, 0) + ' percent"><div style="width:' + fmt(pm * 100, 1) + '%"></div></div>' +
        '<div class="legend"><span><span class="dot" style="background:var(--series-2)"></span>membrane ' + fmt(pm * 100, 0) + ' %</span><span><span class="dot" style="background:var(--series-1)"></span>cytoplasm ' + fmt((1 - pm) * 100, 0) + " %</span></div>" +
        '<p class="note">' + (known ? "UniProt annotation for " + esc(known.name) + ": <b>" + LABEL[known.label] + "</b> — the model says " + LABEL[call] + (known.label === call ? " (agrees)." : " (disagrees).") : "Your own sequence: no annotation to compare with. The head only knows these two classes and will always pick one.") + "</p>";
      legend($("contriblegend"), [["var(--series-2)", "pushes towards membrane"], ["var(--series-1)", "pushes towards cytoplasm"]]);
      $("contrib").replaceChildren(track(Array.from(a.contrib), { bars: true, label: "Per-residue contribution", tip: (i, v) => "<b>" + seq[i] + (i + 1) + "</b><br>contribution " + (v >= 0 ? "+" : "") + fmt(v) + (v >= 0 ? " (membrane)" : " (cytoplasm)") }));
      $("hydro").replaceChildren(track(hydropathy(seq, 11), { h: 100, lim: 4.5, label: "Hydrophobicity", tip: (i, v) => "<b>" + seq[i] + (i + 1) + "</b><br>hydrophobicity " + fmt(v) }));
    });
  }

  // ---------- tab: generation -----------------------------------------------------------------
  function sample(p) {
    let r = Math.random(), i = 0;
    for (; i < p.length - 1; i++) { r -= p[i]; if (r <= 0) break; }
    return i;
  }
  function generate() {
    if (state.generating) return;
    state.generating = true;
    $("genbtn").disabled = true;
    const tag = state.genTag, temp = parseFloat($("temp").value), prefix = tok.clean($("prefix").value).slice(0, 100);
    const model = dec(), st = model.startGeneration(), EOS = tok.stoi["<eos>"];
    const card = el("div", { class: "gen" }), stats = el("div", { class: "stats", text: "writing…" }), text = el("div", { class: "seqtext" });
    card.append(stats, text);
    if ($("gens").querySelector("p.note")) $("gens").replaceChildren();
    $("gens").prepend(card);
    let seq = "", nll = 0, n = 0, logits = model.step(st, tok.stoi[tag]);
    function score(id) { nll -= Math.log(softmax(logits)[id]); n++; }
    for (const a of prefix) { score(tok.stoi[a]); seq += a; logits = model.step(st, tok.stoi[a]); }
    function finish() {
      const a = analyse(seq), ppl = Math.exp(nll / n);
      stats.innerHTML = "tag <b>" + esc(tag) + "</b> · temperature <b>" + fmt(temp) + "</b> · <b>" + seq.length + "</b> residues · perplexity <b>" + fmt(ppl, 1) + "</b> · classifier says <b>" + fmt(a.prob * 100, 0) + " % membrane</b>";
      card.append(track(hydropathy(seq, 11), { h: 70, lim: 4.5, label: "Hydrophobicity of the generated sequence", tip: (i, v) => "<b>" + seq[i] + (i + 1) + "</b><br>hydrophobicity " + fmt(v) }),
        el("button", { class: "ghost", text: "Open in the other tabs", onclick: () => { setSequence(seq, null); selectTab("class"); } }));
      state.generating = false;
      $("genbtn").disabled = false;
      document.dispatchEvent(new CustomEvent("generated", { detail: { seq, ppl, prob: a.prob } }));
    }
    function tick() {
      for (let k = 0; k < 6; k++) {
        const masked = Float32Array.from(logits, (v, i) => (i >= NS || i === EOS ? v : -Infinity)); // only residues or <eos>
        const id = sample(softmax(masked, temp));
        score(id);
        if (id === EOS || seq.length >= cfg.maxLen - 2) { text.textContent = seq; return finish(); }
        seq += cfg.tokens[id];
        logits = model.step(st, id);
      }
      text.textContent = seq + "▍";
      setTimeout(tick, 0);
    }
    setTimeout(tick, 15);
  }
  function renderGen() {
    Array.from($("gentag").children).forEach((b) => b.setAttribute("aria-pressed", b.dataset.t === state.genTag));
    $("tempv").textContent = fmt(parseFloat($("temp").value));
  }

  // ---------- tab: about ----------------------------------------------------------------------
  function curve(name) {
    const h = B.history[name], pts = h.history.filter((p) => p.step > 0), W = 460, H = 220, m = { l: 34, r: 60, t: 12, b: 30 };
    const y0 = Math.floor(Math.min(...pts.map((p) => p.val_ppl)) - 1), y1 = 20, x1 = h.steps;
    const sx = (v) => m.l + (v / x1) * (W - m.l - m.r), sy = (v) => m.t + (1 - (Math.min(v, y1) - y0) / (y1 - y0)) * (H - m.t - m.b);
    const svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": name + " validation perplexity" });
    for (let y = Math.ceil(y0 / 2) * 2; y <= y1; y += 2) {
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: sy(y), y2: sy(y), stroke: "var(--line)" }));
      svg.appendChild(el("text", { x: m.l - 6, y: sy(y) + 4, "text-anchor": "end", text: String(y) }));
    }
    [0, x1 / 2, x1].forEach((x) => svg.appendChild(el("text", { x: sx(x), y: H - 12, "text-anchor": "middle", text: String(x) })));
    svg.appendChild(el("text", { x: (m.l + W - m.r) / 2, y: H, "text-anchor": "middle", text: "training steps (" + h.batch + " sequences each)" }));
    svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: sy(h.unigram_ppl), y2: sy(h.unigram_ppl), stroke: "var(--text-secondary)", "stroke-dasharray": "4 4" }));
    svg.appendChild(el("text", { x: W - m.r - 4, y: sy(h.unigram_ppl) - 5, "text-anchor": "end", text: "knowing only amino-acid frequencies: " + fmt(h.unigram_ppl, 1) }));
    svg.appendChild(el("polyline", { points: pts.map((p) => sx(p.step) + "," + sy(p.val_ppl)).join(" "), fill: "none", stroke: "var(--series-1)", "stroke-width": 2, "stroke-linejoin": "round" }));
    pts.forEach((p) => svg.appendChild(tipOn(el("circle", { cx: sx(p.step), cy: sy(p.val_ppl), r: 4, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2 }), "step " + p.step + "<br>perplexity <b>" + fmt(p.val_ppl) + "</b>")));
    const last = pts[pts.length - 1];
    svg.appendChild(el("text", { x: sx(last.step) + 8, y: sy(last.val_ppl) + 4, class: "strong", text: fmt(last.val_ppl) }));
    return svg;
  }
  function renderAbout() {
    ["encoder", "decoder"].forEach((n) => $("curve-" + n).replaceChildren(curve(n)));
    const h = B.history.encoder, mins = (B.history.encoder.seconds + B.history.decoder.seconds) / 60;
    $("aboutcard").innerHTML =
      "<h3>Model card</h3><table>" +
      "<tr><td>Architecture</td><td>" + cfg.layers + " transformer layers, " + cfg.heads + " heads, width " + D + ", " + cfg.parameters.toLocaleString("en") + " parameters per model</td></tr>" +
      "<tr><td>Training data</td><td>" + h.train_sequences.toLocaleString("en") + " reviewed bacterial proteins from UniProt (50–300 residues, annotated cytoplasm or membrane). The 120 course proteins were removed first; close relatives from other species were not.</td></tr>" +
      "<tr><td>Training time</td><td>about " + fmt(mins, 0) + " minutes for both models on a laptop GPU</td></tr>" +
      "<tr><td>In this page</td><td>weights stored as 16-bit floats in <code>weights.js</code>; inference is plain JavaScript in <code>model.js</code>, checked against PyTorch</td></tr></table>" +
      "<h3 style='margin-top:16px'>What it is not</h3><ul>" +
      "<li>Not a research model. ESM-2's smallest version is about ten times larger and was trained on roughly a thousand times more sequences.</li>" +
      "<li>The classifier knows two classes and bacterial proteins only. It is a teaching example.</li>" +
      "<li>Generated sequences are untested samples. Do not read biology into a single one.</li></ul>" +
      "<h3 style='margin-top:16px'>Train it yourself</h3><p class='note' style='margin:0'>From the <code>mini_llm</code> folder: <code>python fetch_data.py</code>, <code>python train.py</code>, <code>python train.py --causal</code>, <code>python export.py</code>, then reload this page. Change the width or the number of layers in <code>model.py</code> and watch every tab change.</p>";
  }

  // ---------- wiring ---------------------------------------------------------------------------
  const TABS = [["tokens", "Tokens", renderTokens], ["mask", "Masked prediction", renderMask], ["embed", "Embeddings", renderEmbed], ["att", "Attention", renderAtt], ["class", "Classify", renderClass], ["gen", "Generate", renderGen], ["about", "How it was made", renderAbout]];
  function selectTab(id) {
    state.tab = id;
    TABS.forEach(([t]) => {
      $("p-" + t).classList.toggle("on", t === id);
      $("t-" + t).setAttribute("aria-selected", t === id);
    });
    hideTip();
    document.querySelectorAll(".wsel button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.w === state.weights));
    if (location.hash !== "#" + id) history.replaceState(null, "", "#" + id);
    TABS.find(([t]) => t === id)[2]();
  }
  function setSequence(raw, example) {
    const seq = tok.clean(raw).slice(0, cfg.maxLen - 2);
    if (!seq) return;
    state.seq = seq;
    state.example = example || B.proteins.find((p) => p.seq === seq) || null;
    state.masked = null;
    $("seq").value = seq;
    $("example").value = state.example ? state.example.acc : "";
    $("exmeta").textContent = state.example ? state.example.desc + " · annotated " + LABEL[state.example.label] : "your own sequence";
    $("seqmeta").textContent = seq.length + " residues.";
    if ($("t-" + state.tab)) selectTab(state.tab);
  }
  function init() {
    const query = new URLSearchParams(location.search); // ?theme=light or ?theme=dark overrides the system setting
    if (query.get("theme")) document.documentElement.dataset.theme = query.get("theme");
    if (query.get("weights") === "random") state.weights = "random";
    $("facts").innerHTML = "<div><b>" + fmt(cfg.parameters / 1e6, 2) + " M</b>parameters</div><div><b>" + cfg.layers + " × " + cfg.heads + "</b>layers × heads</div><div><b>" + V + "</b>tokens</div>";
    $("tabs").replaceChildren(...TABS.map(([id, name], i) => el("button", { id: "t-" + id, role: "tab", html: "<span>" + (i + 1) + "</span>" + name, onclick: () => selectTab(id) })));
    const tests = B.proteins.filter((p) => p.split === "test");
    $("example").replaceChildren(el("option", { value: "", text: "— your own sequence —" }), ...tests.map((p) => el("option", { value: p.acc, text: p.name + " · " + LABEL[p.label] + " · " + p.seq.length + " aa" })));
    $("example").addEventListener("change", (e) => { const p = B.proteins.find((q) => q.acc === e.target.value); if (p) setSequence(p.seq, p); });
    let timer;
    $("seq").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => setSequence($("seq").value, null), 500); });
    $("attmodel").addEventListener("click", (e) => { if (e.target.dataset.m) { state.attModel = e.target.dataset.m; renderAtt(); } });
    $("gentag").addEventListener("click", (e) => { if (e.target.dataset.t) { state.genTag = e.target.dataset.t; renderGen(); } });
    $("temp").addEventListener("input", renderGen);
    document.querySelectorAll(".wsel").forEach((seg) => seg.addEventListener("click", (e) => {
      if (!e.target.dataset.w) return;
      state.weights = e.target.dataset.w;
      selectTab(state.tab);
    }));
    $("genbtn").addEventListener("click", generate);
    $("foot").innerHTML = "An unofficial self-study companion to the SIB course <i>Biological LLMs for Bioinformatics</i>. The course slides and notebooks remain the reference. Everything runs in this page; no data leaves your computer.";
    const want = location.hash.slice(1);
    state.tab = TABS.some(([t]) => t === want) ? want : "tokens";
    const first = tests.filter((p) => p.label === 1).sort((a, b) => b.prob - a.prob)[0] || tests[0];
    setSequence(first.seq, first);
    if (query.has("generate")) generate(); // e.g. index.html?generate#gen
  }
  init();
})();
