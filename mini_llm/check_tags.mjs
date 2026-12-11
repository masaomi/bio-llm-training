// Does the control tag steer the generator? 20 sequences per setting, judged by the classifier.
//   node check_tags.mjs
import fs from "node:fs"; import vm from "node:vm";
const here = new URL(".", import.meta.url).pathname;
for (const f of ["app/weights.js", "app/model.js"]) vm.runInThisContext(fs.readFileSync(here + f, "utf8"));
const B = globalThis.MINI_LLM, { MiniLM, makeTokenizer, softmax } = globalThis.MiniLM;
const cfg = B.config, tok = makeTokenizer(cfg.tokens, cfg.nSpecial), D = cfg.d, NS = cfg.nSpecial, EOS = tok.stoi["<eos>"];
const enc = new MiniLM(B.encoder, cfg, false), dec = new MiniLM(B.decoder, cfg, true), P = B.probe;
const KD = { A: 1.8, R: -4.5, N: -3.5, D: -3.5, C: 2.5, Q: -3.5, E: -3.5, G: -0.4, H: -3.2, I: 4.5, L: 3.8, K: -3.9, M: 1.9, F: 2.8, P: -1.6, S: -0.8, T: -0.7, W: -0.9, Y: -1.3, V: 4.2 };
let seed = 7; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
function gen(tag, temp) {
  const st = dec.startGeneration(); let logits = dec.step(st, tok.stoi[tag]), seq = "", nll = 0, n = 0;
  for (;;) {
    const p = softmax(Float32Array.from(logits, (v, i) => (i >= NS || i === EOS ? v : -Infinity)), temp);
    let r = rnd(), id = 0; for (; id < p.length - 1; id++) { r -= p[id]; if (r <= 0) break; }
    nll -= Math.log(softmax(logits)[id]); n++;
    if (id === EOS || seq.length >= 300) break;
    seq += cfg.tokens[id]; logits = dec.step(st, id);
  }
  return { seq, ppl: Math.exp(nll / n) };
}
function prob(seq) {
  const h = enc.forward(tok.encode(seq)).hidden, L = seq.length; let z = 0;
  for (let t = 1; t <= L; t++) for (let i = 0; i < D; i++) z += P.coef[i] * (h[t * D + i] - P.mean[i]) / P.scale[i] / L;
  return 1 / (1 + Math.exp(-(z + P.intercept)));
}
const out = [];
for (const [tag, temp] of [["<memb>", 1], ["<cyto>", 1], ["<cls>", 1], ["<memb>", 0.3], ["<memb>", 1.5]]) {
  const N = 20, rows = Array.from({ length: N }, () => gen(tag, temp)).filter((r) => r.seq.length > 0);
  const pm = rows.map((r) => prob(r.seq)), m = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  console.log(tag.padEnd(7), "T=" + temp, "n=" + rows.length, "called membrane:", pm.filter((p) => p >= 0.5).length + "/" + rows.length,
    "mean length", m(rows.map((r) => r.seq.length)).toFixed(0), "mean perplexity", m(rows.map((r) => r.ppl)).toFixed(1),
    "mean hydropathy", m(rows.map((r) => m(Array.from(r.seq, (a) => KD[a])))).toFixed(2));
  if (temp !== 1) console.log("   e.g.", rows[0].seq.slice(0, 70));
  out.push({ tag, temperature: temp, n: rows.length, membrane: pm.filter((p) => p >= 0.5).length,
             probs: pm.map((p) => +p.toFixed(3)), length: +m(rows.map((r) => r.seq.length)).toFixed(0),
             perplexity: +m(rows.map((r) => r.ppl)).toFixed(1),
             hydropathy: +m(rows.map((r) => m(Array.from(r.seq, (a) => KD[a])))).toFixed(2) });
}
fs.writeFileSync(here + "data/tag_experiment.json", JSON.stringify(out, null, 1));
console.log("wrote data/tag_experiment.json");
