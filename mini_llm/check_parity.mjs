// Does the JavaScript model compute the same numbers as PyTorch?
//   node check_parity.mjs          (after python export.py)
import fs from "node:fs";
import vm from "node:vm";

const here = new URL(".", import.meta.url).pathname;
for (const f of ["app/weights.js", "app/model.js"]) vm.runInThisContext(fs.readFileSync(here + f, "utf8"), { filename: f });
const B = globalThis.MINI_LLM, { MiniLM, makeTokenizer } = globalThis.MiniLM;
const ref = JSON.parse(fs.readFileSync(here + "data/reference.json", "utf8"));
const cfg = B.config, tok = makeTokenizer(cfg.tokens, cfg.nSpecial), D = cfg.d;

let worst = 0, failed = false;
function compare(name, got, want, tol) {
  let m = 0;
  if (got.length !== want.length) { console.log("FAIL", name, "length", got.length, want.length); failed = true; return; }
  for (let i = 0; i < want.length; i++) m = Math.max(m, Math.abs(got[i] - want[i]));
  worst = Math.max(worst, m);
  if (!(m <= tol)) failed = true;
  console.log(m <= tol ? "ok  " : "FAIL", name.padEnd(34), "max abs difference", m.toExponential(2));
}

// encoder: logits, embeddings, one attention head
const enc = new MiniLM(B.encoder, cfg, false), ids = tok.encode(ref.seq);
let t0 = performance.now();
const e = enc.forward(ids);
const encMs = performance.now() - t0;
compare("encoder logits", e.logits, ref.encoder_logits, 2e-3);
compare("encoder embeddings", e.hidden, ref.encoder_hidden, 2e-3);
compare("encoder attention (layer 4, head 3)", e.atts[3][2], ref.encoder_att_l3_h2, 1e-4);

// sequence embedding -> classifier probability -> PCA position (what app.js does)
const L = ref.seq.length, emb = new Float32Array(D), P = B.probe;
for (let t = 1; t <= L; t++) for (let i = 0; i < D; i++) emb[i] += e.hidden[t * D + i] / L;
compare("protein embedding", emb, ref.embedding, 2e-3);
let logit = P.intercept;
for (let i = 0; i < D; i++) logit += (P.coef[i] * (emb[i] - P.mean[i])) / P.scale[i];
compare("classifier probability", [1 / (1 + Math.exp(-logit))], [ref.prob], 2e-3);
compare("PCA position", B.pca.components.map((c) => c.reduce((s, v, i) => s + v * (emb[i] - B.pca.mean[i]), 0)), ref.pca_xy, 5e-3);

// decoder: full forward pass, then the token-by-token path with the key/value cache
const dec = new MiniLM(B.decoder, cfg, true), dids = tok.encode(ref.seq, "<memb>");
const d = dec.forward(dids);
compare("decoder logits", d.logits, ref.decoder_logits, 2e-3);
compare("decoder attention (layer 1, head 2)", d.atts[0][1], ref.decoder_att_l0_h1, 1e-4);
const st = dec.startGeneration(), stepped = [];
t0 = performance.now();
for (const id of dids) stepped.push(...dec.step(st, id));
const stepMs = (performance.now() - t0) / dids.length;
compare("decoder, token by token (cache)", stepped, ref.decoder_logits, 2e-3);

console.log(`\n${ref.seq.length} residues: encoder forward ${encMs.toFixed(0)} ms, generation ${stepMs.toFixed(2)} ms per token`);
console.log(failed ? "PARITY CHECK FAILED" : `all checks passed (worst difference ${worst.toExponential(2)})`);
process.exit(failed ? 1 : 0);
