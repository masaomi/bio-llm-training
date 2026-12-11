/* Mini protein language model: inference in plain JavaScript.
 *
 * This file is a port of `forward` in ../model.py. No library, no server:
 * the weights arrive as base64 text in weights.js and everything below is
 * ordinary loops over Float32Array. Works in a browser (file://) and in Node.
 */
(function (G) {
  "use strict";

  // ---- weights: base64 -> float16 -> Float32Array ----------------------------------
  function halfToFloat(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  function decodeTensor(b64) {
    const bin = atob(b64), n = bin.length >> 1, out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = halfToFloat(bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8));
    return out;
  }

  // ---- building blocks -----------------------------------------------------------
  // y[t] = W x[t] + b   (W is stored row-major as [nOut][nIn], like torch.nn.Linear)
  function linear(x, T, nIn, W, b, nOut) {
    const y = new Float32Array(T * nOut);
    for (let t = 0; t < T; t++) {
      const xo = t * nIn, yo = t * nOut;
      for (let o = 0; o < nOut; o++) {
        let s = b[o];
        const wo = o * nIn;
        for (let i = 0; i < nIn; i++) s += x[xo + i] * W[wo + i];
        y[yo + o] = s;
      }
    }
    return y;
  }
  function layerNorm(x, T, D, gain, bias) {
    const y = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      const o = t * D;
      let mean = 0, v = 0;
      for (let i = 0; i < D; i++) mean += x[o + i];
      mean /= D;
      for (let i = 0; i < D; i++) { const c = x[o + i] - mean; v += c * c; }
      const inv = 1 / Math.sqrt(v / D + 1e-5);
      for (let i = 0; i < D; i++) y[o + i] = (x[o + i] - mean) * inv * gain[i] + bias[i];
    }
    return y;
  }
  const GELU_C = Math.sqrt(2 / Math.PI);
  function gelu(x) {
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      x[i] = 0.5 * v * (1 + Math.tanh(GELU_C * (v + 0.044715 * v * v * v)));
    }
    return x;
  }
  function softmax(logits, temperature) {
    const t = temperature || 1, p = new Float32Array(logits.length);
    let m = -Infinity, z = 0;
    for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i];
    for (let i = 0; i < logits.length; i++) { p[i] = Math.exp((logits[i] - m) / t); z += p[i]; }
    for (let i = 0; i < p.length; i++) p[i] /= z;
    return p;
  }

  // ---- the model -------------------------------------------------------------------
  class MiniLM {
    constructor(tensors, config, causal) {
      this.w = {};
      for (const k in tensors) this.w[k] = tensors[k].array || decodeTensor(tensors[k].data);
      this.cfg = config;
      this.causal = causal;
    }

    /* ids: array of token ids. Returns
     *   logits  Float32Array [T * vocab]
     *   hidden  Float32Array [T * d]          (the embeddings of nb02)
     *   atts    atts[layer][head] = Float32Array [T * T], row = query, column = key
     */
    forward(ids) {
      const { d: D, heads: H, layers: L, vocab: V } = this.cfg, w = this.w;
      const T = ids.length, dh = D / H, scale = 1 / Math.sqrt(dh);
      let x = new Float32Array(T * D);
      for (let t = 0; t < T; t++)
        for (let i = 0; i < D; i++) x[t * D + i] = w["tok.weight"][ids[t] * D + i] + w["pos.weight"][t * D + i];

      const atts = [];
      for (let l = 0; l < L; l++) {
        const p = "blocks." + l + ".";
        // -- self-attention --
        const qkv = linear(layerNorm(x, T, D, w[p + "ln1.weight"], w[p + "ln1.bias"]), T, D, w[p + "qkv.weight"], w[p + "qkv.bias"], 3 * D);
        const ctx = new Float32Array(T * D), layerAtt = [];
        for (let h = 0; h < H; h++) {
          const att = new Float32Array(T * T), row = new Float32Array(T);
          for (let i = 0; i < T; i++) {
            const last = this.causal ? i : T - 1; // <- encoder vs decoder: who may I look at?
            const qo = i * 3 * D + h * dh;
            let m = -Infinity;
            for (let j = 0; j <= last; j++) {
              const ko = j * 3 * D + D + h * dh;
              let s = 0;
              for (let c = 0; c < dh; c++) s += qkv[qo + c] * qkv[ko + c];
              row[j] = s * scale;
              if (row[j] > m) m = row[j];
            }
            let z = 0;
            for (let j = 0; j <= last; j++) { row[j] = Math.exp(row[j] - m); z += row[j]; }
            for (let j = 0; j <= last; j++) {
              const a = row[j] / z, vo = j * 3 * D + 2 * D + h * dh;
              att[i * T + j] = a;
              for (let c = 0; c < dh; c++) ctx[i * D + h * dh + c] += a * qkv[vo + c];
            }
          }
          layerAtt.push(att);
        }
        atts.push(layerAtt);
        const a = linear(ctx, T, D, w[p + "proj.weight"], w[p + "proj.bias"], D);
        for (let i = 0; i < x.length; i++) x[i] += a[i];
        // -- feed-forward --
        const f1 = gelu(linear(layerNorm(x, T, D, w[p + "ln2.weight"], w[p + "ln2.bias"]), T, D, w[p + "fc1.weight"], w[p + "fc1.bias"], 4 * D));
        const f2 = linear(f1, T, 4 * D, w[p + "fc2.weight"], w[p + "fc2.bias"], D);
        for (let i = 0; i < x.length; i++) x[i] += f2[i];
      }
      const hidden = layerNorm(x, T, D, w["ln.weight"], w["ln.bias"]);
      const logits = linear(hidden, T, D, w["tok.weight"], w["bias"], V); // tied output layer
      return { logits, hidden, atts, T };
    }

    /* Generation, one token at a time. The keys and values of earlier tokens are
     * kept in a cache, so each new token costs one position, not a full forward pass. */
    startGeneration() {
      const { d: D, layers: L, maxLen } = this.cfg;
      return { t: 0, k: Array.from({ length: L }, () => new Float32Array(maxLen * D)), v: Array.from({ length: L }, () => new Float32Array(maxLen * D)) };
    }
    step(state, id) {
      const { d: D, heads: H, layers: L, vocab: V } = this.cfg, w = this.w;
      const t = state.t, dh = D / H, scale = 1 / Math.sqrt(dh);
      let x = new Float32Array(D);
      for (let i = 0; i < D; i++) x[i] = w["tok.weight"][id * D + i] + w["pos.weight"][t * D + i];
      const row = new Float32Array(t + 1);
      for (let l = 0; l < L; l++) {
        const p = "blocks." + l + ".";
        const qkv = linear(layerNorm(x, 1, D, w[p + "ln1.weight"], w[p + "ln1.bias"]), 1, D, w[p + "qkv.weight"], w[p + "qkv.bias"], 3 * D);
        const K = state.k[l], Vv = state.v[l];
        for (let i = 0; i < D; i++) { K[t * D + i] = qkv[D + i]; Vv[t * D + i] = qkv[2 * D + i]; }
        const ctx = new Float32Array(D);
        for (let h = 0; h < H; h++) {
          let m = -Infinity, z = 0;
          for (let j = 0; j <= t; j++) {
            let s = 0;
            for (let c = 0; c < dh; c++) s += qkv[h * dh + c] * K[j * D + h * dh + c];
            row[j] = s * scale;
            if (row[j] > m) m = row[j];
          }
          for (let j = 0; j <= t; j++) { row[j] = Math.exp(row[j] - m); z += row[j]; }
          for (let j = 0; j <= t; j++) {
            const a = row[j] / z;
            for (let c = 0; c < dh; c++) ctx[h * dh + c] += a * Vv[j * D + h * dh + c];
          }
        }
        const a = linear(ctx, 1, D, w[p + "proj.weight"], w[p + "proj.bias"], D);
        for (let i = 0; i < D; i++) x[i] += a[i];
        const f1 = gelu(linear(layerNorm(x, 1, D, w[p + "ln2.weight"], w[p + "ln2.bias"]), 1, D, w[p + "fc1.weight"], w[p + "fc1.bias"], 4 * D));
        const f2 = linear(f1, 1, 4 * D, w[p + "fc2.weight"], w[p + "fc2.bias"], D);
        for (let i = 0; i < D; i++) x[i] += f2[i];
      }
      state.t = t + 1;
      return linear(layerNorm(x, 1, D, w["ln.weight"], w["ln.bias"]), 1, D, w["tok.weight"], w["bias"], V);
    }
  }

  // ---- tokenizer (same table as model.py) -------------------------------------------
  function makeTokenizer(vocab, nSpecial) {
    const stoi = {};
    vocab.forEach((t, i) => (stoi[t] = i));
    return {
      vocab, nSpecial, stoi,
      clean: (s) => s.toUpperCase().replace(/[^ACDEFGHIKLMNPQRSTVWY]/g, ""),
      encode: (seq, first) => [stoi[first || "<cls>"]].concat(Array.from(seq, (a) => stoi[a]), [stoi["<eos>"]]),
    };
  }

  G.MiniLM = { MiniLM, makeTokenizer, softmax, decodeTensor };
})(typeof globalThis !== "undefined" ? globalThis : window);
