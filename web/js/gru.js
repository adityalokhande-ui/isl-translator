/* Pure-JS GRU classifier runner for the JSON exported by training/benchmark.py (export_gru_json).
 * Architecture: Linear(F->H) + ReLU -> GRU(H) (last step) -> Linear(H->C).
 * Gate order and equations follow PyTorch's nn.GRU (r, z, n). */
(function (root) {
  const flat = (rows) => Float64Array.from(rows.flat());
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));

  class GRURunner {
    constructor(m) {
      this.m = m; this.H = m.hidden; this.F = m.feature_dim; this.T = m.T; this.labels = m.labels;
      this.mean = Float64Array.from(m.mean); this.std = Float64Array.from(m.std);
      this.inpW = flat(m.inp_w); this.inpB = Float64Array.from(m.inp_b);
      this.wIh = flat(m.w_ih); this.wHh = flat(m.w_hh);
      this.bIh = Float64Array.from(m.b_ih); this.bHh = Float64Array.from(m.b_hh);
      this.outW = flat(m.out_w); this.outB = Float64Array.from(m.out_b);
    }

    logits(seq) {
      const { H, F } = this;
      let h = new Float64Array(H);
      const u = new Float64Array(H), gi = new Float64Array(3 * H), gh = new Float64Array(3 * H), x = new Float64Array(F);
      for (let t = 0; t < seq.length; t++) {
        for (let k = 0; k < F; k++) x[k] = (seq[t][k] - this.mean[k]) / this.std[k];
        for (let i = 0; i < H; i++) {
          let s = this.inpB[i];
          for (let k = 0; k < F; k++) s += this.inpW[i * F + k] * x[k];
          u[i] = s > 0 ? s : 0;
        }
        for (let i = 0; i < 3 * H; i++) {
          let a = this.bIh[i], b = this.bHh[i];
          for (let k = 0; k < H; k++) { a += this.wIh[i * H + k] * u[k]; b += this.wHh[i * H + k] * h[k]; }
          gi[i] = a; gh[i] = b;
        }
        const nh = new Float64Array(H);
        for (let i = 0; i < H; i++) {
          const r = sigmoid(gi[i] + gh[i]);
          const z = sigmoid(gi[H + i] + gh[H + i]);
          const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
          nh[i] = (1 - z) * n + z * h[i];
        }
        h = nh;
      }
      const C = this.labels.length, out = new Float64Array(C);
      for (let c = 0; c < C; c++) {
        let s = this.outB[c];
        for (let k = 0; k < H; k++) s += this.outW[c * H + k] * h[k];
        out[c] = s;
      }
      return out;
    }

    predict(seq) {
      const lg = this.logits(seq);
      const mx = Math.max(...lg);
      const ex = Array.from(lg, (v) => Math.exp(v - mx));
      const sum = ex.reduce((a, b) => a + b, 0);
      const probs = ex.map((v) => v / sum);
      const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]);
      return { label: this.labels[order[0]], confidence: probs[order[0]],
               top3: order.slice(0, 3).map((i) => ({ label: this.labels[i], p: probs[i] })), probs };
    }

    /* Compare against the logits stored by the exporter (computed by PyTorch itself). */
    selfCheck(tol = 1e-3) {
      if (!this.m.check) return { ok: null, reason: 'no check vector in file' };
      const lg = this.logits(this.m.check.input);
      const err = Math.max(...Array.from(lg, (v, i) => Math.abs(v - this.m.check.logits[i])));
      return { ok: err < tol, maxAbsError: err };
    }
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = { GRURunner }; else root.GRURunner = GRURunner;
})(typeof self !== 'undefined' ? self : this);
