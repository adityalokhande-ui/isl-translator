/* ISL letters add-on for the SignSpeak (ASL) page.
 *
 * Load order in the page:  hands.js ... gesture-classifier.js -> ort.min.js -> isl-letters.js -> app.js
 * It edits NO ASL file. At load time it
 *   1. wraps the global GestureClassifier so classify() can hand over to a trained ISL image model,
 *   2. patches Hands.prototype so ISL mode can use two hands and see the full result (incl. the video frame),
 *   3. injects an ASL | ISL switch and a small tuning panel.
 * ASL mode is the untouched original classifier. ISL mode returns results in the SAME shape, so the
 * transcript, speech, practice mode, history and stats all work unchanged.
 */
(function (root) {
  'use strict';

  const IMG = 224;
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];
  const ORT_VERSION = '1.17.3';

  // ───────────────────────── pure helpers (unit-tested in Node) ─────────────────────────
  function handsBox(allHands) {
    if (!allHands || !allHands.length) return null;
    let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
    for (const hand of allHands) {
      for (const p of hand) {
        x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y);
        x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y);
      }
    }
    return { x0, y0, x1, y1 };
  }

  // Square crop around the hand box, padded, clamped inside the image.
  function squareCrop(box, w, h, pad) {
    const bw = (box.x1 - box.x0) * w, bh = (box.y1 - box.y0) * h;
    const cx = ((box.x0 + box.x1) / 2) * w, cy = ((box.y0 + box.y1) / 2) * h;
    let side = Math.max(bw, bh) * (1 + 2 * pad);
    side = Math.max(32, Math.min(side, Math.min(w, h)));
    const sx = Math.min(Math.max(cx - side / 2, 0), w - side);
    const sy = Math.min(Math.max(cy - side / 2, 0), h - side);
    return { sx, sy, side };
  }

  // 224x224 RGBA pixels -> NCHW float32, ImageNet-normalised (same as train.py).
  function tensorFromRGBA(rgba, flipX) {
    const out = new Float32Array(3 * IMG * IMG);
    const plane = IMG * IMG;
    for (let y = 0; y < IMG; y++) {
      for (let x = 0; x < IMG; x++) {
        const sx = flipX ? IMG - 1 - x : x;
        const i = (y * IMG + sx) * 4;
        const o = y * IMG + x;
        out[o] = (rgba[i] / 255 - MEAN[0]) / STD[0];
        out[plane + o] = (rgba[i + 1] / 255 - MEAN[1]) / STD[1];
        out[2 * plane + o] = (rgba[i + 2] / 255 - MEAN[2]) / STD[2];
      }
    }
    return out;
  }

  function softmax(logits) {
    let m = -Infinity;
    for (const v of logits) if (v > m) m = v;
    const e = Array.from(logits, (v) => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  // labels: array of class names ('a'..'z','no_sign'). Returns best + top3 (letters, upper-case).
  function decide(probs, labels) {
    const ranked = probs.map((p, i) => ({ label: labels[i], confidence: p })).sort((a, b) => b.confidence - a.confidence);
    const best = ranked[0];
    const letters = ranked.filter((r) => r.label !== 'no_sign').slice(0, 3)
      .map((r) => ({ letter: r.label.toUpperCase(), confidence: r.confidence }));
    return { bestLabel: best.label, confidence: best.confidence, top3: letters };
  }

  // Same idea as the ASL classifier: a letter must be held for N consecutive model readings.
  class StabilityTracker {
    constructor(hold, timeoutMs) { this.hold = hold; this.timeoutMs = timeoutMs; this.reset(); }
    reset() { this.letter = null; this.count = 0; this.t = 0; }
    update(letter, now) {
      if (now - this.t > this.timeoutMs) { this.letter = null; this.count = 0; }
      this.t = now;
      if (!letter) { this.letter = null; this.count = 0; return { letter: null, pendingLetter: null, stable: false }; }
      if (letter === this.letter) this.count++; else { this.letter = letter; this.count = 1; }
      const stable = this.count >= this.hold;
      return { letter: stable ? letter : null, pendingLetter: letter, stable };
    }
  }

  const EMPTY = () => ({ letter: null, confidence: 0, fingerStates: null, stable: false, allCandidates: [] });

  class ISLClassifier {
    constructor(cfg) {
      this.cfg = Object.assign({ pad: 0.6, flipX: false, threshold: 0.6, hold: 5 }, cfg || {});
      this.labels = null;
      this.run = null;                 // async (Float32Array) => logits array; set by load() or by tests
      this.busy = false;
      this.tracker = new StabilityTracker(this.cfg.hold, 700);
      this.last = EMPTY();
      this.letterStats = {};
      for (let i = 65; i <= 90; i++) this.letterStats[String.fromCharCode(i)] = { attempts: 0, recognized: 0 };
      this.total = 0;
      this.onPreview = null;           // (canvas) => void, for the tuning panel
      this.errors = 0;
    }
    get ready() { return !!(this.run && this.labels); }

    async load(modelUrl, labelsUrl) {
      const ort = root.ort;
      if (!ort) throw new Error('onnxruntime-web not loaded');
      ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
      ort.env.wasm.numThreads = 1;
      const labelsJson = await (await fetch(labelsUrl)).json();
      this.labels = Object.keys(labelsJson).sort((a, b) => a - b).map((k) => labelsJson[k]);
      const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
      const inName = session.inputNames[0];
      this.run = async (data) => {
        const out = await session.run({ [inName]: new ort.Tensor('float32', data, [1, 3, IMG, IMG]) });
        return Array.from(out[session.outputNames[0]].data);
      };
    }

    // Build the model input from a MediaPipe result (needs results.image + landmarks).
    prepare(results) {
      const box = handsBox(results.multiHandLandmarks);
      const img = results.image;
      const w = img.width || img.videoWidth, h = img.height || img.videoHeight;
      const c = squareCrop(box, w, h, this.cfg.pad);
      if (!this.canvas) { this.canvas = root.document.createElement('canvas'); this.canvas.width = this.canvas.height = IMG; }
      const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(img, c.sx, c.sy, c.side, c.side, 0, 0, IMG, IMG);
      if (this.onPreview) this.onPreview(this.canvas, this.cfg.flipX);
      return tensorFromRGBA(ctx.getImageData(0, 0, IMG, IMG).data, this.cfg.flipX);
    }

    onLogits(logits, now) {
      const d = decide(softmax(logits), this.labels);
      const isLetter = d.bestLabel !== 'no_sign' && d.confidence >= this.cfg.threshold;
      const letter = isLetter ? d.bestLabel.toUpperCase() : null;
      const s = this.tracker.update(letter, now);
      if (s.stable && this.last.stable !== true) {      // count a recognition once per hold
        this.total++;
        if (this.letterStats[s.letter]) this.letterStats[s.letter].recognized++;
      }
      this.last = {
        letter: s.letter, pendingLetter: s.pendingLetter, stable: s.stable,
        confidence: d.confidence, fingerStates: null, allCandidates: d.top3,
        noSign: d.bestLabel === 'no_sign',
      };
      return this.last;
    }

    // Synchronous, like the ASL classifier: returns the latest finished reading and starts the next one.
    classify(results) {
      if (!this.ready || !results || !results.multiHandLandmarks || !results.multiHandLandmarks.length) return this.last = EMPTY();
      if (!this.busy) {
        this.busy = true;
        let data;
        try { data = this.prepare(results); } catch (e) { this.busy = false; this.errors++; console.warn('ISL prepare failed', e); return this.last; }
        this.run(data)
          .then((logits) => this.onLogits(logits, Date.now()))
          .catch((e) => { this.errors++; console.warn('ISL inference failed', e); })
          .finally(() => { this.busy = false; });
      }
      return this.last;
    }
    getStats() { return { total: this.total, perLetter: Object.assign({}, this.letterStats) }; }
    resetStats() { this.total = 0; for (const k in this.letterStats) this.letterStats[k] = { attempts: 0, recognized: 0 }; }
  }

  const api = { IMG, handsBox, squareCrop, tensorFromRGBA, softmax, decide, StabilityTracker, ISLClassifier, ORT_VERSION };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof root.document === 'undefined') return;   // Node: tests only

  // ───────────────────────── browser glue ─────────────────────────
  const state = { mode: 'ASL', lastResults: null, hands: null, isl: new ISLClassifier(), hooked: { hands: false, classifier: false } };
  root.__islState = state;

  // 1. Hands hook: two hands in ISL mode + access to the full result.
  try {
    const H = (typeof Hands !== 'undefined') ? Hands : root.Hands;
    const p = H && H.prototype;
    if (p && typeof p.setOptions === 'function' && typeof p.onResults === 'function') {
      const origSet = p.setOptions, origOn = p.onResults;
      p.setOptions = function (o) {
        state.hands = this;
        const eff = Object.assign({}, o);
        if (state.mode === 'ISL') eff.maxNumHands = 2;
        return origSet.call(this, eff);
      };
      p.onResults = function (cb) {
        return origOn.call(this, function (r) { state.lastResults = r; return cb(r); });
      };
      state.hooked.hands = true;
    }
  } catch (e) { console.warn('ISL add-on: Hands hook failed', e); }

  // 2. Classifier hook.
  try {
    const Orig = GestureClassifier;   // global class from gesture-classifier.js
    class HybridClassifier extends Orig {
      classify(lm) { return state.mode === 'ISL' ? state.isl.classify(state.lastResults) : super.classify(lm); }
      getStats() { return state.mode === 'ISL' ? state.isl.getStats() : super.getStats(); }
      resetStats() { return state.mode === 'ISL' ? state.isl.resetStats() : super.resetStats(); }
    }
    GestureClassifier = HybridClassifier;   // eslint-disable-line no-global-assign
    state.hooked.classifier = (GestureClassifier === HybridClassifier);
  } catch (e) { console.warn('ISL add-on: classifier hook failed', e); }

  // 3. UI.
  function setStatus(msg, bad) {
    const el = root.document.getElementById('isl-status');
    if (el) { el.textContent = msg; el.style.color = bad ? '#ff6b6b' : '#9aa4b2'; }
  }
  async function setMode(mode) {
    state.mode = mode;
    root.document.querySelectorAll('.isl-lang-btn').forEach((b) => {
      const on = b.dataset.lang === mode;
      b.style.background = on ? '#00f5d4' : 'transparent'; b.style.color = on ? '#06121a' : '#cfd6df';
    });
    root.document.getElementById('isl-tune').style.display = mode === 'ISL' ? 'block' : 'none';
    if (state.hands) { try { state.hands.setOptions({ maxNumHands: mode === 'ISL' ? 2 : 1 }); } catch (e) { /* ignore */ } }
    if (mode === 'ISL' && !state.isl.ready) {
      setStatus('loading ISL model…');
      try {
        await state.isl.load('isl_model/isl_model.onnx', 'isl_model/class_labels.json');
        setStatus('ISL model ready');
      } catch (e) {
        console.warn(e);
        setStatus('ISL model missing: put isl_model.onnx + class_labels.json in web/isl_model/', true);
      }
    } else setStatus(mode === 'ISL' ? 'ISL model ready' : 'ASL (original rules)');
  }

  function buildUI() {
    const d = root.document;
    const host = d.querySelector('.header-right');
    if (!host) { console.warn('ISL add-on: .header-right not found'); return; }
    const wrap = d.createElement('div');
    wrap.style.cssText = 'display:flex;align-items:center;gap:6px;margin-right:12px;font-size:12px';
    wrap.innerHTML = '<span style="border:1px solid #334;border-radius:999px;display:inline-flex;overflow:hidden">' +
      '<button class="isl-lang-btn" data-lang="ASL" style="border:0;padding:4px 10px;cursor:pointer;font-weight:600">ASL</button>' +
      '<button class="isl-lang-btn" data-lang="ISL" style="border:0;padding:4px 10px;cursor:pointer;font-weight:600">ISL</button></span>' +
      '<span id="isl-status" style="max-width:260px"></span>';
    host.insertBefore(wrap, host.firstChild);
    wrap.querySelectorAll('.isl-lang-btn').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.lang)));

    const nav = d.querySelector('.mode-bar');
    const tune = d.createElement('div');
    tune.id = 'isl-tune';
    tune.style.cssText = 'display:none;margin:8px 16px;padding:10px;border:1px solid #334;border-radius:10px;font-size:12px;color:#cfd6df';
    tune.innerHTML = '<div style="display:flex;flex-wrap:wrap;gap:16px;align-items:center">' +
      '<canvas id="isl-preview" width="112" height="112" style="border-radius:6px;background:#000"></canvas>' +
      '<label>Crop padding <input id="isl-pad" type="range" min="0" max="1.5" step="0.05" value="0.6"> <b id="isl-pad-v">0.60</b></label>' +
      '<label>Min confidence <input id="isl-thr" type="range" min="0.3" max="0.95" step="0.05" value="0.6"> <b id="isl-thr-v">0.60</b></label>' +
      '<label><input id="isl-flip" type="checkbox"> Mirror input</label>' +
      '<span id="isl-top3"></span></div>' +
      '<div style="margin-top:6px;color:#9aa4b2">The small box is exactly what the model sees. Adjust padding / mirror until it looks like your training images. ISL letters need both hands in view.</div>';
    nav.insertAdjacentElement('afterend', tune);
    const cfg = state.isl.cfg;
    d.getElementById('isl-pad').addEventListener('input', (e) => { cfg.pad = +e.target.value; d.getElementById('isl-pad-v').textContent = cfg.pad.toFixed(2); });
    d.getElementById('isl-thr').addEventListener('input', (e) => { cfg.threshold = +e.target.value; d.getElementById('isl-thr-v').textContent = cfg.threshold.toFixed(2); });
    d.getElementById('isl-flip').addEventListener('change', (e) => { cfg.flipX = e.target.checked; });
    const pv = d.getElementById('isl-preview').getContext('2d');
    state.isl.onPreview = (canvas, flip) => {
      pv.save(); if (flip) { pv.translate(112, 0); pv.scale(-1, 1); }
      pv.drawImage(canvas, 0, 0, 112, 112); pv.restore();
    };
    setInterval(() => {
      const t = d.getElementById('isl-top3');
      if (t && state.mode === 'ISL') t.textContent = state.isl.last.noSign ? 'model: no_sign' :
        (state.isl.last.allCandidates || []).map((c) => `${c.letter} ${Math.round(c.confidence * 100)}%`).join('  ');
    }, 200);
    setMode('ASL');
    if (!state.hooked.hands || !state.hooked.classifier) setStatus('ISL add-on hooks failed (see console)', true);
  }
  if (root.document.readyState === 'loading') root.document.addEventListener('DOMContentLoaded', buildUI); else buildUI();
})(typeof window !== 'undefined' ? window : globalThis);
