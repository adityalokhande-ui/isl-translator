/* ISL letters add-on for the SignSpeak (ASL) page.
 *
 * Load order in the page:  hands.js ... gesture-classifier.js -> ort.min.js -> isl-letters.js -> app.js
 * It leaves ASL classification untouched. At load time it
 *   1. wraps the global GestureClassifier so classify() can hand over to a trained ISL image model,
 *   2. patches Hands.prototype so ISL mode can use two hands and see the full result (incl. the video frame),
 *   3. injects an ASL | ISL switch, an ISL letter guide and a small tuning panel.
 * app.js draws every detected hand (its original ASL mode still has maxNumHands=1).
 * ASL mode is the untouched original classifier. ISL mode returns results in the SAME shape, so the
 * transcript, speech, practice mode, history and stats all work unchanged.
 */
(function (root) {
  'use strict';

  const IMG = 160;
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];
  const ORT_VERSION = '1.17.3';
  // Bump when the JS, model or labels change so browsers do not keep an old cached ONNX file.
  const ASSET_VERSION = '20261219a';

  // ISL A-Z reference guide (photos live in web/isl_guide/<letter>.jpg).
  const ISL_GUIDE = [
    { l: 'A', hands: 2, desc: 'Both hands in fists, thumbs up; touch the thumb tips together in the centre.' },
    { l: 'B', hands: 2, desc: 'Both hands curve inward, fingertips touching to form a heart/loop shape.' },
    { l: 'C', hands: 1, desc: 'One hand: index finger and thumb curved apart to form a "C"; other fingers curled.' },
    { l: 'D', hands: 2, desc: 'One hand points its index finger up; the other hand curves thumb and index finger to meet its tip.' },
    { l: 'E', hands: 2, desc: 'Both hands: index fingers extended and brought together at an angle, other fingers curled.' },
    { l: 'F', hands: 2, desc: 'One hand held vertical with fingers down, resting on the open hand below.' },
    { l: 'G', hands: 2, desc: 'Both hands in fists, stacked one above the other.' },
    { l: 'H', hands: 2, desc: 'One hand flat, palm up; the other flat hand placed across it, fingers sideways.' },
    { l: 'I', hands: 1, desc: 'One hand with index finger extended upward (angled), other fingers curled.' },
    { l: 'J', hands: 2, desc: 'One hand makes an L-like shape (thumb up, index out) with the other hand closed in a fist above it.' },
    { l: 'K', hands: 2, desc: 'One index finger points up; the other hand\'s index finger points down to meet it.' },
    { l: 'L', hands: 1, desc: 'One hand: index finger up and thumb out to the side, forming an "L".' },
    { l: 'M', hands: 2, desc: 'One hand flat and horizontal, palm down; the other hand\'s index finger points up to touch it.' },
    { l: 'N', hands: 2, desc: 'One hand flat and horizontal, palm up; the other hand\'s index finger points up to touch it.' },
    { l: 'O', hands: 1, desc: 'One hand: fingertips curve in to meet the thumb, forming an "O" circle.' },
    { l: 'P', hands: 2, desc: 'One hand makes a ring with thumb and index finger; the other index finger points up below it.' },
    { l: 'Q', hands: 2, desc: 'One hand gives a thumbs-up; the other hand touches the thumb tip with thumb and index finger.' },
    { l: 'R', hands: 2, desc: 'One hand open, palm up; the other hand\'s index finger points up to touch its palm.' },
    { l: 'S', hands: 2, desc: 'One hand\'s index finger points sideways; the other hand\'s thumb points up to meet it.' },
    { l: 'T', hands: 2, desc: 'One index finger points sideways; the other index finger points up to touch it, forming a "T".' },
    { l: 'U', hands: 1, desc: 'One hand: thumb and little finger extended, the other three fingers curled in.' },
    { l: 'V', hands: 1, desc: 'One hand: index and middle fingers raised in a "V", other fingers curled.' },
    { l: 'W', hands: 2, desc: 'Both hands open with fingers spread, placed over one another with fingers crossing.' },
    { l: 'X', hands: 2, desc: 'Both hands in fists, index fingers extended and crossed in an "X".' },
    { l: 'Y', hands: 2, desc: 'Both hands: thumb and index finger extended, crossing to form a "Y".' },
    { l: 'Z', hands: 2, desc: 'One hand upright with fingers together; the other index finger points sideways into its palm.' },
  ];

  function islGuideHtml() {
    const items = ISL_GUIDE.map((item) =>
      '<div class="guide-item isl-guide-item">' +
        '<img src="isl_guide/' + item.l.toLowerCase() + '.jpg" alt="ISL letter ' + item.l + '" loading="lazy">' +
        '<span class="guide-letter">' + item.l + '</span>' +
        '<span class="guide-desc"><b>' + (item.hands === 2 ? 'Both hands' : 'One hand') + '</b><br>' + item.desc + '</span>' +
      '</div>').join('');
    return '<div class="isl-guide-note">Indian Sign Language (ISL) A&ndash;Z reference signs. ' +
      'Most letters need both hands in view; the photos show the target pose.</div>' + items;
  }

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

  // 160x160 RGBA pixels -> NCHW float32, ImageNet-normalised (same as letters_data.py).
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

  const EMPTY = () => ({ letter: null, confidence: 0, fingerStates: null, stable: false, allCandidates: [], belowThreshold: false });
  // ISL signs often have touching/curled hands (e.g. B), which the default 0.7 palm threshold misses.
  // Full model complexity also detects two hands much more reliably than the lite model.
  // Applied only while ISL mode is active; ASL's original options are saved and restored on switch back.
  const ISL_HANDS = { maxNumHands: 2, modelComplexity: 1, minDetectionConfidence: 0.3, minTrackingConfidence: 0.3 };

  class ISLClassifier {
    constructor(cfg) {
      this.cfg = Object.assign({ pad: 0.3, flipX: false, threshold: 0.4, hold: 5 }, cfg || {});
      this.labels = null;
      this.run = null;                 // async (Float32Array) => logits array; set by load() or by tests
      this.busy = false;
      this._countedStable = false;
      this.tracker = new StabilityTracker(this.cfg.hold, 700);
      this.last = EMPTY();
      this.letterStats = {};
      for (let i = 65; i <= 90; i++) this.letterStats[String.fromCharCode(i)] = { attempts: 0, recognized: 0 };
      this.total = 0;
      this.onPreview = null;           // (canvas) => void, for the tuning panel
      this.errors = 0;
      this.handCount = 0;
    }
    get ready() { return !!(this.run && this.labels); }

    async load(modelUrl, labelsUrl) {
      const ort = root.ort;
      if (!ort) throw new Error('onnxruntime-web not loaded');
      ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
      ort.env.wasm.numThreads = 1;
      const labelsJson = await (await fetch(labelsUrl, { cache: 'no-store' })).json();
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
      const topIsLetter = d.bestLabel !== 'no_sign';
      const topLetter = topIsLetter ? d.bestLabel.toUpperCase() : null;
      // Track the top candidate even when it is below the confidence threshold, so the page can
      // show "L 46%" (pending) instead of going blank. A result only becomes stable - and is only
      // appended to the text by app.js - when its confidence reaches cfg.threshold. Keeping the
      // tracker on the top letter also stops one low-confidence frame from resetting a hold.
      const s = this.tracker.update(topLetter, now);
      if (!s.stable) this._countedStable = false;
      const confident = topIsLetter && d.confidence >= this.cfg.threshold;
      const stable = s.stable && confident;
      const letter = stable ? topLetter : null;
      if (stable && !this._countedStable) {     // count a recognition once per hold
        this._countedStable = true;
        this.total++;
        if (this.letterStats[letter]) this.letterStats[letter].recognized++;
      }
      this.last = {
        letter, pendingLetter: s.pendingLetter, stable,
        confidence: d.confidence, fingerStates: null, allCandidates: d.top3,
        noSign: !topIsLetter, belowThreshold: topIsLetter && !confident,
      };
      return this.last;
    }

    // Synchronous, like the ASL classifier: returns the latest finished reading and starts the next one.
    classify(results) {
      if (!this.ready || !results || !results.multiHandLandmarks || !results.multiHandLandmarks.length) {
        this.handCount = 0;
        return this.last = EMPTY();
      }
      this.handCount = results.multiHandLandmarks.length;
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
    resetStats() { this.total = 0; this._countedStable = false; for (const k in this.letterStats) this.letterStats[k] = { attempts: 0, recognized: 0 }; }
  }

  const api = { IMG, ISL_HANDS, ISL_GUIDE, ASSET_VERSION, islGuideHtml, handsBox, squareCrop, tensorFromRGBA, softmax, decide, StabilityTracker, ISLClassifier, ORT_VERSION };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof root.document === 'undefined') return;   // Node: tests only

  // ───────────────────────── browser glue ─────────────────────────
  const state = { mode: 'ASL', lastResults: null, hands: null, handOpts: null, isl: new ISLClassifier(), hooked: { hands: false, classifier: false }, guideSaved: false, aslGuideHtml: '', aslGuideLabel: '' };
  root.__islState = state;

  // 1. Hands hook: two hands in ISL mode + access to the full result.
  try {
    const H = (typeof Hands !== 'undefined') ? Hands : root.Hands;
    const p = H && H.prototype;
    if (p && typeof p.setOptions === 'function' && typeof p.onResults === 'function') {
      const origSet = p.setOptions, origOn = p.onResults;
      p.setOptions = function (o) {
        state.hands = this;
        state.handOpts = Object.assign({}, o);   // remember modelComplexity/confidence thresholds
        const eff = Object.assign({}, o, state.mode === 'ISL' ? ISL_HANDS : null);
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

  // Swap the guide tab between the original ASL guide and the ISL photo guide.
  function applyGuideForMode(mode) {
    const d = root.document;
    const guide = d.getElementById('letter-guide');
    if (!guide) return;
    const tab = d.querySelector('.tab-btn[data-tab="tab-guide"]');
    if (mode === 'ISL') {
      if (!state.guideSaved) {
        state.aslGuideHtml = guide.innerHTML;
        state.aslGuideLabel = tab ? tab.textContent : '';
        state.guideSaved = true;
      }
      guide.classList.add('isl-guide');
      guide.innerHTML = islGuideHtml();
      if (tab) tab.textContent = '📖 ISL Letter Guide (A-Z)';
    } else if (state.guideSaved) {
      guide.classList.remove('isl-guide');
      guide.innerHTML = state.aslGuideHtml;
      if (tab && state.aslGuideLabel) tab.textContent = state.aslGuideLabel;
    }
  }

  async function setMode(mode) {
    state.mode = mode;
    applyGuideForMode(mode);
    root.document.querySelectorAll('.isl-lang-btn').forEach((b) => {
      const on = b.dataset.lang === mode;
      b.style.background = on ? '#00f5d4' : 'transparent'; b.style.color = on ? '#06121a' : '#cfd6df';
    });
    root.document.body.classList.toggle('isl-mode', mode === 'ISL');
    root.document.getElementById('isl-tune').style.display = mode === 'ISL' ? 'block' : 'none';
    if (state.hands) { try { state.hands.setOptions(Object.assign({}, state.handOpts || {}, { maxNumHands: mode === 'ISL' ? 2 : 1 })); } catch (e) { /* ignore */ } }
    if (mode === 'ISL' && !state.isl.ready) {
      setStatus('loading ISL model…');
      try {
        await state.isl.load(`isl_model/isl_model.onnx?v=${ASSET_VERSION}`, `isl_model/class_labels.json?v=${ASSET_VERSION}`);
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
    const style = d.createElement('style');
    style.textContent = 'body.isl-mode #finger-states{display:none!important}' +   // ASL finger chips do not apply to ISL crops
      '#letter-guide.isl-guide{grid-template-columns:repeat(auto-fill,minmax(240px,1fr))}' +
      '.isl-guide-note{grid-column:1/-1;font-size:12px;color:#9aa4b2;padding:2px 2px 6px;line-height:1.45}' +
      '.isl-guide-item{align-items:flex-start}' +
      '.isl-guide-item img{width:56px;height:56px;flex:none;object-fit:cover;border-radius:8px;background:#0b1420;border:1px solid rgba(255,255,255,.10)}' +
      '.isl-guide-item .guide-letter{min-width:20px}' +
      '.isl-guide-item .guide-desc b{color:#00f5d4;font-weight:600}' +
      '@media(max-width:768px){#letter-guide.isl-guide{grid-template-columns:1fr}}';
    d.head.appendChild(style);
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
      '<label>Crop padding <input id="isl-pad" type="range" min="0" max="1.5" step="0.05" value="0.3"> <b id="isl-pad-v">0.30</b></label>' +
      '<label>Min confidence <input id="isl-thr" type="range" min="0.3" max="0.95" step="0.05" value="0.4"> <b id="isl-thr-v">0.40</b></label>' +
      '<label><input id="isl-flip" type="checkbox"> Mirror input</label>' +
      '<span id="isl-top3"></span><span id="isl-hands" style="color:#9aa4b2"></span></div>' +
      '<div style="margin-top:6px;color:#9aa4b2">The small box is exactly what the model sees. Default padding is 0.30; lower it to 0.20 if the hand is cut off at the frame edge or looks small, raise it to include more background. ' +
      'The top guess is shown even below the confidence threshold (pulsing); only guesses at or above the threshold held for a few frames become stable and are added to the text. ' +
      'Most ISL letters need both hands: both detected hands are drawn on the video and included in the crop. No-sign frames are reported as no_sign instead of a letter.</div>';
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
      if (t && state.mode === 'ISL') {
        const last = state.isl.last;
        t.textContent = last.noSign ? 'model: no_sign' :
          (last.allCandidates || []).map((c) => `${c.letter} ${Math.round(c.confidence * 100)}%`).join('  ') +
          (last.belowThreshold ? `  (below ${Math.round(state.isl.cfg.threshold * 100)}% threshold)` : '');
      }
      const h = d.getElementById('isl-hands');
      if (h && state.mode === 'ISL') {
        const n = Math.min(2, state.isl.handCount || 0);
        h.textContent = n === 2 ? 'Hands: 2/2 ✓' : n === 1 ? 'Hands: 1/2 — show 2nd hand for two-hand signs' : 'Hands: 0/2';
      }
    }, 200);
    setMode('ASL');
    if (!state.hooked.hands || !state.hooked.classifier) setStatus('ISL add-on hooks failed (see console)', true);
  }
  if (root.document.readyState === 'loading') root.document.addEventListener('DOMContentLoaded', buildUI); else buildUI();
})(typeof window !== 'undefined' ? window : globalThis);
