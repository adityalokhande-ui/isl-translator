// node tests/test_isl_letters.js   (from the web folder)
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const L = require('../isl-letters.js');

let n = 0; const ok = (name, fn) => { fn(); n++; console.log('ok  ' + name); };

ok('handsBox covers both hands', () => {
  const b = L.handsBox([[{ x: 0.2, y: 0.3 }, { x: 0.4, y: 0.5 }], [{ x: 0.6, y: 0.2 }, { x: 0.8, y: 0.7 }]]);
  assert.deepStrictEqual(b, { x0: 0.2, y0: 0.2, x1: 0.8, y1: 0.7 });
  assert.strictEqual(L.handsBox([]), null);
});

ok('ISL guide has all 26 letters, photos and hand counts', () => {
  assert.strictEqual(L.ISL_GUIDE.length, 26);
  assert.deepStrictEqual(L.ISL_GUIDE.map((x) => x.l), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split(''));
  for (const item of L.ISL_GUIDE) {
    assert.ok(item.desc && (item.hands === 1 || item.hands === 2), 'guide entry ok: ' + item.l);
    const img = path.join(__dirname, '..', 'isl_guide', item.l.toLowerCase() + '.jpg');
    assert.ok(fs.existsSync(img), 'guide photo exists: ' + item.l);
  }
  const html = L.islGuideHtml();
  assert.strictEqual((html.match(/class="guide-item isl-guide-item"/g) || []).length, 26);
  assert.ok(html.includes('src="isl_guide/a.jpg"') && html.includes('src="isl_guide/z.jpg"'));
  assert.ok(html.includes('Both hands') && html.includes('One hand'));
});

ok('squareCrop is square, padded and inside the image', () => {
  const c = L.squareCrop({ x0: 0.4, y0: 0.4, x1: 0.6, y1: 0.6 }, 640, 480, 0.25);
  assert.ok(Math.abs(c.side - 0.2 * 640 * 1.5) < 1e-6);
  const edge = L.squareCrop({ x0: 0.9, y0: 0.0, x1: 1.0, y1: 0.2 }, 640, 480, 0.5);
  assert.ok(edge.sx >= 0 && edge.sy >= 0 && edge.sx + edge.side <= 640 && edge.sy + edge.side <= 480);
  const huge = L.squareCrop({ x0: 0, y0: 0, x1: 1, y1: 1 }, 640, 480, 0.5);
  assert.strictEqual(huge.side, 480);
});

ok('tensor layout is NCHW with ImageNet normalisation', () => {
  const S = L.IMG;
  const rgba = new Uint8ClampedArray(S * S * 4);
  const i = (5 * S + 3) * 4; rgba[i] = 255; rgba[i + 1] = 0; rgba[i + 2] = 0; rgba[i + 3] = 255;
  const t = L.tensorFromRGBA(rgba, false), plane = S * S, o = 5 * S + 3;
  assert.ok(Math.abs(t[o] - (1 - 0.485) / 0.229) < 1e-5);
  assert.ok(Math.abs(t[plane + o] - (0 - 0.456) / 0.224) < 1e-5);
  assert.ok(Math.abs(t[2 * plane + o] - (0 - 0.406) / 0.225) < 1e-5);
  const f = L.tensorFromRGBA(rgba, true);               // mirrored: x 3 -> S-4
  assert.ok(Math.abs(f[5 * S + (S - 4)] - (1 - 0.485) / 0.229) < 1e-5);
});

ok('softmax sums to 1 and decide() ranks letters, hiding no_sign from top3', () => {
  const p = L.softmax([1, 4, 2, 0]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b) - 1) < 1e-9);
  const d = L.decide([0.05, 0.6, 0.3, 0.05], ['a', 'no_sign', 'c', 'd']);
  assert.strictEqual(d.bestLabel, 'no_sign');
  assert.deepStrictEqual(d.top3.map((x) => x.letter), ['C', 'A', 'D']);
});

ok('StabilityTracker needs N consecutive readings and resets on change/timeout', () => {
  const t = new L.StabilityTracker(3, 700);
  assert.strictEqual(t.update('A', 1000).stable, false);
  assert.strictEqual(t.update('A', 1050).stable, false);
  const s = t.update('A', 1100); assert.ok(s.stable && s.letter === 'A');
  assert.strictEqual(t.update('B', 1150).stable, false);
  t.update('B', 1200); t.update('B', 1250);
  assert.strictEqual(t.update('B', 3000).stable, false, 'long gap resets');
  assert.strictEqual(t.update(null, 3010).pendingLetter, null);
});

ok('ISLClassifier: fake model -> stable uppercase letter, stats, no_sign and low confidence rejected', async () => {});
(async () => {
  const labels = ['a', 'b', 'no_sign'];
  const c = new L.ISLClassifier({ hold: 3, threshold: 0.6 });
  c.labels = labels;
  let next = [5, 0, 0];
  c.run = async () => next;
  c.prepare = () => new Float32Array(3);
  const hand = { multiHandLandmarks: [[{ x: 0.5, y: 0.5 }]] };
  const pump = async () => { c.classify(hand); await new Promise((r) => setTimeout(r, 5)); };
  assert.strictEqual(c.classify({ multiHandLandmarks: [] }).letter, null);
  assert.strictEqual(c.handCount, 0);
  c.classify({ multiHandLandmarks: [[{ x: 0.5, y: 0.5 }], [{ x: 0.2, y: 0.2 }]] });
  assert.strictEqual(c.handCount, 2, 'classifier counts both detected hands');
  for (let k = 0; k < 4; k++) await pump();
  assert.strictEqual(c.last.letter, 'A'); assert.strictEqual(c.last.stable, true);
  assert.strictEqual(c.getStats().perLetter.A.recognized, 1, 'counted once per hold');
  next = [0, 0, 5];                                    // no_sign
  await pump(); await pump();
  assert.strictEqual(c.last.letter, null); assert.strictEqual(c.last.noSign, true);
  next = [1, 1.2, 1.1];                                // flat distribution -> below threshold
  for (let k = 0; k < 4; k++) await pump();
  assert.strictEqual(c.last.letter, null);
  assert.strictEqual(c.last.stable, false);
  assert.strictEqual(c.last.pendingLetter, 'B', 'below-threshold top guess stays visible');
  assert.strictEqual(c.last.belowThreshold, true);
  next = [0, 3, 0];                                    // same top letter, now confident -> stable
  await pump();
  assert.strictEqual(c.last.letter, 'B');
  assert.strictEqual(c.last.stable, true);
  assert.strictEqual(c.last.belowThreshold, false);
  assert.strictEqual(c.getStats().perLetter.B.recognized, 1, 'held low-confidence frames count once');
  const defaults = new L.ISLClassifier();
  assert.strictEqual(defaults.cfg.pad, 0.3);
  assert.strictEqual(defaults.cfg.threshold, 0.4);
  console.log('ok  ISLClassifier with fake model'); n++;

  // ---- hook test: wraps the REAL gesture-classifier.js in a shared global scope, like the browser ----
  const ctx = vm.createContext({ console, Date, setInterval: () => 0, setTimeout });
  ctx.document = { readyState: 'complete', querySelector: () => null, addEventListener() {}, getElementById: () => null, querySelectorAll: () => [] };
  ctx.window = ctx;
  vm.runInContext('class Hands{ constructor(){this.opts=null;this.cb=null;} setOptions(o){this.opts=o;} onResults(cb){this.cb=cb;} }', ctx);
  vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'gesture-classifier.js'), 'utf8'), ctx);
  vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'isl-letters.js'), 'utf8'), ctx);
  const res = vm.runInContext(`(() => {
    const gc = new GestureClassifier();          // what app.js does
    const h = new Hands(); h.setOptions({maxNumHands:1}); let seen=null; h.onResults(r=>{seen=r;});
    const st = window.__islState;
    const lm = Array.from({length:21},(_,i)=>({x:0.5,y:0.5+i*0.01,z:0}));
    const asl = gc.classify(lm);
    st.mode='ISL'; st.isl.run=async()=>[5,0,0]; st.isl.labels=['a','b','no_sign']; st.isl.prepare=()=>new Float32Array(3);
    st.lastResults={multiHandLandmarks:[lm]};
    const isl = gc.classify(lm);
    h.setOptions({maxNumHands:1});
    const islOpts = h.opts;
    st.mode='ASL';
    h.setOptions({maxNumHands:1, modelComplexity:1, minDetectionConfidence:0.7, minTrackingConfidence:0.6});
    const aslOpts = h.opts;
    h.cb({multiHandLandmarks:[lm], tag:'frame'});
    return {hooks: st.hooked, aslKeys:Object.keys(asl).sort().join(), islKeys:Object.keys(isl).sort().join(),
            maxHands: islOpts.maxNumHands, islOpts, aslOpts, captured: st.lastResults.tag, statsShape: Object.keys(gc.getStats()).join()};
  })()`, ctx);
  assert.ok(res.hooks.hands && res.hooks.classifier, 'both hooks installed: ' + JSON.stringify(res.hooks));
  assert.strictEqual(res.maxHands, 2, 'ISL mode forces two hands');
  assert.strictEqual(res.islOpts.modelComplexity, L.ISL_HANDS.modelComplexity, 'ISL mode applies its complexity override');
  assert.strictEqual(res.islOpts.minDetectionConfidence, L.ISL_HANDS.minDetectionConfidence, 'ISL mode lowers hand detection threshold');
  assert.strictEqual(res.islOpts.minTrackingConfidence, L.ISL_HANDS.minTrackingConfidence, 'ISL mode lowers hand tracking threshold');
  assert.strictEqual(res.aslOpts.maxNumHands, 1, 'ASL maxNumHands restored');
  assert.strictEqual(res.aslOpts.modelComplexity, 1, 'ASL modelComplexity restored');
  assert.strictEqual(res.aslOpts.minDetectionConfidence, 0.7, 'ASL detection threshold restored');
  assert.strictEqual(res.aslOpts.minTrackingConfidence, 0.6, 'ASL tracking threshold restored');
  assert.strictEqual(res.captured, 'frame', 'full results captured');
  assert.strictEqual(res.statsShape, 'total,perLetter');
  assert.ok(res.islKeys.includes('allCandidates') && res.islKeys.includes('stable') && res.islKeys.includes('fingerStates'));
  console.log('ok  hooks wrap GestureClassifier + Hands (ASL classification unchanged)'); n++;
  console.log(`\n${n} test groups passed`);
})().catch((e) => { console.error('FAIL', e); process.exit(1); });
