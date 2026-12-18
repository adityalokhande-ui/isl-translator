/* ISL feature spec v1: JavaScript mirror of training/features.py.
 * Data model (same as Python, NaN = missing):
 *   pose[t]  = 33 x [x,y,z]      left[t], right[t] = 21 x [x,y,z] or null when the hand is absent
 * Feed the detector the RAW (un-mirrored) camera frame, exactly like the training videos.
 */
(function (root) {
  const SPEC_VERSION = 'v1';
  const POSE_IDX = [11, 12, 13, 14, 15, 16];
  const HAND_DIM = 126;
  const FEATURE_DIM = 2 * HAND_DIM + 2 + POSE_IDX.length * 3; // 272
  const DEFAULT_ORIGIN = [0.5, 0.45, 0.0];
  const DEFAULT_SCALE = 0.25;
  const EPS = 1e-6;

  const bad = (v) => v === null || v === undefined || Number.isNaN(v);
  const ptBad = (p) => p.some(bad);
  const handMissing = (h) => !h || h.some(ptBad);

  function torsoFrame(pose) {
    if (!pose) return null;
    const l = pose[11], r = pose[12];
    if (!l || !r || ptBad(l) || ptBad(r)) return null;
    const scale = Math.hypot(l[0] - r[0], l[1] - r[1]);
    if (scale < 0.02) return null;
    return { origin: [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2, (l[2] + r[2]) / 2], scale };
  }

  function handBlock(pts, origin, scale) {
    const block = new Float64Array(HAND_DIM);
    if (handMissing(pts)) return [block, 0];
    const palm = Math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1], pts[9][2] - pts[0][2]) + EPS;
    for (let i = 0; i < 21; i++) {
      for (let c = 0; c < 3; c++) {
        block[i * 3 + c] = (pts[i][c] - origin[c]) / scale;
        block[63 + i * 3 + c] = (pts[i][c] - pts[0][c]) / palm;
      }
    }
    return [block, 1];
  }

  function sequenceFeatures(pose, left, right) {
    const T = pose.length;
    const frames = pose.map(torsoFrame);
    const first = frames.find((f) => f !== null) || null;
    let origin = first ? first.origin : DEFAULT_ORIGIN;
    let scale = first ? first.scale : DEFAULT_SCALE;
    const out = [];
    for (let t = 0; t < T; t++) {
      if (frames[t]) { origin = frames[t].origin; scale = frames[t].scale; }
      const [lb, lf] = handBlock(left[t], origin, scale);
      const [rb, rf] = handBlock(right[t], origin, scale);
      const row = new Float32Array(FEATURE_DIM);
      row.set(lb, 0); row.set(rb, HAND_DIM);
      row[2 * HAND_DIM] = lf; row[2 * HAND_DIM + 1] = rf;
      if (frames[t]) {
        POSE_IDX.forEach((idx, k) => {
          for (let c = 0; c < 3; c++) {
            const v = (pose[t][idx][c] - origin[c]) / scale;
            row[2 * HAND_DIM + 2 + k * 3 + c] = Number.isFinite(v) ? v : 0;
          }
        });
      }
      out.push(row);
    }
    return out;
  }

  function activeSlice(left, right, pad = 3) {
    let lo = -1, hi = -1;
    for (let t = 0; t < left.length; t++) {
      if (!handMissing(left[t]) || !handMissing(right[t])) { if (lo < 0) lo = t; hi = t; }
    }
    if (lo < 0) return [0, left.length];
    return [Math.max(0, lo - pad), Math.min(left.length, hi + 1 + pad)];
  }

  function resample(seq, T = 30) {
    const n = seq.length, F = seq[0].length, out = [];
    if (n === 1) return Array.from({ length: T }, () => Float32Array.from(seq[0]));
    for (let j = 0; j < T; j++) {
      const pos = (j * (n - 1)) / (T - 1);
      const i0 = Math.min(Math.floor(pos), n - 1), i1 = Math.min(i0 + 1, n - 1), w = pos - i0;
      const row = new Float32Array(F);
      for (let k = 0; k < F; k++) row[k] = seq[i0][k] * (1 - w) + seq[i1][k] * w;
      out.push(row);
    }
    return out;
  }

  function clipToSequence(raw, T = 30) {
    const [a, b] = activeSlice(raw.left, raw.right);
    return resample(sequenceFeatures(raw.pose.slice(a, b), raw.left.slice(a, b), raw.right.slice(a, b)), T);
  }

  /* Convert one frame of @mediapipe/tasks-vision results to the data model above.
   * UNTESTED against the real library: field names vary slightly between versions, hence the fallbacks. */
  function frameFromTasks(handRes, poseRes) {
    const toPts = (l) => l.map((p) => [p.x, p.y, p.z]);
    let pose = Array.from({ length: 33 }, () => [NaN, NaN, NaN]);
    if (poseRes && poseRes.landmarks && poseRes.landmarks.length) pose = toPts(poseRes.landmarks[0]);
    let left = null, right = null;
    const hd = (handRes && (handRes.handedness || handRes.handednesses)) || [];
    ((handRes && handRes.landmarks) || []).forEach((lm, i) => {
      const cat = hd[i] && hd[i][0];
      const label = cat && (cat.categoryName || cat.displayName);
      if (label === 'Left') left = toPts(lm); else right = toPts(lm);
    });
    return { pose, left, right };
  }

  const api = { SPEC_VERSION, POSE_IDX, FEATURE_DIM, handMissing, torsoFrame, handBlock, sequenceFeatures,
                activeSlice, resample, clipToSequence, frameFromTasks };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.ISLFeatures = api;
})(typeof self !== 'undefined' ? self : this);
