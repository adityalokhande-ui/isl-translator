# web/js: our own browser modules (not part of the copied Space)

| File | Purpose | Status |
|---|---|---|
| `features.js` | Mirror of `training/features.py` (feature spec v1) | Parity-tested vs Python (max diff 2e-7) |
| `gru.js` | Pure-JS GRU runner for `results/gru_weights.json`, with `selfCheck()` against PyTorch's own logits | Tested vs a NumPy reference; real PyTorch export untested |
| `features.js: frameFromTasks()` | Converts MediaPipe Tasks Vision JS results to our data model | Untested against the real library |

Rules that keep training and browser identical:
1. Feed the detector the raw, un-mirrored camera frame (the CSS mirror effect is for display only).
2. Use MediaPipe's handedness label as returned, with no swapping.
3. After loading a model, call `new GRURunner(json).selfCheck()` and refuse to run if `ok` is false.

Speed: one clip (30 frames, H=96) takes about 4 ms in Node on a slow single-core sandbox.
Tests: `python training/test_js_parity.py` (needs Node.js).
