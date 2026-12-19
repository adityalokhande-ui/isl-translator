# ISL model status and letter results

> **Short version:** the bundled model is a working prototype, not a finished recogniser. The
> strongest verified letters right now are **A, B, L, Z** (end-to-end fake-webcam tests) and
> **C, D, E, G, P, X** (independent reference-photo crops). H, J and Y have no independent
> reference photo yet. The remaining letters need more training data or a better crop pipeline.

## Model identity

| Item | Value |
|---|---|
| Checkpoint | epoch 16 of a 24-epoch run (training stopped at epoch 17 to save RAM) |
| Architecture | MobileNetV3-small, 160×160 RGB input |
| Classes | 27 (`a`–`z` + `no_sign`) |
| Web model | `web/isl_model/isl_model.onnx` — 6,191,748 bytes |
| Labels | `web/isl_model/class_labels.json` |
| Git checkpoint | tag `v0.4-isl-letters` (commit `46727d5`) |
| Training split | 8,040 composites (240 per letter + 1,800 `no_sign`) |
| Validation split | 2,900 raw studio + 2,900 background-shifted composites |

## Which letters work best right now

These are the strongest results from the local checks. They are **not** per-letter live accuracy
statistics — the independent reference set has only one photo per letter.

| Status | Letters | Evidence |
|---|---|---|
| 🟢 **Best end-to-end** | **A, B, L, Z** | Fake-webcam Chrome E2E: A 85% (2 hands), B 74% (1 hand), L 95% (1 hand), Z 93% (2 hands) |
| 🟢 **Independent reference-photo pass** | **C, D, E, G, P, X** | Correct with MediaPipe hand crops at both pad 0.30 and pad 0.60 |
| 🟡 **Only with a wider crop** | **K, N** | Correct at pad 0.60, wrong at the default pad 0.30 |
| ⚪ **No independent photo yet** | **H, J, Y** | Missing from `data/sample_letter_photos/`; not included in the reference test |
| 🔴 **Needs more data/training** | **F, I, M, O, Q, R, S, T, U, V, W** | Wrong or below the confidence threshold in the reference-photo crops |

Highest confidence among the independent reference crops: **D 64%**, **G 50%**, **E 44%**,
**C 33%**, **X 32%**. The most convincing single example is **L**: 95% in the fake-webcam E2E,
and stable **L at 46%** when fed a reference-photo video stream at the default 0.40 threshold.

## All-letter reference check

`✅` = correct top-1, `❌` = wrong top-1 (prediction and softmax confidence shown), `—` = no
MediaPipe hand detected / no reference photo. These are single-photo spot checks, not accuracy
estimates.

| Letter | Fake webcam E2E | Reference crop pad 0.30 | Reference crop pad 0.60 | Notes |
|---|---|---|---|---|
| A | ✅ 85% (2 hands) | ❌ d (0.19) | ❌ d (0.12) | Best end-to-end; weak on the reference photo |
| B | ✅ 74% (1 hand) | — | — | MediaPipe merges the touching hands into 1 detection |
| C | — | ✅ c (0.33) | ✅ c (0.39) | |
| D | — | ✅ d (0.64) | ✅ d (0.57) | Highest reference confidence |
| E | — | ✅ e (0.44) | ✅ e (0.30) | |
| F | — | ❌ e (0.60) | ❌ e (0.60) | Confidently wrong |
| G | — | ✅ g (0.50) | ✅ g (0.34) | |
| H | — | — | — | No independent reference photo |
| I | — | ❌ r (0.15) | ❌ h (0.24) | |
| J | — | — | — | No independent reference photo |
| K | — | ❌ t (0.35) | ✅ k (0.22) | Needs the wider crop |
| L | ✅ 95% (1 hand) | ✅ l (0.35) | ❌ y (0.48) | Best end-to-end example |
| M | — | ❌ no_sign (0.25) | ❌ no_sign (0.18) | |
| N | — | ❌ k (0.13) | ✅ n (0.19) | Needs the wider crop |
| O | — | ❌ c (0.16) | ❌ p (0.14) | |
| P | — | ✅ p (0.22) | ✅ p (0.22) | |
| Q | — | ❌ c (0.21) | ❌ p (0.28) | |
| R | — | ❌ k (0.28) | ❌ no_sign (0.22) | |
| S | — | ❌ y (0.15) | ❌ y (0.22) | |
| T | — | ❌ d (0.62) | ❌ d (0.20) | Confidently wrong at pad 0.30 |
| U | — | ❌ m (0.23) | ❌ m (0.30) | |
| V | — | ❌ d (0.29) | ❌ h (0.21) | |
| W | — | ❌ v (0.13) | ❌ s (0.21) | |
| X | — | ✅ x (0.32) | ✅ x (0.32) | |
| Y | — | — | — | No independent reference photo |
| Z | ✅ 93% (2 hands) | ❌ k (0.34) | ❌ k (0.22) | Strong end-to-end, weak reference photo |

## Aggregate results

| Check | Result | Honest interpretation |
|---|---|---|
| Epoch-16 studio validation (raw) | **99.48%** | Same signer/backdrop, near-repeated frames; leakage-prone sanity check only |
| Epoch-16 background-shifted validation | **98.97%** | Generated backgrounds on held-out frames; still same-source photos |
| 23 independent reference photos, full-frame | **5/23 = 21.7%** | Raw photos, no hand crop; much harder cross-domain check |
| 22 reference photos with MediaPipe hands, crop pad 0.30 | **7/22 = 31.8%** | Closest to the browser crop; default padding |
| 22 reference photos with MediaPipe hands, crop pad 0.60 | **8/22 = 36.4%** | Wider crop helps K/N but loses L |
| Fake-webcam Chrome E2E, final defaults | A 85%, B 74%, L 95%, Z 93% | Controlled local clips derived from the dataset; not a live-signer study |
| Browser JS unit/hook tests | **9/9 groups pass** | `node web/tests/test_isl_letters.js` |

The reference set contains 23 photos: A–G, I, K–X, Z (H, J and Y are missing). MediaPipe detected
hands in 22 of them; the B photo's touching hands were not detected as separate hands.

## Reproduce the checks

From `training/isl_letters/`:

```powershell
# Studio sanity + raw/padded/mirrored reference photos through ONNX Runtime
& "C:\Users\HP\.venv\Scripts\python.exe" eval_letters.py `
  --model ..\..\web\isl_model\isl_model.onnx `
  --labels ..\..\web\isl_model\class_labels.json `
  --out eval_onnx_report.json

# Data-pipeline tests (no training)
& "C:\Users\HP\.venv\Scripts\python.exe" test_letters_pipeline.py
```

From `web/`:

```powershell
node tests/test_isl_letters.js
```

The per-letter MediaPipe crop numbers above were produced with the local MediaPipe Hand Landmarker
and the same crop code as the browser (`squareCrop` / pad setting). The reference-photo crops and
the fake-webcam clips are development checks, not a substitute for a study with multiple real
signers, cameras and lighting conditions.

## What would improve the weak letters

1. **Collect real webcam data** for the weak letters (F, I, M, O, Q, R, S, T, U, V, W) with the same
   crop/padding the browser uses, then fine-tune the model.
2. **Finish the remaining 7 epochs** of the 24-epoch run (CUDA PyTorch is still installed locally).
3. **Improve the hand crop** (e.g. preserve both hands, include wrists, avoid cutting fingertips at
   the frame edge) and test a mirrored/flip TTA only if it actually helps.
4. **Test with a second signer and different rooms/lighting** before quoting live accuracy.
