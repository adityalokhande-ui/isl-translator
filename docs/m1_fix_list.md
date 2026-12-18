# M1 fix list: problems found in the copied Space (web/)

Items marked [verified] were reproduced by running `gesture-classifier.js` in Node.

| # | Problem | Fix in M1 |
|---|---|---|
| 1 | [verified] `DELETE` can never win: same condition as `A` (fist + thumb), and A scores 0.82 vs 0.70. | Give thumbs-down its own geometry test; remove overlap. |
| 2 | [verified] `M`, `N`, `S`, `T` are always outranked by `E` (0.65) or others, so they are effectively unreachable. | Replace rule scores with a trained classifier for letters. |
| 3 | `J` is unreachable when the thumb is tucked (`I` = 0.85 beats `J` = 0.70). | Same: trained sequence model for motion letters. |
| 4 | `Z` motion is tracked on the pinky tip, but Z is drawn with the index finger. | Track the index tip. |
| 5 | "Confidence" is a hard-coded constant per letter, not a probability. | Real model probabilities; never report it as accuracy. |
| 6 | Header comment claims a "TensorFlow.js ML hybrid"; there is no ML code. | Add the real model (M2/M3). |
| 7 | `@mediapipe/hands` is a legacy solution loaded unpinned from a CDN. | Migrate to MediaPipe Tasks Vision with exact pinned versions. |
| 8 | `maxNumHands: 1`; ISL letters mostly need two hands. | Allow 2 hands. |
| 9 | Practice mode has no guard after the last letter (index overruns); the practice view's own video/canvas are unused. | Add `practiceActive` guard; share the one camera. |
| 10 | Voice list is filtered to `en` only. | Add `hi-IN` for Chhattisgarhi output. |
| 11 | `letterStats[..].attempts` is never incremented. | Fix when building the metrics dashboard. |
| 12 | The particle canvas redraws at 60 fps even when idle. | Pause when no particles. |
| 13 | `innerHTML` is used for voice names and lists. Safe today, unsafe once users can type sign names. | Use `textContent` before building Teach-a-sign. |

## Gaps against the synopsis (sections 6 and 7, Fig. 1)

| Synopsis promises | Space today | Plan |
|---|---|---|
| Bounding boxes on the live overlay | Skeleton only | Draw hand/face boxes in M1. |
| Continuous sentence-level log with "Hold 1.5 s reset" | Letter-by-letter text, no sentence logic | Sentence builder: new sentence after 1.5 s with no hands. |
| Neural vocoder TTS (FastSpeech2 / Coqui) | Web Speech API | Keep Web Speech (pitch/rate/volume); describe neural TTS as future work in the report. |
| MediaPipe Holistic | Legacy Hands only | Tasks API (hands + pose + face), as in `training/extract_landmarks.py`. |
| 300+ samples/sign gives 86.4%+ | n/a | Replace with the measured learning curve from `benchmark.py --learning-curve`. |
