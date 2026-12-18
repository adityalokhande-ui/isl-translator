# Fig. 1 (synopsis) vs the as-built system

Update Fig. 1 and the Tools list in the final report so they describe what you actually built.

| Synopsis Fig. 1 / text | As built | Why |
|---|---|---|
| OpenCV live capture | Browser `getUserMedia`; OpenCV only in `training/` | Runs client-side, no install for users. |
| MediaPipe Holistic / Hands | MediaPipe Tasks: HandLandmarker + PoseLandmarker + FaceLandmarker (blendshapes) | Legacy Holistic/Hands solutions are discontinued. |
| 3D ray casting + k-d tree on world-space nodes | Torso-anchored zones (left/centre/right x near/far); linear scan over a handful of nodes | MediaPipe z is relative depth, not metric; a k-d tree is unnecessary at this size. |
| Prosody: eyebrow to dF0, torso to volume, mouth to vowel duration | Eyebrow/jaw blendshapes to `is_question` / emphasis flags; spoken with Web Speech pitch, rate, volume | Web Speech has no vowel-duration control. A neural vocoder is future work. |
| RF / SVM / LSTM-GRU classifiers | All benchmarked offline (`training/benchmark.py`); the GRU ships to the browser as plain JSON weights | Avoids TF.js converter problems; deterministic and parity-testable. |
| Translation: ISL SOV rules to Chhattisgarhi/English | `data/lexicon.json` + template sentence builder | Closed vocabulary; reviewer-verifiable. |
| Continuous sentence log (hold 1.5 s, reset) | Sentence boundary = about 1.5 s with no hands in view | Keep this behaviour from the diagram. |
| Fallback mode | Text-to-sign reverse mode (skeleton replay) | Works with no camera or model. |
| Hugging Face Transformers, Coqui TTS, SQLite, SciPy | Not used (IndexedDB for logs) | Remove from the Tools list or move to Future Work. |
| Python 3.9+ | Use Python 3.11 or 3.12 | 3.9 is past end of life. |
