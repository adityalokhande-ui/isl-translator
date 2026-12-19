# ISL to Chhattisgarhi/English translator (minor project)

Live site (Vercel, `web/` folder):
- ASL page: https://isl-translator-alpha.vercel.app/
- ASL + ISL letters page: https://isl-translator-alpha.vercel.app/with-isl.html
- Source: https://github.com/adityalokhande-ui/isl-translator

Status (December 2026):

- **M0** — base Hugging Face Space copied in `web/` (ASL page, files untouched; see `NOTICE.md`).
- **M1 (partial)** — base-code bugs documented in `docs/m1_fix_list.md`; MediaPipe Tasks extraction and shared feature spec implemented in `training/`.
- **M2 (partial)** — landmark extractor, features, augmentation, RF/SVM/GRU/Transformer benchmark and browser GRU runner implemented and parity-tested; full real word dataset (INCLUDE + own recordings) is not on this machine yet.
- **M4 (letters working locally, awaiting push/deploy)** — ISL A–Z letters add-on (`web/with-isl.html`, `web/isl-letters.js`, `web/isl_guide/`) with a 160×160 MobileNetV3-small ONNX model (`web/isl_model/isl_model.onnx`, `web/isl_model/class_labels.json`, 27 classes: a–z + `no_sign`). The bundled model is the **epoch-16 checkpoint** of a 24-epoch run on the RTX 5050 (training stopped at epoch 17 to save RAM and the best checkpoint was exported; the last 7 epochs are not done). Training used 8,040 composites (240 images per letter + 1,800 `no_sign`), validation 2,900 raw studio + 2,900 background-shifted composites. Epoch 16: **99.48% raw studio**, **98.97% background-shifted** validation. On 23 independent reference photos (never used for training) the same model scores **21.7% (5/23) full-frame** and **31.8–36.4% (7–8/22) with MediaPipe hand crops** — a much more honest sign of cross-domain difficulty. Headless Chrome fake-webcam E2E (final defaults pad 0.30, threshold 0.40): A 85%, B 74% (MediaPipe merges the touching hands into 1 detection), L 95%, Z 93%; a reference-photo L feed shows stable **L at 46%** instead of a blank `—`, and switching back to ASL restores its original hand options, with zero console/page errors. The same-source studio synthetic validation is **not** a live-webcam accuracy claim; test with real signers before quoting live accuracy.
- Remaining milestones (M3 words/Chhattisgarhi/Hindi voice, M5 spatial + prosody, M6 correct/teach/metrics, M7 reverse mode) are not built yet.

Honest note: ISL letter studio/shifted validation uses composites built from the same Kaggle source photos (and validation frames are adjacent end-of-class frames), so it looks much better than live webcam use. Independent reference photos are the cross-domain check and are still weak (~1 in 3 hand-cropped). No word-model accuracy is claimed yet.

| Path | What it is |
|---|---|
| `web/` | Static website: original ASL page + ISL letters add-on (`with-isl.html`). See `web/README.md` and `docs/deployment.md`. |
| `data/lexicon.json` | Draft 23 sign tokens + pointing + fingerspelling, with verification flags (all unverified). |
| `data/seed_sentences.json` | 8 seed sentences from the validation guide (unverified). |
| `data/sample_letter_photos/` | 23 sample letter photos (A–G, I, K–X, Z; H, J, Y missing). Reference only. |
| `docs/m1_fix_list.md` | Bugs found in the base ASL code and the planned fixes. |
| `docs/recording_checklist.md` | What to record, how many, and how to validate word signs. |
| `docs/architecture_notes.md` | Fig. 1 of the synopsis vs the as-built system. |
| `docs/deployment.md` | Local run, GitHub push, Vercel deployment steps. |
| `training/` | Landmark extraction, features, benchmark and tests (see below). |
| `training/isl_letters/` | ISL letter training pipeline: `letters_data.py`, `train_letters.py`, `export_model.py`, `eval_letters.py`, plus legacy `prepare_dataset.py` / `train.py` (see its README). |
| `web/js/` | Browser feature mirror + GRU runner (see its README). |
| `results/smoke/` | Synthetic-data smoke outputs — scores are meaningless. |

Milestones: M1 pipeline refactor, M2 train/benchmark, M3 words in browser + lexicon + Hindi voice,
M4 ISL letters, M5 spatial + prosody, M6 correct / teach / metrics, M7 reverse mode + deploy.

## Run the website

```powershell
cd C:\isl-translator\web
python -m http.server 8000
```

Open `http://localhost:8000/` for ASL, or `http://localhost:8000/with-isl.html` for the ASL + ISL page.

## ISL letters training quick start

The full Kaggle letter dataset is already on this PC at `C:\Users\HP\Downloads\ISLdataset(Kaggle)\isl_data\Indian` (A–Z + digits 1–9, ~1,200 images per class, 128×128 RGB). The training scripts only use the A–Z folders and ignore digits.

Use the virtual environment that has PyTorch, torchvision, OpenCV, MediaPipe, ONNX and onnxruntime:

The trained model is already bundled in `web\isl_model\`. To retrain, use a lowercase `a..z` staging copy of the clean A–Z images (`training\isl_letters\dataset_arc` is the hardlinked copy used for this build; the raw Kaggle folders are uppercase `A..Z` and include digits and extra photos to ignore):

The current pipeline (`letters_data.py` + `train_letters.py`) generates composites, background shifts and `no_sign` negatives on the fly from `dataset_arc` (discarding the old dark-halo segmentation). The run that produced the bundled model was:

```powershell
cd C:\isl-translator\training\isl_letters
& "C:\Users\HP\.venv\Scripts\python.exe" train_letters.py --source dataset_arc --epochs 24 --frozen-epochs 3 --max-train-per-class 240 --no-sign-train 1800 --no-sign-val 300 --batch-size 64 --workers 2
```

Training was stopped after epoch 17; the best checkpoint (epoch 16) was exported with:

```powershell
& "C:\Users\HP\.venv\Scripts\python.exe" export_model.py --checkpoint isl_model_best.pt --output isl_model.onnx --labels class_labels.json
& "C:\Users\HP\.venv\Scripts\python.exe" eval_letters.py --model isl_model.onnx --labels class_labels.json
```

Then copy `isl_model.onnx` and `class_labels.json` into `web\isl_model\`, bump `ASSET_VERSION` in `web\isl-letters.js` (cache-busting for the browser), and reload `http://localhost:8000/with-isl.html` with Ctrl+F5. In ISL mode, the crop preview, padding (default 0.30), minimum confidence (default 0.40) and mirror controls sit above the camera feed. Below-threshold top guesses are shown as a pulsing pending letter with their percentage; only guesses at/above the threshold held for 5 frames become stable and are appended. The ISL add-on uses lower hand-detection thresholds than ASL so two-hand poses like B are tracked, and restores ASL's original options when you switch back.

## Word-model training quick start (needs real recordings or INCLUDE data)

```powershell
cd C:\isl-translator\training
python test_features.py
python benchmark.py --smoke             # synthetic data only; numbers are meaningless
python extract_landmarks.py --download-models
python extract_landmarks.py --smoke --src ../data/raw
python extract_landmarks.py --src ../data/raw --dst ../data/landmarks
python benchmark.py --data ../data/landmarks --test-signers s3 --out ../runs/run1
```

Only one sample clip (`data/raw/HELP/s1_01.mp4`) exists on this machine. INCLUDE categories and the 12 missing own recordings still need to be added before a real word model can be trained.
