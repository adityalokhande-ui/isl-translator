# ISL to Chhattisgarhi/English translator (minor project)

Live site (Vercel, `web/` folder):
- ASL page: https://isl-translator-alpha.vercel.app/
- ASL + ISL letters page: https://isl-translator-alpha.vercel.app/with-isl.html
- Source: https://github.com/adityalokhande-ui/isl-translator

Status (December 2026):

- **M0** — base Hugging Face Space copied in `web/` (ASL page, files untouched; see `NOTICE.md`).
- **M1 (partial)** — base-code bugs documented in `docs/m1_fix_list.md`; MediaPipe Tasks extraction and shared feature spec implemented in `training/`.
- **M2 (partial)** — landmark extractor, features, augmentation, RF/SVM/GRU/Transformer benchmark and browser GRU runner implemented and parity-tested; full real word dataset (INCLUDE + own recordings) is not on this machine yet.
- **M4 (in progress)** — ISL A–Z letters add-on (`web/with-isl.html`, `web/isl-letters.js`) installed and unit-tested; full A–Z Kaggle image dataset is available locally; model is not trained yet (`web/isl_model/` is empty).
- Remaining milestones (M3 words/Chhattisgarhi/Hindi voice, M5 spatial + prosody, M6 correct/teach/metrics, M7 reverse mode) are not built yet.

Honest note: no recognition accuracy is claimed until real models are trained and tested live.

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
| `training/isl_letters/` | ISL letter training pipeline: `prepare_photos.py`, `check_dataset.py`, `train.py`, `check_model.py` (see its README). |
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

```powershell
cd C:\isl-translator\training\isl_letters
& "C:\Users\HP\.venv\Scripts\python.exe" check_dataset.py --source "C:\Users\HP\Downloads\ISLdataset(Kaggle)\isl_data\Indian"
& "C:\Users\HP\.venv\Scripts\python.exe" prepare_photos.py --source "C:\Users\HP\Downloads\ISLdataset(Kaggle)\isl_data\Indian" --output prepared_dataset
& "C:\Users\HP\.venv\Scripts\python.exe" train.py --dataset prepared_dataset --epochs 3 --workers 0
```

After training, copy `isl_model.onnx` and `class_labels.json` into `web\isl_model\`, then reload `http://localhost:8000/with-isl.html` with Ctrl+F5.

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
