<div align="center">

# 🤟 ISL Translator

**ASL + Indian Sign Language (ISL) A–Z letters, right in your browser.**

[![Try the Live Demo](https://img.shields.io/badge/Try_the_Live_Demo-00C853?style=for-the-badge&logo=vercel&logoColor=white)](https://isl-translator-alpha.vercel.app/with-isl.html)
[![ASL Original Page](https://img.shields.io/badge/ASL_Original_Page-7C4DFF?style=for-the-badge)](https://isl-translator-alpha.vercel.app/)

![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![MediaPipe Hands](https://img.shields.io/badge/MediaPipe-Hands-00A67E?style=flat-square)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime-Web-005CED?style=flat-square&logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-000000?style=flat-square&logo=vercel&logoColor=white)

</div>

<p align="center">
  <img src="docs/assets/isl-preview.png" alt="ISL Translator browser UI recognising the letter L" width="900">
</p>
<p align="center">
  <sub>Local fake-webcam test: ISL mode recognising <b>L</b> (47% confidence) and updating the transcript. Development preview — not a live-accuracy claim.</sub>
</p>

> An interactive browser app for **American Sign Language (ASL)** and **Indian Sign Language (ISL) A–Z fingerspelling**. MediaPipe Hands tracks your hands in the browser and a compact MobileNetV3 ONNX model reads the ISL crop locally — no backend and no webcam upload.

> [!TIP]
> **New here?** Open the [live demo](https://isl-translator-alpha.vercel.app/with-isl.html), click **ISL** in the header, allow the camera and try **L, A, Z or B** first. Press **ASL** to return to the original ASL page.

---

## ✨ Try it in 30 seconds

1. Open **https://isl-translator-alpha.vercel.app/with-isl.html** (Chrome/Edge recommended).
2. Click **ISL** in the header and wait for `ISL model ready`.
3. Click **Start Camera** and allow camera access.
4. Show one of the signs below and hold it steady for a moment:
   - **L** — one hand, index finger up + thumb out
   - **A** — both hands in fists, thumbs up, thumb tips touching
   - **Z** — one upright hand, other index finger pointing sideways into its palm
   - **B** — both hands curved inward, fingertips touching (heart/loop shape)
5. Watch **Detected Letter**, the confidence bar and the transcript. Below-threshold guesses pulse as a *pending* letter with their percentage; at/above the threshold for 5 frames they become stable and are appended.
6. Open the **ISL Letter Guide (A–Z)** tab for all 26 reference photos. The tuning bar above the camera shows the exact crop, `Hands: n/2`, padding, minimum confidence and mirror toggle.
7. Click **ASL** to confirm the original ASL app is still right there.

> [!NOTE]
> Camera access needs `localhost` or HTTPS. Vercel serves HTTPS; for local testing use the Python server command below.

---

## 🏆 Which letters work best right now

These are the strongest verified results in the current local tests. The independent reference set has one photo per letter, so this is a **pass/fail spot check**, not a per-letter live-accuracy statistic.

| Tier | Letters | Evidence |
|---|---|---|
| 🟢 **Best end-to-end** | **A, B, L, Z** | Fake-webcam Chrome E2E: A **85%**, B **74%**, L **95%**, Z **93%** |
| 🟢 **Independent reference-photo pass** | **C, D, E, G, P, X** | Correct with MediaPipe hand crops at both pad `0.30` and pad `0.60` |
| 🟡 **Wider crop only** | **K, N** | Correct at pad `0.60`; wrong at the default `0.30` |
| ⚪ **No independent reference photo yet** | **H, J, Y** | Not present in `data/sample_letter_photos/` |
| 🔴 **Still needs more data / training** | **F, I, M, O, Q, R, S, T, U, V, W** | Wrong or under-confident in the reference-photo crops |

- **L** is the most convincing single example: **95%** in the fake-webcam E2E and stable **L at 46%** on a reference-photo video feed at the default `0.40` threshold.
- Highest confidence on the independent reference crops: **D 64%**, **G 50%**, **E 44%**, **C 33%**, **X 32%**.
- **B** sometimes shows `Hands: 1/2` because MediaPipe merges the touching hands; it still recognised B in testing.

> [!IMPORTANT]
> The bundled model is a **working prototype**, not a finished recogniser. Studio validation is **99.48%** raw / **98.97%** background-shifted, but those composites come from the same Kaggle source photos. On 23 independent reference photos it scores **21.7% full-frame** and **31.8–36.4% with MediaPipe hand crops**. See **[docs/ISL_MODEL_STATUS.md](docs/ISL_MODEL_STATUS.md)** for the full 26-letter table, honest caveats and next steps.

---

## 🚀 What's inside

- 🤟 **ASL page preserved** — the original rule-based ASL classifier, layout, practice/statistics tabs, speech and history are intact.
- ✋ **ISL A–Z letters** — two-hand MediaPipe detection, padded square crop, 160×160 MobileNetV3-small ONNX model (27 classes: `a`–`z` + `no_sign`).
- 📸 **ISL photo guide** — 26 reference photos and descriptions (one-hand vs both-hands badges).
- 🔍 **Transparent tuning panel** — live crop preview, crop padding, minimum confidence, mirror input, top-3 scores, `Hands: n/2` counter and pending-vs-stable feedback.
- 💬 **Transcript & speech** — recognised letters append to the text box; speech, history, practice and statistics keep working.
- 🔒 **Runs locally in the browser** — MediaPipe + ONNX Runtime Web; the static site is deployed on Vercel and needs no backend.
- 🧪 **Node + Python tests** — JS unit/hook tests and Python data-pipeline tests.

### How it works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe Hands<br/>1–2 hands]
    B --> C[Padded square crop<br/>both hands together]
    C --> D[MobileNetV3-small<br/>ONNX Runtime Web]
    D --> E{5-frame hold<br/>+ confidence threshold}
    E -->|stable| F[Letter + confidence]
    F --> G[Transcript / speech / history]
    E -->|below threshold| H[Pulsing pending guess + %]
```

---

## 📊 Model status

| Check | Result |
|---|---|
| Bundled model | 160×160 MobileNetV3-small, 27 classes, **epoch-16 checkpoint** |
| Training run | 24-epoch plan stopped at epoch 17 to save RAM; last 7 epochs not run |
| Studio validation (epoch 16) | **99.48%** raw · **98.97%** background-shifted (same-source composites; sanity only) |
| Independent reference photos | **5/23 = 21.7%** full-frame · **7/22 = 31.8%** hand-crop pad 0.30 · **8/22 = 36.4%** pad 0.60 |
| Fake-webcam Chrome E2E | A 85% (2 hands) · B 74% (1 hand) · L 95% (1 hand) · Z 93% (2 hands) |
| Tests | **9/9** web JS groups pass · data-pipeline tests pass |

**Why the honest numbers matter:** the model was trained on Kaggle ISL photos and synthetic composites built from them. It can look almost perfect on same-source validation while still struggling on new signers, rooms and cameras. The independent reference-photo check is the more realistic signal today.

Full details, per-letter predictions and reproduction commands → **[docs/ISL_MODEL_STATUS.md](docs/ISL_MODEL_STATUS.md)**.

---

## 🗺️ Repository map

| Path | What it contains |
|---|---|
| [`web/`](web/) | Deployable static site (`index.html` = original ASL page, `with-isl.html` = ASL + ISL page) |
| [`web/isl-letters.js`](web/isl-letters.js) | ISL add-on: hand crop, ONNX inference, stability tracker, guide, tuning UI, ASL restore |
| [`web/isl_model/`](web/isl_model/) | Bundled `isl_model.onnx`, `class_labels.json` and model note |
| [`web/isl_guide/`](web/isl_guide/) | 26 ISL reference guide photos |
| [`web/tests/test_isl_letters.js`](web/tests/test_isl_letters.js) | Node unit/hook tests for the ISL add-on |
| [`training/isl_letters/`](training/isl_letters/) | Data pipeline, training/export/eval scripts, logs and honest metrics |
| [`training/`](training/) | Word-level landmark feature pipeline and benchmark scripts (partial) |
| [`docs/ISL_MODEL_STATUS.md`](docs/ISL_MODEL_STATUS.md) | Full per-letter results, methodology and next steps |
| [`docs/deployment.md`](docs/deployment.md) | Local run, GitHub and Vercel deployment notes |
| [`docs/architecture_notes.md`](docs/architecture_notes.md) · [`docs/m1_fix_list.md`](docs/m1_fix_list.md) · [`docs/recording_checklist.md`](docs/recording_checklist.md) | Architecture, base-code fixes and recording plan |
| [`data/`](data/) | Draft lexicon, seed sentences and 23 independent reference photos |
| [`results/smoke/`](results/smoke/) | Synthetic smoke-test outputs — numbers are meaningless |

---

## 🛠️ Run locally

Camera access requires `localhost` (or HTTPS), so serve the `web/` folder — don't double-click the HTML files.

```powershell
git clone https://github.com/adityalokhande-ui/isl-translator.git
cd isl-translator\web
python -m http.server 8000
```

Open:

- **http://localhost:8000/** — original ASL page
- **http://localhost:8000/with-isl.html** — ASL + ISL letters page

After changing web code/model, press **Ctrl+F5** once. If you replace the model or labels, bump `ASSET_VERSION` in `web/isl-letters.js` and the `?v=` on the script tag in `web/with-isl.html` so browsers do not reuse a cached ONNX file.

### Run the tests

```powershell
# from the repository root
node web/tests/test_isl_letters.js
```

```powershell
# from training/isl_letters (needs torch, torchvision, opencv, onnx, onnxruntime)
python test_letters_pipeline.py
```

### Retrain / export the ISL model

The Kaggle dataset and prepared datasets are **not committed** (they are large and local). Full instructions, including the clean lowercase staging copy and CUDA/CPU notes, are in **[training/isl_letters/README.md](training/isl_letters/README.md)**.

```powershell
cd training\isl_letters
python train_letters.py --source dataset_arc --epochs 24 --frozen-epochs 3 ^
  --max-train-per-class 240 --no-sign-train 1800 --no-sign-val 300 ^
  --batch-size 64 --workers 2

# If stopped early, export the saved best checkpoint:
python export_model.py --checkpoint isl_model_best.pt --output isl_model.onnx --labels class_labels.json
python eval_letters.py --model isl_model.onnx --labels class_labels.json
```

Copy the resulting `isl_model.onnx` and `class_labels.json` into `web/isl_model/`, bump `ASSET_VERSION` (and `with-isl.html` query), test locally, then commit and push to `main` — Vercel redeploys automatically.

---

<details>
<summary><b>📌 Project milestones & roadmap</b></summary>

<br>

- **M0** — base Hugging Face Space copied into `web/` (original ASL page, files kept identifiable; see [`NOTICE.md`](NOTICE.md)).
- **M1 (partial)** — base-code bugs documented in [`docs/m1_fix_list.md`](docs/m1_fix_list.md); MediaPipe Tasks extractor and shared feature spec added.
- **M2 (partial)** — landmark extractor, features, augmentation, RF/SVM/GRU/Transformer benchmark and browser GRU runner implemented; full real word dataset (INCLUDE + own recordings) is not on this machine yet.
- **M4 (live in beta)** — ISL A–Z letters add-on with trained epoch-16 MobileNetV3-small ONNX model, two-hand crop, photo guide, tuning panel, tests and Vercel deployment.

**Next up**

- [ ] Finish the remaining 7 epochs and/or collect real webcam data for weak letters (F, I, M, O, Q, R, S, T, U, V, W; no reference photo yet for H, J, Y)
- [ ] Frontend polish, backend/display improvements and richer feedback
- [ ] M3: word-level recognition in browser + lexicon + Hindi/Chhattisgarhi voice
- [ ] M5: spatial + prosody features
- [ ] M6: correct / teach / metrics mode
- [ ] M7: reverse translation mode + further deployment work

</details>

---

## 🤝 Credits & licence

- **ASL base page:** adapted from the Hugging Face Space [`naik123/sign-language-reader`](https://huggingface.co/spaces/naik123/sign-language-reader). The original Space declares no licence, so the base code remains “all rights reserved by its author”; the credit is kept and our changes are listed separately in [`NOTICE.md`](NOTICE.md). Please check `NOTICE.md` before reusing the base ASL code.
- **ISL letters:** trained locally on Kaggle ISL alphabet photos; raw datasets and checkpoints stay out of Git. Reference-photo check uses 23 images in `data/sample_letter_photos/`.
- **Built with:** [MediaPipe Hands](https://developers.google.com/mediapipe), [ONNX Runtime Web](https://onnxruntime.ai/), [PyTorch](https://pytorch.org/), [Vercel](https://vercel.com/).
- **Dataset reference:** INCLUDE (Sridhar et al., ACM MM 2020) for future word-level work.

---

<div align="center">

**Found a bug, tried a letter, or want to suggest the next feature?**
[Open an issue](https://github.com/adityalokhande-ui/isl-translator/issues) · [Try the live demo](https://isl-translator-alpha.vercel.app/with-isl.html)

<sub>Last updated: December 2026 · Current checkpoint: <code>v0.4-isl-letters</code></sub>

</div>
