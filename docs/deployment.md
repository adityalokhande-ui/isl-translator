# Deployment and publishing

## Live deployment (done)

- GitHub repository: <https://github.com/adityalokhande-ui/isl-translator>
- Vercel project: `sign-and-see/isl-translator`, connected to the GitHub repo with Root Directory `web` and Production Branch `main`.
- Live URLs:
  - ASL page: <https://isl-translator-alpha.vercel.app/>
  - ASL + ISL letters page: <https://isl-translator-alpha.vercel.app/with-isl.html>
- Pushing to `main` on GitHub automatically redeploys the site from `web/`.

## 1. Run the website locally

Camera access needs `localhost` or HTTPS, so do not open the HTML files directly from File Explorer.

```powershell
cd C:\isl-translator\web
python -m http.server 8000
```

Open:

- `http://localhost:8000/` — original ASL page (unchanged base app)
- `http://localhost:8000/with-isl.html` — ASL page with the ISL letters add-on

The ISL model (`isl_model.onnx` and `class_labels.json`) is bundled in `web\isl_model\`. Click **ISL** in the page header to load it; `ISL model ready` appears when loaded. The tuning panel above the camera shows the exact crop the model sees and lets you adjust crop padding (default `0.30`), minimum confidence (default `0.40`) and mirror input. The top guess is shown even below the confidence threshold as a pulsing pending letter with its percentage; only guesses at/above the threshold held for 5 model frames become stable and are added to the text. The panel also shows `Hands: n/2`. Clicking **ASL** restores the original ASL classifier and its original MediaPipe hand settings. If the two model files are missing, the status reads `ISL model missing: put isl_model.onnx + class_labels.json in web/isl_model/`.

Current bundled model: 160×160 MobileNetV3-small, 27 classes, **epoch-16 checkpoint** of a 24-epoch run that was stopped at epoch 17 to save RAM. Epoch-16 validation: 99.48% raw studio composites, 98.97% background-shifted composites. Independent 23 reference photos (never trained on): 21.7% (5/23) full-frame, 31.8–36.4% (7–8/22) with MediaPipe hand crops. Fake-webcam Chrome E2E on the final defaults: A 85%, B 74%, L 95%, Z 93%; reference-photo L feed shows stable L at 46%. These are local/offline checks, not a live-webcam accuracy claim — real signers and lighting still need testing.

When changing `web/isl-letters.js`, the model or labels, bump `ASSET_VERSION` in `web/isl-letters.js` (currently `20261219a`) and the `?v=` query on the script tag in `with-isl.html` so browsers fetch the new files instead of a cached copy.

## 2. GitHub repository

The project is a local Git repository on branch `main`, inside the project folder (not inside OneDrive).

Repository name: `isl-translator`  
GitHub account: `adityalokhande-ui`

If the repository does not exist yet, create an empty repository on GitHub (no README, no .gitignore), then connect and push:

```powershell
cd C:\isl-translator
git remote add origin https://github.com/adityalokhande-ui/isl-translator.git
git push -u origin main
```

If Git asks for credentials, sign in through the Git Credential Manager browser window.

## 3. Deploy the static site on Vercel

The website is the `web` folder; training and datasets are not uploaded to Vercel.

### Option A — Vercel dashboard (recommended)

1. Go to <https://vercel.com/new> and sign in with GitHub.
2. Import the `adityalokhande-ui/isl-translator` repository.
3. Set **Root Directory** to `web`.
4. Framework preset: **Other**.
5. Leave Build Command and Output Directory at their defaults/empty.
6. Click **Deploy**.

Every push to `main` that changes `web/` will then redeploy automatically.

### Option B — Vercel CLI

From the `web` folder:

```powershell
cd C:\isl-translator\web
npx vercel login
npx vercel --prod
```

## 4. What gets published

Only `web/` is served. It currently contains:

- ASL page: `index.html`, `app.js`, `gesture-classifier.js`, `words.js`, `styles.css`
- ISL add-on: `with-isl.html`, `isl-letters.js`, `isl_guide/a.jpg` … `isl_guide/z.jpg` (26 guide photos), `isl_model/isl_model.onnx` (~6.2 MB), `isl_model/class_labels.json`, `isl_model/README.txt`, and the local Node test `tests/test_isl_letters.js`
- Future word-recognition modules: `js/`

Training scripts, datasets, reports and sample media stay out of the deployed site.

## 5. Before publishing

- The base ASL app has no licence file (see `NOTICE.md`); permission from the Space author is still unconfirmed. Keep the credit and check before making it widely public.
- Never commit personal recordings, large datasets, `.venv`, or environment tokens.
- `isl_model.onnx` (~6.2 MB) and the 26 guide photos are fine for Vercel's static hosting, but keep training checkpoints/datasets out of `web/` (they are not there now).
- Do not quote the 99% studio synthetic validation as live-webcam accuracy; the honest independent check is the 23 reference photos (21.7% full-frame / 31.8–36.4% hand-cropped) and the local fake-webcam tests.
- After deployment, camera access works because Vercel serves the site over HTTPS.
