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

The ISL button reports "model missing" until `isl_model.onnx` and `class_labels.json` are placed in `web\isl_model\`.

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
- ISL add-on: `with-isl.html`, `isl-letters.js`, `isl_model/` (model files go here after training)
- Future word-recognition modules: `js/`

Training scripts, datasets, reports and sample media stay out of the deployed site.

## 5. Before publishing

- The base ASL app has no licence file (see `NOTICE.md`); permission from the Space author is still unconfirmed. Keep the credit and check before making it widely public.
- Never commit personal recordings, large datasets, `.venv`, or environment tokens.
- After deployment, camera access works because Vercel serves the site over HTTPS.
