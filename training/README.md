# Training (M2)

Run order (Colab or local, Python 3.11/3.12 recommended; 3.9 and 3.10 are past end-of-life):

```
pip install -r requirements.txt
python test_features.py                          # sanity checks, should print: features OK
python test_js_parity.py                         # browser code matches Python (needs Node.js)
python benchmark.py --smoke                      # pipeline check on synthetic data (numbers are meaningless)

python extract_landmarks.py --download-models    # one time; needs internet
python extract_landmarks.py --smoke              # prints shapes for the first video under ../data/raw
python extract_landmarks.py                      # ../data/raw/<SIGN>/<signer>_<nn>.mp4 -> ../data/landmarks/...

python benchmark.py --data ../data/landmarks --test-signers s3 --models rf,svm,gru,transformer
python benchmark.py --data ../data/landmarks --test-signers s3 --models rf --learning-curve
```

Outputs go to `../results/`: `results.json`, `confusion_<model>.csv`, `labels.json`, and `gru_weights.json`
(the GRU as plain JSON for `web/js/gru.js`, including a PyTorch-computed check vector the browser verifies on load).

What is tested and what is not (as of this commit):
- Tested: Python-to-JavaScript feature parity and the JS GRU runner (NumPy reference); feature maths, augmentation, trimming/resampling, RF/SVM benchmark, learning curve (synthetic data).
- NOT tested: `extract_landmarks.py` against real videos and downloaded models; the GRU/Transformer code (needs PyTorch).
  Run the two smoke commands above first and send me any error text.

Honest evaluation rules: hold out a whole signer (`--test-signers`), keep INCLUDE's official test split
(name those clips `incTest_*.npz`), and report the learning curve you measured, not assumed numbers.
