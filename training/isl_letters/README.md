# ISL letters: train an image model and plug it into the ASL page

Your two scripts (`prepare_dataset.py`, `train.py`) are used unchanged. ASL stays the original rule-based
classifier; ISL is a trained MobileNetV3 image model running in the browser (ONNX Runtime Web).

1. Put your ISL alphabet images here: `dataset/a/*.jpg ... dataset/z/*.jpg` (and optionally `background_images/`).
   `prepare_dataset.py` needs at least train + validation images per class (default 350 + 80). For a quick first try:
   `--train-per-class 150 --validation-per-class 40`.
2. `pip install -r requirements-letters.txt` (first `train.py` run downloads the pretrained MobileNet weights, so be online).
3. `python prepare_dataset.py --source dataset --output prepared_dataset`
   (If `background_images/` does not exist the script simply generates its own backgrounds; it does not fail.)
4. `python train.py --dataset prepared_dataset --epochs 8`   (slow on a CPU laptop; use `--epochs 3` first, or Google Colab)
   If `train.py` fails at the very end during the ONNX export, nothing is lost: the best weights are already saved in
   `isl_model_best.pt`. Send the error text instead of retraining.
5. Copy `isl_model.onnx` and `class_labels.json` into `web/isl_model/`.
6. Optional check: `python check_model.py --model isl_model.onnx --labels class_labels.json --image some_hand.jpg`
7. In `web/`: `python -m http.server 8000`, open http://localhost:8000/with-isl.html, click **ISL**.
   (`http://localhost:8000/` is still your untouched ASL page.)

Try-and-error knobs in ISL mode (the small box shows exactly what the model sees):
mirror input, crop padding, minimum confidence. Change one at a time and watch the top-3 line.

Caution: validation accuracy here is measured on the SAME kind of synthetic composites it trained on, so it will look
better than live webcam accuracy. Judge the model with the live prompted test (20 trials per letter, a signer not in
the training images).

What was verified: your two scripts are unchanged; `prepare_dataset.py` ran on fake images; the browser code's ONNX call
matches Python to ~4e-8 on a dummy model; unit tests pass with your real ASL files. NOT verified: `train.py` itself (no PyTorch here),
the real model's accuracy, and the page in a live browser.
