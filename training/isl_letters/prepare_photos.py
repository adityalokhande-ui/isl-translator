"""Prepare REAL-PHOTO ISL alphabet images for train.py (use this instead of prepare_dataset.py for photo datasets).

prepare_dataset.py is for segmented hands on black backgrounds. If your images are ordinary photos (any background,
people, water, sand ...), it would recolour and cut them up. This script keeps the photos untouched and only
  1. splits each letter into train / validation (by file),
  2. builds the extra 'no_sign' class that train.py requires.

Run from training\\isl_letters:
  python prepare_photos.py --source dataset --output prepared_dataset
  python prepare_photos.py --source dataset --output prepared_dataset --no-sign-dir my_negatives   # recommended

--no-sign-dir: a folder of your own photos where NO letter is being signed (empty room, your face, hands resting, hands
mid-movement). Real negatives from your own webcam/phone make the model much less trigger-happy.
Then:  python train.py --dataset prepared_dataset --epochs 3
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIZE = 224


def read(path):
    img = cv2.imread(str(path))
    if img is None:
        raise OSError(f"cannot read {path}")
    return img


def save(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def synthetic_background(rng):
    top, bottom = rng.integers(20, 220, 3).astype(np.float32), rng.integers(20, 220, 3).astype(np.float32)
    mix = np.linspace(0, 1, SIZE, dtype=np.float32)[:, None, None]
    bg = np.repeat(top * (1 - mix) + bottom * mix, SIZE, axis=1)
    return np.clip(bg + rng.normal(0, rng.uniform(2, 14), bg.shape), 0, 255).astype(np.uint8)


def corner_patch(img, rng):
    """Small patch from a top corner (hands are usually in the middle), enlarged: background-only look."""
    h, w = img.shape[:2]
    s = int(rng.integers(max(24, h // 5), max(30, h // 3)))
    x = int(rng.choice([0, w - s])); y = int(rng.integers(0, max(1, h // 4)))
    return cv2.resize(img[y:y + s, x:x + s], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def blurred(img, rng):
    """Heavily blurred photo: colours and layout of a real scene, but no readable hand shape."""
    k = int(rng.choice([31, 41, 51]))
    return cv2.GaussianBlur(cv2.resize(img, (SIZE, SIZE)), (k, k), 0)


def user_negative(img, rng):
    h, w = img.shape[:2]
    s = int(rng.integers(int(min(h, w) * 0.5), min(h, w) + 1))
    x, y = int(rng.integers(0, w - s + 1)), int(rng.integers(0, h - s + 1))
    out = cv2.resize(img[y:y + s, x:x + s], (SIZE, SIZE))
    return out[:, ::-1] if rng.random() < 0.5 else out


def make_no_sign(sources, neg_images, count, rng):
    out = []
    for i in range(count):
        if neg_images and rng.random() < 0.5:
            out.append(user_negative(neg_images[int(rng.integers(len(neg_images)))], rng))
            continue
        kind = i % 3
        if kind == 0 or not sources:
            out.append(synthetic_background(rng))
        elif kind == 1:
            out.append(corner_patch(read(sources[int(rng.integers(len(sources)))]), rng))
        else:
            out.append(blurred(read(sources[int(rng.integers(len(sources)))]), rng))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="dataset")
    ap.add_argument("--output", default="prepared_dataset")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--no-sign-train", type=int, default=600)
    ap.add_argument("--no-sign-validation", type=int, default=120)
    ap.add_argument("--no-sign-dir", default="")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); rng = np.random.default_rng(a.seed)
    src, out = Path(a.source), Path(a.output)
    if not src.is_dir():
        raise SystemExit(f"Folder not found: {src.resolve()}")
    if out.exists():
        shutil.rmtree(out)

    train_src, val_src, letters, tiny = [], [], [], []
    for d in sorted(p for p in src.iterdir() if p.is_dir() and len(p.name) == 1 and p.name.isalpha()):
        L = d.name.lower()
        files = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXT)
        if not files:
            continue
        random.shuffle(files)
        if len(files) == 1:
            tr, va = files, files
            tiny.append(L)
        else:
            n_val = max(1, round(len(files) * a.val_frac))
            tr, va = files[n_val:], files[:n_val]
        letters.append(L)
        for i, p in enumerate(tr):
            save(out / "train" / L / f"{i:05d}.jpg", read(p))
        for i, p in enumerate(va):
            save(out / "validation" / L / f"{i:05d}.jpg", read(p))
        train_src += tr; val_src += va
    if not letters:
        raise SystemExit("No letter folders with images found (expected dataset/a, dataset/b, ...).")

    neg = []
    if a.no_sign_dir:
        neg = [read(p) for p in sorted(Path(a.no_sign_dir).rglob("*")) if p.suffix.lower() in EXT]
        print(f"Using {len(neg)} of your own negative photos.")
    # validation negatives come from validation sources only, so train and validation never share a photo
    for split, srcs, count in (("train", train_src, a.no_sign_train), ("validation", val_src, a.no_sign_validation)):
        for i, img in enumerate(make_no_sign(srcs, neg, count, rng)):
            save(out / split / "no_sign" / f"{i:05d}.jpg", img)

    n_tr = sum(1 for _ in (out / "train").rglob("*.jpg")); n_va = sum(1 for _ in (out / "validation").rglob("*.jpg"))
    print(f"Letters: {''.join(letters)}  |  train images: {n_tr}  validation images: {n_va}  -> {out}")
    miss = sorted(set("abcdefghijklmnopqrstuvwxyz") - set(letters))
    if miss:
        print("NOTE: no images for letters:", "".join(miss), "(the model will not know them)")
    if tiny:
        print("WARNING: only 1 image for", "".join(tiny), "- the same image is used for train AND validation there.")
    if len(train_src) / len(letters) < 30:
        print("WARNING: fewer than 30 training photos per letter on average; expect a weak model. Add more images per letter.")
    print("NOTE: if your files are near-duplicate augmentations of the same shots, the random split leaks and validation accuracy will look too good.")


if __name__ == "__main__":
    main()
