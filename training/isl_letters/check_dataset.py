"""Check (and optionally fix) your ISL alphabet image folder BEFORE running prepare_dataset.py.

Run from training\\isl_letters:
  python check_dataset.py --source dataset                 # report only
  python check_dataset.py --source dataset --convert       # also turn png/jpeg/bmp/webp into .jpg (originals are kept)

Why: prepare_dataset.py reads ONLY files ending in .jpg, one folder per letter (a..z), and it expects a light hand on a
near-black background (it cuts the hand out by brightness).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

LABELS = list("abcdefghijklmnopqrstuvwxyz")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def hand_fraction(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return float((cv2.resize(img, (224, 224)) > 10).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="dataset")
    ap.add_argument("--convert", action="store_true")
    ap.add_argument("--need", type=int, default=190, help="images needed per letter (train + validation). 190 for the quick run, 430 for the defaults")
    a = ap.parse_args()
    src = Path(a.source)
    if not src.is_dir():
        raise SystemExit(f"Folder not found: {src.resolve()}\nCreate it and put one sub-folder per letter inside (a, b, ... z).")
    extra = sorted(p.name for p in src.iterdir() if p.is_dir() and p.name not in LABELS)
    problems, fractions, total = 0, [], 0
    print(f"{'letter':<7}{'.jpg':>7}{'other':>7}")
    for L in LABELS:
        d = src / L
        if not d.is_dir():
            print(f"{L:<7}MISSING FOLDER"); problems += 1; continue
        files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT]
        jpgs = [p for p in files if p.suffix.lower() == ".jpg"]
        others = [p for p in files if p.suffix.lower() != ".jpg"]
        if a.convert:
            for p in others:
                img = cv2.imread(str(p))
                if img is None:
                    print("  unreadable, skipped:", p); continue
                out = p.with_suffix(".jpg")
                if out.exists():
                    out = p.with_name(p.stem + "_conv.jpg")
                cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                jpgs.append(out)
            others = []
        print(f"{L:<7}{len(jpgs):>7}{len(others):>7}" + ("   <-- needs --convert" if others else "") + (f"   <-- need {a.need}+" if len(jpgs) < a.need else ""))
        total += len(jpgs)
        if len(jpgs) < a.need or others:
            problems += 1
        for p in jpgs[:5]:
            f = hand_fraction(p)
            if f is not None:
                fractions.append(f)
    print(f"\nTotal .jpg images: {total}")
    if extra:
        print("Ignored extra folders:", ", ".join(extra))
    if fractions:
        med = float(np.median(fractions))
        print(f"Median share of non-dark pixels in sample images: {med:.0%}")
        if med > 0.85:
            print("WARNING: images do not look like a light hand on a near-black background. prepare_dataset.py cuts the hand out by\n"
                  "brightness, so with these images the whole picture would be treated as 'hand'. Show me one sample image.")
            problems += 1
    print("\nRESULT:", "OK, you can run prepare_dataset.py" if problems == 0 else f"{problems} problem(s) above; fix them first")


if __name__ == "__main__":
    main()
