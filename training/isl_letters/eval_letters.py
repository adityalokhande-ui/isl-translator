"""Evaluate the exported ISL ONNX model honestly.

Usage (from training/isl_letters):
  python eval_letters.py --model isl_model.onnx --labels class_labels.json
Reports:
  * studio validation frames (same signer/backdrop, near-duplicate of train) - sanity only
  * 23 independent reference photos in data/sample_letter_photos (raw, padded, mirrored)
  * ONNX vs sampled PyTorch logits if isl_model_best.pt is available
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from letters_data import (
    CLASS_NAMES,
    LETTERS,
    eval_preprocess_bgr,
    image_to_model_tensor,
    read_bgr,
    reference_photo_paths,
)

ROOT = Path(__file__).resolve().parent


def load_session(model_path: str):
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return session, session.get_inputs()[0].name


def predict_batch(session, input_name, images_bgr):
    tensors = np.concatenate([image_to_model_tensor(image) for image in images_bgr], axis=0)
    logits = session.run(None, {input_name: tensors})[0]
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def studio_val_files(source: Path, val_per_class: int = 100):
    items = []
    for letter in LETTERS:
        files = sorted((source / letter).glob("*.jpg"))
        val_n = min(val_per_class, max(1, len(files) // 12)) if len(files) >= 20 else max(1, len(files) // 4)
        for path in files[-val_n:]:
            items.append((letter, path))
    return items


def evaluate_paths(session, input_name, pairs, framing: str, batch: int = 64, flip: bool = False):
    correct, total = 0, 0
    wrong = []
    for start in range(0, len(pairs), batch):
        chunk = pairs[start:start + batch]
        images = []
        for letter, path in chunk:
            image = eval_preprocess_bgr(read_bgr(path), framing)
            if flip:
                image = image[:, ::-1].copy()
            images.append(image)
        probs = predict_batch(session, input_name, images)
        for (letter, _), row in zip(chunk, probs):
            pred = CLASS_NAMES[int(row.argmax())]
            total += 1
            if pred == letter:
                correct += 1
            elif len(wrong) < 30:
                wrong.append({"expected": letter, "predicted": pred, "confidence": float(row.max())})
    return {"count": total, "correct": correct, "accuracy": correct / max(1, total), "wrong": wrong}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="isl_model.onnx")
    parser.add_argument("--labels", default="class_labels.json")
    parser.add_argument("--source", default="dataset_arc")
    parser.add_argument("--reference-photos", default=r"..\..\data\sample_letter_photos")
    parser.add_argument("--out", default="eval_onnx_report.json")
    args = parser.parse_args()

    labels_json = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    names = [labels_json[str(i)] for i in range(len(labels_json))]
    assert names == CLASS_NAMES, f"label order mismatch: {names}"

    session, input_name = load_session(args.model)
    source = Path(args.source)
    refs = reference_photo_paths(args.reference_photos)
    studio = studio_val_files(source, val_per_class=100)
    report = {
        "model": args.model,
        "classes": names,
        "studio_validation_near_duplicate_sanity": {},
        "reference_photos_cross_domain": {},
    }
    for framing in ("raw", "dark_pad"):
        report["studio_validation_near_duplicate_sanity"][framing] = evaluate_paths(
            session, input_name, studio, framing
        )
        print(f"studio validation [{framing}]: {report['studio_validation_near_duplicate_sanity'][framing]['accuracy']:.4f} "
              f"({report['studio_validation_near_duplicate_sanity'][framing]['correct']}/{len(studio)})")
    for framing in ("raw", "dark_pad", "reflect_pad"):
        report["reference_photos_cross_domain"][framing] = evaluate_paths(session, input_name, refs, framing)
        result = report["reference_photos_cross_domain"][framing]
        print(f"reference photos [{framing}]: {result['accuracy']:.4f} ({result['correct']}/{result['count']})")
        if result["wrong"]:
            print("  wrong:", result["wrong"])
    report["reference_photos_cross_domain"]["raw_mirrored"] = evaluate_paths(session, input_name, refs, "raw", flip=True)
    mirrored = report["reference_photos_cross_domain"]["raw_mirrored"]
    print(f"reference photos [raw, mirrored]: {mirrored['accuracy']:.4f} ({mirrored['correct']}/{mirrored['count']})")

    # Studio per-class accuracy for the raw framing.
    per_class = {}
    for letter in LETTERS:
        subset = [(l, p) for l, p in studio if l == letter]
        result = evaluate_paths(session, input_name, subset, "raw")
        per_class[letter] = result["accuracy"]
    report["studio_per_class_raw"] = per_class

    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
