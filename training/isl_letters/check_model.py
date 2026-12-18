"""Run the exported ONNX model on one image with the SAME preprocessing as the browser add-on.

  python check_model.py --model isl_model.onnx --labels class_labels.json --image some_hand.jpg [--flip]

Use it to separate "model problem" from "browser problem": if this prints the right letter for a
cropped hand photo but the web page does not, the difference is crop/mirror/lighting in the browser.
"""
import argparse
import json

import cv2
import numpy as np
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path, flip=False):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"cannot read image: {path}")
    rgb = cv2.cvtColor(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    if flip:
        rgb = rgb[:, ::-1]
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="isl_model.onnx")
    ap.add_argument("--labels", default="class_labels.json")
    ap.add_argument("--image", required=True)
    ap.add_argument("--flip", action="store_true")
    a = ap.parse_args()
    labels = json.load(open(a.labels, encoding="utf-8"))
    names = [labels[k] for k in sorted(labels, key=int)]
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    logits = sess.run(None, {sess.get_inputs()[0].name: preprocess(a.image, a.flip)})[0][0]
    p = np.exp(logits - logits.max()); p /= p.sum()
    for i in np.argsort(-p)[:3]:
        print(f"{names[i]:8s} {p[i]*100:5.1f}%")


if __name__ == "__main__":
    main()
