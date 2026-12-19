"""Export a saved ISL letter checkpoint (isl_model_best.pt) to ONNX + class_labels.json.

The training script does this automatically after the final epoch; use this when a run was
stopped early and you want to deploy the best checkpoint saved so far.

Usage (from training/isl_letters):
  python export_model.py --checkpoint isl_model_best.pt --output isl_model.onnx --labels class_labels.json
"""
from __future__ import annotations

import argparse
import json

import torch

from letters_data import CLASS_NAMES, IMG_SIZE
from train_letters import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="isl_model_best.pt")
    parser.add_argument("--output", default="isl_model.onnx")
    parser.add_argument("--labels", default="class_labels.json")
    args = parser.parse_args()

    model = build_model(len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model, dummy, args.output,
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    labels = {str(index): name for index, name in enumerate(CLASS_NAMES)}
    with open(args.labels, "w", encoding="utf-8") as handle:
        json.dump(labels, handle, indent=2)
    print(f"Exported {args.output} ({IMG_SIZE}x{IMG_SIZE}, {len(CLASS_NAMES)} classes) and {args.labels}")


if __name__ == "__main__":
    main()
