"""Train the ISL A-Z recogniser on the real sign photos with robust augmentation.

Example (from training/isl_letters):
  python train_letters.py --source dataset_arc --epochs 16
Outputs: isl_model.onnx, class_labels.json, isl_model_best.pt, isl_metrics.json
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from letters_data import (
    CLASS_NAMES,
    LETTERS,
    MEAN,
    STD,
    IMG_SIZE,
    ISLLettersDataset,
    eval_preprocess_bgr,
    image_to_model_tensor,
    read_bgr,
    reference_photo_paths,
)


def build_model(num_classes: int, pretrained: bool = True):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def class_weights(dataset: ISLLettersDataset, device: torch.device) -> torch.Tensor:
    counts = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    for _, label in dataset.samples:
        counts[label] += 1
    counts[CLASS_NAMES.index("no_sign")] = max(1, dataset.no_sign_count)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    running_loss, correct, total = 0.0, 0, 0
    truth, predictions, probabilities = [], [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
        probs = torch.softmax(logits.detach(), dim=1)
        pred = probs.argmax(dim=1)
        running_loss += loss.item() * labels.size(0)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        truth.extend(labels.detach().cpu().tolist())
        predictions.extend(pred.detach().cpu().tolist())
        probabilities.extend(probs.detach().cpu().tolist())
    return {
        "loss": running_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "truth": truth,
        "predictions": predictions,
        "probabilities": probabilities,
    }


@torch.no_grad()
def evaluate_reference_photos(model, folder: Path, device, framing="raw") -> dict:
    pairs = reference_photo_paths(folder)
    if not pairs:
        return {"count": 0, "accuracy": None, "correct": [], "wrong": []}
    model.eval()
    correct, wrong = [], []
    for letter, path in pairs:
        image = eval_preprocess_bgr(read_bgr(path), framing)
        tensor = torch.from_numpy(image_to_model_tensor(image)).to(device)
        pred = int(model(tensor).argmax(dim=1).item())
        pred_name = CLASS_NAMES[pred]
        if pred_name == letter:
            correct.append(letter)
        else:
            wrong.append({"expected": letter, "predicted": pred_name})
    return {
        "count": len(pairs),
        "accuracy": len(correct) / len(pairs),
        "correct": correct,
        "wrong": wrong,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="dataset_arc")
    parser.add_argument("--reference-photos", default=r"..\..\data\sample_letter_photos")
    parser.add_argument("--output", default="isl_model.onnx")
    parser.add_argument("--labels", default="class_labels.json")
    parser.add_argument("--checkpoint", default="isl_model_best.pt")
    parser.add_argument("--metrics", default="isl_metrics.json")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--frozen-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--no-sign-train", type=int, default=1800)
    parser.add_argument("--no-sign-val", type=int, default=300)
    parser.add_argument("--max-train-per-class", type=int, default=240,
                        help="Evenly spaced frames per letter used for training (source frames repeat heavily). 0 = all.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    max_train = args.max_train_per_class if args.max_train_per_class and args.max_train_per_class > 0 else None
    train_dataset = ISLLettersDataset(
        args.source, train=True, seed=args.seed,
        no_sign_train=args.no_sign_train, no_sign_val=args.no_sign_val,
        max_train_per_class=max_train,
    )
    val_dataset = ISLLettersDataset(
        args.source, train=False, seed=args.seed,
        no_sign_train=args.no_sign_train, no_sign_val=args.no_sign_val,
        val_variant="raw",
    )
    shifted_val_dataset = ISLLettersDataset(
        args.source, train=False, seed=args.seed,
        no_sign_train=args.no_sign_train, no_sign_val=args.no_sign_val,
        val_variant="shifted",
    )
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=1, pin_memory=pin, persistent_workers=True,
    )
    shifted_val_loader = DataLoader(
        shifted_val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=1, pin_memory=pin, persistent_workers=True,
    )
    print(f"Train: {len(train_dataset)} samples ({train_dataset.positive_count} letters + {train_dataset.no_sign_count} no_sign)", flush=True)
    print(f"Validation: {len(val_dataset)} raw studio samples + {len(shifted_val_dataset)} background-shifted samples", flush=True)
    ref_folder = Path(args.reference_photos)

    model = build_model(len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_dataset, device), label_smoothing=args.label_smoothing)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    head_optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    best_score = (-1.0, -1.0)
    best_state = copy.deepcopy(model.state_dict())
    history = []
    started = time.time()

    optimizer = head_optimizer
    scheduler = None
    for epoch in range(args.epochs):
        if epoch == args.frozen_epochs:
            for parameter in model.features.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.fine_tune_learning_rate, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.frozen_epochs), eta_min=1e-5,
            )
        train_dataset.set_epoch(epoch)
        train_stats = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        if scheduler is not None:
            scheduler.step()
        val_stats = run_epoch(model, val_loader, criterion, None, device, train=False)
        shifted_stats = run_epoch(model, shifted_val_loader, criterion, None, device, train=False)
        ref_stats = evaluate_reference_photos(model, ref_folder, device, "raw")
        ref_txt = f"{ref_stats['accuracy']*100:.1f}%" if ref_stats["accuracy"] is not None else "n/a"
        elapsed = time.time() - started
        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} [{elapsed:6.1f}s] "
            f"train loss={train_stats['loss']:.4f} acc={train_stats['accuracy']:.4f} | "
            f"val raw={val_stats['accuracy']:.4f} shift={shifted_stats['accuracy']:.4f} | "
            f"ref-photo acc={ref_txt} ({ref_stats['count'] - len(ref_stats['wrong'])}/{ref_stats['count']})",
            flush=True,
        )
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_stats["loss"], "train_accuracy": train_stats["accuracy"],
            "val_raw_accuracy": val_stats["accuracy"], "val_raw_loss": val_stats["loss"],
            "val_shifted_accuracy": shifted_stats["accuracy"], "val_shifted_loss": shifted_stats["loss"],
            "ref_accuracy": ref_stats["accuracy"],
        })
        # Model selection uses the background-shifted validation split (held-out frames)
        # only; reference photos are reported, never used for selection.
        score = (round(shifted_stats["accuracy"], 4), round(val_stats["accuracy"], 4), -shifted_stats["loss"])
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, args.checkpoint)

    model.load_state_dict(best_state)
    val_stats = run_epoch(model, val_loader, criterion, None, device, train=False)
    shifted_stats = run_epoch(model, shifted_val_loader, criterion, None, device, train=False)
    ref_raw = evaluate_reference_photos(model, ref_folder, device, "raw")
    ref_pad = evaluate_reference_photos(model, ref_folder, device, "reflect_pad")

    # Flipped reference-photo sanity check (mirror toggle in the UI).
    with torch.no_grad():
        model.eval()
        pairs = reference_photo_paths(ref_folder)
        correct = 0
        for letter, path in pairs:
            image = eval_preprocess_bgr(read_bgr(path), "raw")[:, ::-1].copy()
            tensor = torch.from_numpy(image_to_model_tensor(image)).to(device)
            if CLASS_NAMES[int(model(tensor).argmax(dim=1).item())] == letter:
                correct += 1
        ref_flip = {"count": len(pairs), "accuracy": correct / max(1, len(pairs))}

    label_ids = list(range(len(CLASS_NAMES)))
    ys = np.asarray(val_stats["truth"])
    ps = np.asarray(val_stats["predictions"])
    matrix = confusion_matrix(ys, ps, labels=label_ids)
    np.save("validation_confusion_matrix.npy", matrix)
    report = classification_report(ys, ps, labels=label_ids, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    sys_ = np.asarray(shifted_stats["truth"])
    pss = np.asarray(shifted_stats["predictions"])
    shifted_matrix = confusion_matrix(sys_, pss, labels=label_ids)
    np.save("validation_confusion_matrix_shifted.npy", shifted_matrix)
    shifted_report = classification_report(sys_, pss, labels=label_ids, target_names=CLASS_NAMES,
                                            output_dict=True, zero_division=0)
    print("\nStudio validation (same signer/backdrop, near-repeated frames; sanity only):")
    print(classification_report(ys, ps, labels=label_ids, target_names=CLASS_NAMES, zero_division=0))
    print(f"\nBackground-shifted validation (held-out frames, generated backgrounds, selection metric): "
          f"{shifted_stats['accuracy']:.4f}, macro F1 {shifted_report['macro avg']['f1-score']:.4f}")
    print(f"Reference photos raw: {ref_raw['count'] - len(ref_raw['wrong'])}/{ref_raw['count']} = {ref_raw['accuracy']:.4f}")
    if ref_raw["wrong"]:
        print("  wrong:", ref_raw["wrong"])
    print(f"Reference photos padded: {ref_pad['accuracy']:.4f}; mirrored: {ref_flip['accuracy']:.4f}")

    # Export ONNX with a dynamic batch axis.
    model.eval().cpu()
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
    metrics = {
        "device": str(device),
        "source": str(Path(args.source).resolve()),
        "classes": CLASS_NAMES,
        "train_samples": len(train_dataset), "validation_samples": len(val_dataset),
        "train_letters": train_dataset.positive_count, "train_no_sign": train_dataset.no_sign_count,
        "val_letters": val_dataset.positive_count, "val_no_sign": val_dataset.no_sign_count,
        "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
        "history": history,
        "studio_validation_accuracy": val_stats["accuracy"],
        "studio_validation_loss": val_stats["loss"],
        "studio_classification_report": report,
        "shifted_validation_accuracy": shifted_stats["accuracy"],
        "shifted_validation_loss": shifted_stats["loss"],
        "shifted_classification_report": shifted_report,
        "model_selection": "background-shifted validation accuracy (held-out frames), then raw studio accuracy",
        "reference_photos": {"raw": ref_raw, "reflect_pad": ref_pad, "mirrored": ref_flip},
        "training_seconds": round(time.time() - started, 1),
        "split_note": "Studio frames repeat (same signer/backdrop); studio validation is a leakage-prone sanity check, not a live-webcam accuracy estimate. Shifted validation uses generated backgrounds on held-out frames.",
    }
    with open(args.metrics, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"Exported {args.output}; labels {args.labels}; metrics {args.metrics}")


if __name__ == "__main__":
    main()
