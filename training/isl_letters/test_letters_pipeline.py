"""Unit tests for the ISL letters data pipeline (no training needed).

Run from training/isl_letters:  python test_letters_pipeline.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from letters_data import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMG_SIZE,
    LETTERS,
    NO_SIGN_INDEX,
    ISLLettersDataset,
    composite_hands,
    eval_preprocess_bgr,
    hand_mask,
    image_to_model_tensor,
    make_background,
    make_negative,
    random_view,
    reference_photo_paths,
)


def make_fake_source(root: Path, per_class: int = 6, size: int = 64) -> None:
    rng = np.random.default_rng(3)
    for letter in LETTERS:
        folder = root / letter
        folder.mkdir(parents=True)
        for index in range(per_class):
            image = np.full((size, size, 3), (40, 25, 15), np.uint8)  # dark BGR backdrop
            # warm skin-coloured blobs that the mask picks up
            color = (int(120 + index * 5), int(155 + index * 4), int(195 + index * 3))
            cx, cy = int(rng.integers(14, size - 14)), int(rng.integers(14, size - 14))
            cv2.circle(image, (cx, cy), int(rng.integers(9, 16)), color, -1)
            cv2.rectangle(image, (max(0, cx - 20), max(0, cy - 4)), (min(size - 1, cx + 20), min(size - 1, cy + 4)), color, -1)
            cv2.imwrite(str(folder / f"{index:04d}.jpg"), image)


def main() -> None:
    assert CLASS_NAMES == sorted(LETTERS + ["no_sign"])
    assert CLASS_NAMES[NO_SIGN_INDEX] == "no_sign"
    assert NO_SIGN_INDEX == 14, "keep the existing label order a..n, no_sign, o..z"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "src"
        make_fake_source(root)
        dataset = ISLLettersDataset(root, train=True, no_sign_train=4, no_sign_val=2, seed=1)
        val_dataset = ISLLettersDataset(root, train=False, no_sign_train=4, no_sign_val=2, seed=1)
        assert dataset.positive_count == 26 * 5, dataset.positive_count  # 6 files -> 1 val, 5 train
        assert dataset.no_sign_count == 4 and val_dataset.no_sign_count == 2
        assert dataset.positive_count + dataset.no_sign_count == len(dataset)
        train_files = {p for p, _ in val_dataset.samples}
        all_train = {p for p, _ in dataset.samples}
        assert train_files and all_train and not (train_files & all_train), "train/validation frames must not overlap"

        # mask / composite / negatives
        sample_path = dataset.samples[0][0]
        image = cv2.imread(sample_path)
        mask = hand_mask(image)
        assert mask.shape == image.shape[:2] and mask.dtype == np.uint8 and mask.max() > 0
        rng = np.random.default_rng(5)
        bg = make_background(rng)
        assert bg.shape == (IMG_SIZE, IMG_SIZE, 3) and bg.dtype == np.uint8
        comp = composite_hands(image, mask, rng, bg)
        assert comp.shape == (IMG_SIZE, IMG_SIZE, 3) and comp.dtype == np.uint8
        viewed = random_view(comp, rng)
        assert viewed.shape == comp.shape and viewed.dtype == np.uint8
        files = [p for p, _ in dataset.samples[:20]]
        for _ in range(6):
            neg = make_negative(files, rng)
            assert neg.shape == (IMG_SIZE, IMG_SIZE, 3) and neg.dtype == np.uint8

        # dataset tensors
        dataset.set_epoch(2)
        x, y = dataset[0]
        assert x.shape == (3, IMG_SIZE, IMG_SIZE) and x.dtype == torch.float32
        assert y == CLASS_TO_IDX["a"]
        x_neg, y_neg = dataset[dataset.positive_count]
        assert x_neg.shape == x.shape and y_neg == NO_SIGN_INDEX
        x_val, y_val = val_dataset[0]
        assert x_val.shape == x.shape and y_val == CLASS_TO_IDX["a"]
        shifted_val = ISLLettersDataset(root, train=False, no_sign_train=4, no_sign_val=2,
                                        seed=1, val_variant="shifted")
        x_shift, y_shift = shifted_val[0]
        assert x_shift.shape == x.shape and y_shift == CLASS_TO_IDX["a"]
        x_shift2, _ = shifted_val[0]
        assert torch.equal(x_shift, x_shift2), "shifted validation must be deterministic"
        assert not torch.equal(x_shift, x_val), "shifted validation must differ from raw frames"
        assert eval_preprocess_bgr(image).shape == (IMG_SIZE, IMG_SIZE, 3)
        assert eval_preprocess_bgr(image, "dark_pad").shape == (IMG_SIZE, IMG_SIZE, 3)
        assert eval_preprocess_bgr(image, "reflect_pad").shape == (IMG_SIZE, IMG_SIZE, 3)
        t = image_to_model_tensor(eval_preprocess_bgr(image))
        assert t.shape == (1, 3, IMG_SIZE, IMG_SIZE) and t.dtype == np.float32

        # determinism for validation and epoch-dependent training RNG
        a1, _ = val_dataset[0]
        a2, _ = val_dataset[0]
        assert torch.equal(a1, a2)
        t1, _ = dataset[0]
        dataset.set_epoch(3)
        t2, _ = dataset[0]
        assert not torch.equal(t1, t2), "training augmentation should vary with epoch"

    # reference photos helper (independent of dataset availability)
    root = Path(r"..\..\data\sample_letter_photos")
    pairs = reference_photo_paths(root)
    if pairs:
        letters = [letter for letter, _ in pairs]
        assert letters == sorted(letters) and len(set(letters)) == len(letters)
        assert all(letter in LETTERS for letter in letters)
    print("ISL letters data pipeline tests passed")


if __name__ == "__main__":
    main()
