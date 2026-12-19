"""Data pipeline for ISL A-Z letters trained from natural sign photos.

The Kaggle source images are real photos (two hands, dark studio backdrop, 128x128,
1,200 nearly-repeated frames per letter). The old prepare_dataset.py treated them as
cut-out hands on pure black, tinted the entire photo and pasted it onto random
backgrounds, which destroyed the hand shapes. This module keeps the real hand shapes:

* splits train/validation by contiguous end-of-class frames (no random frame leakage),
* segments the skin-coloured hands with a tight colour mask (no dark halo),
* composites the segmented hands onto varied room/cloth-like backgrounds at the scale
  the browser crop produces (~35-85% of the frame) and shifts hand colour/lighting,
* rotates/scales/shifts the finished crop with reflected borders (no black corners),
* adds torchvision colour/noise/blur/erasing augmentation online,
* synthesises ``no_sign`` negatives (background-only, blurred, partial, rotated, cut),
* offers a deterministic ``shifted`` validation variant (background-swapped held-out
  frames) used for model selection; raw studio frames are still evaluated separately.

All original source files stay untouched.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

IMG_SIZE = 160
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
LETTERS = list("abcdefghijklmnopqrstuvwxyz")
# Same order ImageFolder used before: a..n, no_sign, o..z.
CLASS_NAMES = sorted(LETTERS + ["no_sign"])
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
NO_SIGN_INDEX = CLASS_TO_IDX["no_sign"]


def hand_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Soft 0..255 mask of skin-coloured hand pixels in a source photo (BGR).

    Erode 1px after thresholding so the dark studio backdrop at the skin edge is not
    carried into composites (the old dilate+blur left a dark halo around every hand).
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Skin in these photos is warm (red/orange/yellow), unlike the dark blue backdrop.
    mask = ((((hue <= 30) | (hue >= 170)) & (sat >= 22) & (val >= 42))).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros_like(mask)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= 180:
            keep[labels == index] = 255
    keep = cv2.erode(keep, np.ones((3, 3), np.uint8), iterations=1)
    keep = cv2.GaussianBlur(keep, (3, 3), 0.6)
    return keep


def make_background(rng: np.random.Generator, size: int = IMG_SIZE) -> np.ndarray:
    """Generated room/cloth-like background (BGR uint8).

    Mostly muted wall/fabric colours (grey, beige, wood, pastel) with soft rectangles,
    ellipses and occasional cloth-like texture, plus a small share of saturated or dark
    backdrops so the model does not depend on a particular background style.
    """
    if rng.random() < 0.16:
        base = float(rng.uniform(8, 35))
        color_a = np.full(3, base, np.float32) + rng.uniform(-5, 5, 3).astype(np.float32)
        color_b = color_a * rng.uniform(0.6, 1.25)
    elif rng.random() < 0.22:
        color_a = rng.integers(30, 225, 3).astype(np.float32)
        color_b = rng.integers(30, 225, 3).astype(np.float32)
    else:
        base = float(rng.uniform(45, 230))
        tint = rng.uniform(-28, 28, 3).astype(np.float32)
        color_a = np.clip(base + tint + rng.uniform(-10, 10, 3), 20, 245).astype(np.float32)
        if rng.random() < 0.5:
            color_b = np.clip(color_a * rng.uniform(0.55, 1.25) + rng.uniform(-12, 12, 3), 15, 248)
        else:
            color_b = np.clip(color_a + rng.uniform(-45, 45, 3), 15, 248)
    axis = int(rng.integers(0, 2))
    ramp = np.linspace(0.0, 1.0, size, dtype=np.float32)
    if rng.random() < 0.5:
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    if axis == 0:
        mix = np.repeat(ramp[:, None, None], size, axis=1)
    else:
        mix = np.repeat(ramp[None, :, None], size, axis=0)
    background = color_a[None, None, :] * (1.0 - mix) + color_b[None, None, :] * mix
    mean_color = float(np.mean(color_a))
    for _ in range(int(rng.integers(0, 5))):
        x, y = (int(v) for v in rng.integers(0, size, 2))
        w, h = (int(v) for v in rng.integers(20, size, 2))
        tone = rng.uniform(0.55, 1.4)
        delta = rng.uniform(-35, 35, 3)
        color = tuple(int(c) for c in np.clip(mean_color * tone + delta, 10, 245))
        if rng.random() < 0.6:
            cv2.rectangle(background, (x, y), (min(size, x + w), min(size, y + h)), color, -1)
        else:
            cv2.ellipse(background, (x, y), (max(6, w // 2), max(6, h // 2)),
                        float(rng.uniform(0, 180)), 0, 360, color, -1)
    if rng.random() < 0.35:
        # Soft fabric / curtain / bedsheet-like texture.
        grid = rng.normal(0.0, 1.0, (int(rng.integers(3, 7)), int(rng.integers(3, 7)))).astype(np.float32)
        texture = cv2.resize(grid, (size, size), interpolation=cv2.INTER_CUBIC)
        ygrid, xgrid = np.mgrid[0:size, 0:size].astype(np.float32)
        angle = float(rng.uniform(0, np.pi))
        stripes = np.sin((xgrid * np.cos(angle) + ygrid * np.sin(angle)) * float(rng.uniform(0.08, 0.25))
                         + float(rng.uniform(0, 6.28)))
        background = background + (texture * float(rng.uniform(8, 22)) + stripes * float(rng.uniform(4, 14)))[..., None]
    noise = rng.normal(0.0, float(rng.uniform(1.5, 8.0)), background.shape)
    background = np.clip(background + noise, 0, 255).astype(np.uint8)
    kernel = int(rng.choice([3, 5, 9]))
    return cv2.GaussianBlur(background, (kernel, kernel), 0)


def random_view(image_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotate/scale/shift the finished crop with reflected borders (no black corners)."""
    if rng.random() < 0.15:
        return image_bgr
    angle = float(rng.uniform(-24.0, 24.0))
    scale = float(rng.uniform(0.95, 1.12))
    tx = float(rng.uniform(-0.06, 0.06)) * IMG_SIZE
    ty = float(rng.uniform(-0.06, 0.06)) * IMG_SIZE
    matrix = cv2.getRotationMatrix2D((IMG_SIZE / 2.0, IMG_SIZE / 2.0), angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    return cv2.warpAffine(image_bgr, matrix, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def composite_hands(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    background: np.ndarray | None = None,
    scale_range: tuple[float, float] = (0.45, 0.98),
    max_shift: float = 0.12,
) -> np.ndarray:
    """Paste masked hands onto a background, varying scale, placement and skin tone."""
    if background is None:
        background = make_background(rng, IMG_SIZE)
    canvas = background.copy()
    scale = float(rng.uniform(*scale_range))
    side = int(round(IMG_SIZE * scale))
    side = max(40, min(IMG_SIZE + 16, side))
    foreground = cv2.resize(image_bgr, (side, side), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(mask, (side, side), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    # Vary skin tone / lighting to cover different signers and webcams.
    if rng.random() < 0.80:
        gain = rng.uniform(0.62, 1.22, 3).astype(np.float32)
        gamma = float(rng.uniform(0.82, 1.18))
        fg = np.power(np.clip(foreground.astype(np.float32) / 255.0, 0.0, 1.0), gamma)
        foreground = np.clip(fg * gain[None, None, :] * 255.0, 0, 255).astype(np.uint8)
        if rng.random() < 0.35:
            hsv = cv2.cvtColor(foreground, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-6.0, 6.0))) % 180.0
            hsv[:, :, 1] *= float(rng.uniform(0.5, 1.2))
            hsv[:, :, 2] *= float(rng.uniform(0.8, 1.15))
            foreground = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.06:
        foreground = cv2.cvtColor(cv2.cvtColor(foreground, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    max_dx = int(round(IMG_SIZE * max_shift))
    cx = (IMG_SIZE - side) // 2 + (int(rng.integers(-max_dx, max_dx + 1)) if max_dx > 0 else 0)
    cy = (IMG_SIZE - side) // 2 + (int(rng.integers(-max_dx, max_dx + 1)) if max_dx > 0 else 0)
    # Keep roughly the whole hand inside the crop (allow only a tiny edge cut).
    cut = int(side * 0.04)
    x0 = max(-cut, min(IMG_SIZE - side + cut, cx))
    y0 = max(-cut, min(IMG_SIZE - side + cut, cy))
    left, top = max(0, x0), max(0, y0)
    right, bottom = min(IMG_SIZE, x0 + side), min(IMG_SIZE, y0 + side)
    if right <= left or bottom <= top:
        return canvas
    sx0, sy0 = left - x0, top - y0
    sx1, sy1 = sx0 + (right - left), sy0 + (bottom - top)
    region = canvas[top:bottom, left:right].astype(np.float32)
    fg = foreground[sy0:sy1, sx0:sx1].astype(np.float32)
    a = alpha[sy0:sy1, sx0:sx1, None]
    canvas[top:bottom, left:right] = np.clip(a * fg + (1.0 - a) * region, 0, 255).astype(np.uint8)
    return canvas


def degrade_like_webcam(image_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light downscale softness / sensor noise / compression artefacts."""
    out = image_bgr
    if rng.random() < 0.20:
        small = max(24, int(IMG_SIZE * rng.uniform(0.45, 0.8)))
        out = cv2.resize(cv2.resize(out, (small, small), interpolation=cv2.INTER_AREA),
                         (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.35:
        noise = rng.normal(0.0, float(rng.uniform(1.5, 7.0)), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        quality = int(rng.integers(25, 76))
        ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return out


def read_bgr(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"cannot read {path}")
    return image


def make_negative(files: list[str], rng: np.random.Generator) -> np.ndarray:
    """Synthetic negative frame for the no_sign class (generated from source frames)."""
    kind = rng.choice(["bg", "blur", "partial", "rotate", "cut"], p=[0.14, 0.14, 0.28, 0.20, 0.24])
    if kind == "bg":
        return make_background(rng)
    path = files[int(rng.integers(0, len(files)))]
    image = read_bgr(path)
    mask = hand_mask(image)
    background = make_background(rng)
    if kind == "partial":
        # Remove 35-58% of the hands from one side => a lone/partial hand, not a letter.
        cut_fraction = float(rng.uniform(0.35, 0.58))
        if rng.random() < 0.5:
            image[:, : int(image.shape[1] * cut_fraction)] = 0
            mask[:, : int(mask.shape[1] * cut_fraction)] = 0
        else:
            image[:, int(image.shape[1] * (1 - cut_fraction)):] = 0
            mask[:, int(mask.shape[1] * (1 - cut_fraction)):] = 0
        return degrade_like_webcam(composite_hands(image, mask, rng, background), rng)
    composed = composite_hands(image, mask, rng, background)
    if kind == "blur":
        k = int(rng.choice([17, 23, 31]))
        return cv2.GaussianBlur(composed, (k, k), 0)
    if kind == "rotate":
        turns = int(rng.integers(1, 4))
        return np.ascontiguousarray(np.rot90(composed, turns))
    # kind == "cut": shift so a large part of the hands is outside the frame
    shift_x = int(rng.choice([-1, 1]) * rng.integers(IMG_SIZE // 3, IMG_SIZE // 2))
    shift_y = int(rng.integers(-IMG_SIZE // 5, IMG_SIZE // 5))
    matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(composed, matrix, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REFLECT)


def _make_train_transforms() -> T.Compose:
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.25, hue=0.04),
        T.RandomGrayscale(p=0.08),
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.4))], p=0.22),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.10, scale=(0.02, 0.08), ratio=(0.4, 2.5)),
    ])


def _to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


class ISLLettersDataset(Dataset):
    """Returns (normalised float32 CHW tensor, class index) samples."""

    def __init__(
        self,
        source: str | Path,
        train: bool = True,
        epoch: int = 0,
        seed: int = 42,
        val_per_class: int = 100,
        no_sign_train: int = 2000,
        no_sign_val: int = 300,
        max_train_per_class: int | None = None,
        val_variant: str = "raw",
    ):
        if not train and val_variant not in ("raw", "shifted"):
            raise ValueError(f"unknown val_variant {val_variant!r}")
        self.source = Path(source)
        self.train = train
        self.epoch = epoch
        self.seed = seed
        self.val_variant = val_variant
        self.train_max_per_class = max_train_per_class
        self.train_tf = _make_train_transforms()
        self._mask_cache: dict[str, np.ndarray] = {}
        self.samples: list[tuple[str, int]] = []
        train_files: list[str] = []
        val_files: list[str] = []
        for letter in LETTERS:
            files = sorted(str(path) for path in (self.source / letter).glob("*.jpg"))
            if len(files) < 2:
                raise ValueError(f"need at least 2 images for class {letter} in {self.source / letter}")
            val_n = min(val_per_class, max(1, len(files) // 12)) if len(files) >= 20 else max(1, len(files) // 4)
            if val_n >= len(files):
                val_n = len(files) - 1
            class_train = files[:-val_n]
            class_val = files[-val_n:]
            if train and max_train_per_class and len(class_train) > max_train_per_class:
                picks = np.linspace(0, len(class_train) - 1, max_train_per_class).round().astype(int)
                class_train = [class_train[i] for i in sorted(set(picks.tolist()))]
            train_files.extend(class_train)
            val_files.extend(class_val)
            label = CLASS_TO_IDX[letter]
            for path in (class_train if train else class_val):
                self.samples.append((path, label))
        self.positive_count = len(self.samples)
        self.no_sign_count = no_sign_train if train else no_sign_val
        self._negative_pool = train_files if train else val_files
        self._length = self.positive_count + self.no_sign_count

    def __len__(self) -> int:
        return self._length

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _rng(self, index: int) -> np.random.Generator:
        return np.random.default_rng(self.seed + self.epoch * 1_000_003 + index * 7919)

    def _mask_for(self, path: str, image: np.ndarray) -> np.ndarray:
        mask = self._mask_cache.get(path)
        if mask is None:
            mask = hand_mask(image)
            if len(self._mask_cache) < 9000:
                self._mask_cache[path] = mask
        return mask

    def _prepare_positive(self, path: str, rng: np.random.Generator) -> np.ndarray:
        image = read_bgr(path)
        if not self.train:
            if self.val_variant == "shifted":
                # Deterministic domain-shifted composite of a held-out source frame.
                mask = self._mask_for(path, image)
                out = composite_hands(image, mask, rng, make_background(rng, IMG_SIZE),
                                      scale_range=(0.5, 0.94), max_shift=0.10)
                return degrade_like_webcam(out, rng)
            return cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        mask = self._mask_for(path, image)
        mode = rng.random()
        if mode < 0.08:
            # Keep a few near-raw studio frames so the original domain still works.
            side = int(IMG_SIZE * rng.uniform(0.85, 1.02))
            resized = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
            if side >= IMG_SIZE:
                start = (side - IMG_SIZE) // 2
                out = resized[start:start + IMG_SIZE, start:start + IMG_SIZE].copy()
            else:
                canvas = make_background(rng, IMG_SIZE)
                off = (IMG_SIZE - side) // 2
                canvas[off:off + side, off:off + side] = resized
                out = canvas
        elif mode < 0.34:
            # Dark studio-like background, closer to the source framing.
            bg = np.clip(18 + rng.normal(0, 5, (IMG_SIZE, IMG_SIZE, 3)), 0, 255).astype(np.uint8)
            out = composite_hands(image, mask, rng, bg, scale_range=(0.62, 0.98), max_shift=0.08)
        else:
            out = composite_hands(image, mask, rng, make_background(rng, IMG_SIZE),
                                  scale_range=(0.45, 0.98), max_shift=0.12)
        out = random_view(out, rng)
        return degrade_like_webcam(out, rng)

    def _prepare_negative(self, index: int, rng: np.random.Generator) -> np.ndarray:
        if not self.train:
            rng = np.random.default_rng(self.seed + 777_001 + index * 104_729)
        return make_negative(self._negative_pool, rng)

    def __getitem__(self, index: int):
        rng = self._rng(index)
        if index < self.positive_count:
            path, label = self.samples[index]
            image = self._prepare_positive(path, rng)
        else:
            label = NO_SIGN_INDEX
            image = self._prepare_negative(index - self.positive_count, rng)
        tensor = _to_tensor(image)
        if self.train:
            tensor = self.train_tf(tensor)
        else:
            tensor = T.functional.to_dtype(tensor, torch.float32, scale=True)
            tensor = T.functional.normalize(tensor, MEAN, STD)
        return tensor.contiguous(), label


def eval_preprocess_bgr(image_bgr: np.ndarray, framing: str = "raw") -> np.ndarray:
    """Deterministic preprocessing for offline ONNX evaluation of one photo."""
    image = cv2.resize(image_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    if framing == "raw":
        return image
    if framing == "dark_pad":
        canvas = np.full_like(image, 12)
        side = int(IMG_SIZE * 0.625)  # browser crop with pad=0.6 around hand box
        small = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
        off = (IMG_SIZE - side) // 2
        canvas[off:off + side, off:off + side] = small
        return canvas
    if framing == "reflect_pad":
        # Camera frame would continue around the hands; approximate by reflecting the photo,
        # then shrinking back so hands sit at ~73% of the crop (browser pad=0.6 framing).
        padded = cv2.copyMakeBorder(image, 42, 42, 42, 42, cv2.BORDER_REFLECT_101)
        return cv2.resize(padded, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    raise ValueError(f"unknown framing {framing}")


def image_to_model_tensor(image_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 IMG_SIZE x IMG_SIZE -> float32 NCHW normalised numpy array."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.asarray(MEAN, np.float32)
    std = np.asarray(STD, np.float32)
    return np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1)[None])


def reference_photo_paths(folder: str | Path) -> list[tuple[str, Path]]:
    """UpperCase letter filename -> (lowercase letter, path); skips missing letters."""
    folder = Path(folder)
    pairs = []
    for letter in LETTERS:
        path = folder / f"{letter.upper()}.jpg"
        if path.exists():
            pairs.append((letter, path))
    return pairs
