"""Synthetic landmark clips for pipeline smoke tests ONLY. Accuracy on this data means nothing."""
from pathlib import Path
import numpy as np


def _hand(spread, ext, size=0.12):
    pts = np.zeros((21, 3), np.float32)
    for i in range(1, 21):
        f, j = (i - 1) // 4, (i - 1) % 4
        pts[i] = [(f - 2) * 0.2 * spread, -(0.3 + 0.25 * j) * ext, 0.0]
    return pts * size


def make(root, n_signs=6, signers=("s1", "s2", "s3"), clips=12, seed=0):
    rng = np.random.default_rng(seed)
    root = Path(root)
    for k in range(n_signs):
        spread, ext = 0.6 + 0.15 * k, 0.6 + 0.1 * (k % 3)
        start = np.array([0.45 + 0.05 * (k % 3), 0.55, 0.0]); end = start + np.array([0.15 * ((k % 2) * 2 - 1), -0.2 + 0.03 * k, 0.0])
        tmpl = _hand(spread, ext)
        (root / f"SIGN{k}").mkdir(parents=True, exist_ok=True)
        for s in signers:
            sc, sh = rng.uniform(0.9, 1.1), rng.normal(0, 0.02, 2)
            for n in range(clips):
                T = int(rng.integers(28, 45)); rest = 4
                pose = np.full((T + 2 * rest, 33, 3), np.nan, np.float32)
                left = np.full((T + 2 * rest, 21, 3), np.nan, np.float32)
                right = left.copy()
                for t in range(T + 2 * rest):
                    sw = 0.2 * sc
                    pose[t, 11] = [0.5 - sw / 2 + sh[0], 0.45 + sh[1], 0]
                    pose[t, 12] = [0.5 + sw / 2 + sh[0], 0.45 + sh[1], 0]
                    pose[t, 13:17] = pose[t, 11] + rng.normal(0, 0.02, (4, 3))
                    if rest <= t < rest + T:
                        a = (t - rest) / (T - 1)
                        pos = (start + a * (end - start)) * sc + np.append(sh, 0.0) + rng.normal(0, 0.004, 3)
                        h = tmpl * sc + pos
                        (right if k % 2 == 0 else left)[t] = h
                np.savez_compressed(root / f"SIGN{k}" / f"{s}_{n:02d}.npz", pose=pose, left=left, right=right,
                                    blend=np.full((len(pose), 8), np.nan, np.float32), fps=np.float32(30))
