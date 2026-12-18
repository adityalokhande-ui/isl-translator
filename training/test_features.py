"""Unit tests: python -m pytest test_features.py  (or just: python test_features.py)"""
import numpy as np
from types import SimpleNamespace as NS
import features as f
import extract_landmarks as ex


def _fake(T=10, seed=0):
    rng = np.random.default_rng(seed)
    pose = np.full((T, 33, 3), np.nan, np.float32)
    pose[:, 11] = [0.6, 0.45, 0]; pose[:, 12] = [0.4, 0.45, 0]
    right = (rng.uniform(0.3, 0.6, (T, 21, 3))).astype(np.float32)
    left = np.full((T, 21, 3), np.nan, np.float32)
    return pose, left, right


def test_shapes_and_missing_hand():
    p, l, r = _fake()
    s = f.sequence_features(p, l, r)
    assert s.shape == (10, f.FEATURE_DIM)
    assert np.all(s[:, :f.HAND_DIM] == 0) and np.all(s[:, 2 * f.HAND_DIM] == 0) and np.all(s[:, 2 * f.HAND_DIM + 1] == 1)


def test_translation_and_scale_invariance():
    p, l, r = _fake()
    a = f.sequence_features(p, l, r)
    m = 1.7; d = np.array([0.1, -0.05, 0.0], np.float32)
    b = f.sequence_features(p * m + d, l, r * m + d)
    assert np.allclose(a, b, atol=1e-4), "torso-relative features must not depend on distance/position"


def test_resample_and_trim():
    p, l, r = _fake(20)
    r[:5] = np.nan; r[-5:] = np.nan
    sl = f.active_slice(l, r, pad=0)
    assert (sl.start, sl.stop) == (5, 15)
    raw = dict(pose=p, left=l, right=r)
    assert f.clip_to_sequence(raw, 30).shape == (30, f.FEATURE_DIM)


def test_augment_runs_and_mirror_swaps():
    p, l, r = _fake(20)
    rng = np.random.default_rng(1)
    out = f.augment_raw(dict(pose=p, left=l, right=r), rng, mirror_p=1.0)
    assert np.isnan(out["right"]).all() and not np.isnan(out["left"]).all()


def test_results_to_arrays():
    lm = lambda x: [NS(x=x, y=0.5, z=0.0) for _ in range(21)]
    hand = NS(hand_landmarks=[lm(0.3), lm(0.7)],
              handedness=[[NS(category_name="Left")], [NS(category_name="Right")]])
    pose = NS(pose_landmarks=[[NS(x=0.5, y=0.5, z=0.0) for _ in range(33)]])
    face = NS(face_blendshapes=[[NS(category_name="jawOpen", score=0.4), NS(category_name="browInnerUp", score=0.9)]])
    P, L, R, B = ex.results_to_arrays(hand, pose, face)
    assert P.shape == (33, 3) and np.allclose(L[:, 0], 0.3) and np.allclose(R[:, 0], 0.7)
    assert B[list(f.BLEND_NAMES).index("jawOpen")] == np.float32(0.4) and np.isnan(B[0])
    empty = ex.results_to_arrays(NS(hand_landmarks=[], handedness=[]), NS(pose_landmarks=[]), NS(face_blendshapes=[]))
    assert np.isnan(empty[0]).all() and np.isnan(empty[1]).all()


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn(); print("ok", n)
    print("features OK")
