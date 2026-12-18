"""Feature spec v1: shared by training now and by the browser module later (parity-tested in M1).

Raw clip format (.npz): pose (T,33,3), left (T,21,3), right (T,21,3), blend (T,8), fps.
Missing detections are stored as NaN. x,y are MediaPipe-normalised image coords, z is relative depth.
"""
import numpy as np

SPEC_VERSION = "v1"
POSE_IDX = (11, 12, 13, 14, 15, 16)          # shoulders, elbows, wrists
BLEND_NAMES = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
               "browOuterUpRight", "jawOpen", "mouthSmileLeft", "mouthSmileRight")
HAND_DIM = 126                                 # 63 torso-relative + 63 wrist-relative shape
FEATURE_DIM = 2 * HAND_DIM + 2 + len(POSE_IDX) * 3   # 272
DEFAULT_ORIGIN = np.array([0.5, 0.45, 0.0])
DEFAULT_SCALE = 0.25
EPS = 1e-6


def torso_frame(pose):
    """(origin, scale) from the shoulders, or None if the shoulders are missing."""
    if pose is None or np.isnan(pose[[11, 12]]).any():
        return None
    l, r = pose[11], pose[12]
    scale = float(np.linalg.norm(l[:2] - r[:2]))
    if scale < 0.02:
        return None
    return (l + r) / 2.0, scale


def hand_block(pts, origin, scale):
    """126 numbers + presence flag. Position is torso-relative; shape is wrist-relative and palm-scaled."""
    if pts is None or np.isnan(pts).any():
        return np.zeros(HAND_DIM), 0.0
    torso = ((pts - origin) / scale).ravel()
    palm = float(np.linalg.norm(pts[9] - pts[0])) + EPS
    shape = ((pts - pts[0]) / palm).ravel()
    return np.concatenate([torso, shape]), 1.0


def sequence_features(pose, left, right):
    """(T,33,3),(T,21,3),(T,21,3) -> (T, FEATURE_DIM) float32."""
    T = len(pose)
    frames = [torso_frame(pose[t]) for t in range(T)]
    first = next((f for f in frames if f is not None), None)
    origin, scale = first if first is not None else (DEFAULT_ORIGIN, DEFAULT_SCALE)
    out = np.zeros((T, FEATURE_DIM), np.float32)
    for t in range(T):
        if frames[t] is not None:
            origin, scale = frames[t]
        lb, lf = hand_block(left[t], origin, scale)
        rb, rf = hand_block(right[t], origin, scale)
        pp = np.zeros(len(POSE_IDX) * 3)
        if frames[t] is not None:
            pp = np.nan_to_num(((pose[t][list(POSE_IDX)] - origin) / scale).ravel())
        out[t] = np.concatenate([lb, rb, [lf, rf], pp])
    return out


def active_slice(left, right, pad=3):
    """Frames from first to last hand detection (plus padding); whole clip if no hands."""
    has = np.array([(not np.isnan(left[t]).any()) or (not np.isnan(right[t]).any()) for t in range(len(left))])
    idx = np.flatnonzero(has)
    if len(idx) == 0:
        return slice(0, len(left))
    return slice(max(0, idx[0] - pad), min(len(left), idx[-1] + 1 + pad))


def resample(seq, T=30):
    """Linear time resampling of (n, F) to (T, F)."""
    n = len(seq)
    if n == 1:
        return np.repeat(seq, T, axis=0)
    src = np.linspace(0, 1, n)
    dst = np.linspace(0, 1, T)
    return np.stack([np.interp(dst, src, seq[:, j]) for j in range(seq.shape[1])], axis=1).astype(np.float32)


def clip_to_sequence(raw, T=30):
    sl = active_slice(raw["left"], raw["right"])
    feats = sequence_features(raw["pose"][sl], raw["left"][sl], raw["right"][sl])
    return resample(feats, T)


def summary_features(seq):
    """Flat vector for classical models: mean, std, min, max over time + first and last frame."""
    return np.concatenate([seq.mean(0), seq.std(0), seq.min(0), seq.max(0), seq[0], seq[-1]])


def augment_raw(raw, rng, mirror_p=0.2):
    """Landmark-level augmentation: time warp, small rotation/scale/shift, jitter, optional mirror."""
    T = len(raw["pose"])
    newT = max(8, int(round(T * rng.uniform(0.8, 1.25))))
    idx = np.linspace(0, T - 1, newT).round().astype(int)
    out = {k: raw[k][idx].copy() for k in ("pose", "left", "right")}
    th = np.deg2rad(rng.normal(0, 5))
    s = rng.uniform(0.9, 1.1)
    shift = rng.normal(0, 0.03, 2)
    c, sn = np.cos(th), np.sin(th)
    for k in out:
        a = out[k]
        xy = a[..., :2] - 0.5
        x = (c * xy[..., 0] - sn * xy[..., 1]) * s + 0.5 + shift[0]
        y = (sn * xy[..., 0] + c * xy[..., 1]) * s + 0.5 + shift[1]
        a[..., 0], a[..., 1] = x, y
        a += rng.normal(0, 0.003, a.shape)
    if rng.random() < mirror_p:
        for k in out:
            out[k][..., 0] = 1.0 - out[k][..., 0]
        out["left"], out["right"] = out["right"], out["left"]
        out["pose"][:, [11, 12]] = out["pose"][:, [12, 11]]
        out["pose"][:, [13, 14]] = out["pose"][:, [14, 13]]
        out["pose"][:, [15, 16]] = out["pose"][:, [16, 15]]
    return out
