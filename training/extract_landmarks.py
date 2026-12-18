"""Videos -> landmark .npz clips using MediaPipe Tasks (hands, pose, face blendshapes).

Usage:
  python extract_landmarks.py --download-models
  python extract_landmarks.py --smoke                      # prints shapes for the first video found
  python extract_landmarks.py --src ../data/raw --dst ../data/landmarks

Input layout:  <src>/<SIGN>/<signer>_<nn>.(mp4|mov|webm|avi)
Output layout: <dst>/<SIGN>/<signer>_<nn>.npz   (see features.py for the format)
"""
import argparse
import urllib.request
from pathlib import Path

import numpy as np

from features import BLEND_NAMES

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "hand_landmarker.task": f"{BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "face_landmarker.task": f"{BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
_warned_blend = False


def download_models(model_dir):
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, url in MODELS.items():
        dst = model_dir / name
        if not dst.exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, dst)


def _pts(landmarks):
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)


def results_to_arrays(hand_res, pose_res, face_res):
    """Convert one frame of MediaPipe results into (pose, left, right, blend) arrays (NaN = missing)."""
    global _warned_blend
    pose = np.full((33, 3), np.nan, np.float32)
    left = np.full((21, 3), np.nan, np.float32)
    right = np.full((21, 3), np.nan, np.float32)
    blend = np.full(len(BLEND_NAMES), np.nan, np.float32)
    if pose_res.pose_landmarks:
        pose = _pts(pose_res.pose_landmarks[0])
    for lms, handed in zip(hand_res.hand_landmarks, hand_res.handedness):
        label = handed[0].category_name       # as returned by MediaPipe (keep this convention in the browser too)
        if label == "Left":
            left = _pts(lms)
        else:
            right = _pts(lms)
    if face_res.face_blendshapes:
        scores = {c.category_name: c.score for c in face_res.face_blendshapes[0]}
        blend = np.array([scores.get(n, np.nan) for n in BLEND_NAMES], np.float32)
    elif not _warned_blend:
        print("warning: no face blendshapes returned; prosody features will be NaN "
              "(check that your face_landmarker.task bundle includes blendshapes)")
        _warned_blend = True
    return pose, left, right, blend


def make_detectors(model_dir):
    import mediapipe as mp  # noqa: F401  (ensures the package is importable before building options)
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    mode = vision.RunningMode.VIDEO
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(model_dir / "hand_landmarker.task")),
        running_mode=mode, num_hands=2))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(model_dir / "pose_landmarker_lite.task")),
        running_mode=mode))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(model_dir / "face_landmarker.task")),
        running_mode=mode, output_face_blendshapes=True))
    return hand, pose, face


def extract_video(path, detectors):
    import cv2
    import mediapipe as mp
    hand, pose, face = detectors
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    P, L, R, B = [], [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] > 640:
            s = 640 / frame.shape[1]
            frame = cv2.resize(frame, None, fx=s, fy=s)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(i * 1000 / fps)
        p, l, r, b = results_to_arrays(hand.detect_for_video(img, ts), pose.detect_for_video(img, ts),
                                       face.detect_for_video(img, ts))
        P.append(p); L.append(l); R.append(r); B.append(b)
        i += 1
    cap.release()
    if not P:
        return None
    return dict(pose=np.stack(P), left=np.stack(L), right=np.stack(R), blend=np.stack(B), fps=np.float32(fps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../data/raw")
    ap.add_argument("--dst", default="../data/landmarks")
    ap.add_argument("--models", default="models")
    ap.add_argument("--download-models", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    model_dir = Path(a.models)
    if a.download_models:
        download_models(model_dir)
        return
    videos = sorted(p for p in Path(a.src).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit(f"no videos found under {a.src}")
    det = make_detectors(model_dir)
    if a.smoke:
        raw = extract_video(videos[0], det)
        print(videos[0], {k: np.shape(v) for k, v in raw.items()})
        print("frames with a hand:", int((~np.isnan(raw['left']).any((1, 2)) | ~np.isnan(raw['right']).any((1, 2))).sum()))
        return
    for v in videos:
        out = Path(a.dst) / v.parent.name / (v.stem + ".npz")
        if out.exists():
            continue
        raw = extract_video(v, det)
        if raw is None:
            print("skipped (unreadable):", v)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **raw)
        print("saved", out)


if __name__ == "__main__":
    main()
