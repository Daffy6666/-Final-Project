"""Extract MediaPipe Pose 3D world landmarks from every video in data/raw_videos
(recursively) and save to data/raw_keypoints with the same folder structure.

Output format matches scripts/p1_create_raw_keypoints.py / p2_create_dataset.py:
  <name>.npz with key "data": float array (N, 6), columns
  [frame, landmark, x, -y (flipped), z, visibility]; 33 rows per detected frame.
Frames with no detection are skipped (as in the existing pipeline, which needs
finite (33,3) frames). Extra npz keys record frame counts:
  n_frames_total, n_frames_detected, n_frames_missing, fps.
"""
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent
VIDEO_DIR = ROOT / "data" / "raw_videos"
OUT_DIR = ROOT / "data" / "raw_keypoints"
EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def extract(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=1, smooth_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    rows = []
    total = 0
    detected = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                detected += 1
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append((total, i, lm.x, -lm.y, lm.z, lm.visibility))
            total += 1
    finally:
        pose.close()
        cap.release()
    if total == 0:
        raise RuntimeError("video has 0 readable frames")
    if detected == 0:
        raise RuntimeError("no pose detected in any frame")
    return np.asarray(rows, dtype=np.float64), total, detected, fps


def main():
    videos = sorted(p for p in VIDEO_DIR.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    print(f"Found {len(videos)} video(s) under {VIDEO_DIR}", flush=True)
    ok_list, fail_list = [], []
    t0 = time.time()
    for n, vp in enumerate(videos, 1):
        rel = vp.relative_to(VIDEO_DIR)
        out = (OUT_DIR / rel).with_suffix(".npz")
        print(f"[{n}/{len(videos)}] {rel} ...", flush=True)
        try:
            data, total, detected, fps = extract(vp)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, data=data, n_frames_total=total, n_frames_detected=detected,
                     n_frames_missing=total - detected, fps=fps)
            ok_list.append((rel, total, detected))
            print(f"    OK frames={total} detected={detected} missing={total-detected} -> {out.relative_to(ROOT)}", flush=True)
        except Exception as e:
            fail_list.append((rel, f"{type(e).__name__}: {e}"))
            print(f"    FAILED: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    print("\n===== SUMMARY =====")
    print(f"Total videos: {len(videos)}  success: {len(ok_list)}  failed: {len(fail_list)}  time: {time.time()-t0:.1f}s")
    for rel, total, det in ok_list:
        flag = "  <-- many missing" if total - det > 0.1 * total else ""
        print(f"  OK   {rel}  frames={total} detected={det} missing={total-det}{flag}")
    for rel, err in fail_list:
        print(f"  FAIL {rel}: {err}")


if __name__ == "__main__":
    sys.exit(main())
