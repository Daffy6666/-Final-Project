import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    # 新版 mediapipe 使用方式
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    # 注意：需要先下载模型文件 pose_landmarker_lite.task
    # 下载地址：https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="pose_landmarker_lite.task"),
        running_mode=VisionRunningMode.VIDEO
    )

    with PoseLandmarker.create_from_options(options) as landmarker:
        pbar = tqdm(total=total_frames, desc="Extracting Pose", ascii=True)
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 转为 MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            result = landmarker.detect_for_video(mp_image, int(frame_idx * 1000 / 30))  # 时间戳（毫秒）

            if result.pose_world_landmarks:
                for i, lm in enumerate(result.pose_world_landmarks[0]):
                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,
                        "z": lm.z,
                        "visibility": lm.visibility if hasattr(lm, 'visibility') else 1.0,
                    })

            frame_idx += 1
            pbar.update(1)

        pbar.close()

    cap.release()

    if len(pose_rows) == 0:
        print("No pose detected.")
        return

    df = pd.DataFrame(pose_rows)
    out_path = os.path.join(dir_path, f"{name}.npz")
    np.savez(out_path, data=df.to_numpy())
    print(f"Saved → {out_path}")

def main():
    video_files = [f for f in os.listdir(RAW_VIDEO_DIR) if f.lower().endswith(('.mp4', '.avi', '.mov'))]
    print(f"Found {len(video_files)} video(s)")

    for vf in video_files:
        video_path = os.path.join(RAW_VIDEO_DIR, vf)
        name = os.path.splitext(vf)[0]
        print(f"Processing {vf}")
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)

if __name__ == "__main__":
    main()