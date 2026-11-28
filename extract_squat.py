import imageio
import mediapipe as mp
import numpy as np
import pandas as pd
import os

print("开始初始化 MediaPipe...")
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("MediaPipe 初始化完成")

video_path = "data/raw_keypoints/squat.mp4"
print("正在读取视频:", video_path)

reader = imageio.get_reader(video_path)
pose_rows = []
frame_idx = 0

for frame in reader:
    res = pose.process(frame)
    if res.pose_world_landmarks:
        for i, lm in enumerate(res.pose_world_landmarks.landmark):
            pose_rows.append({
                "frame": frame_idx,
                "landmark": i,
                "x": lm.x,
                "y": -lm.y,
                "z": lm.z,
                "visibility": lm.visibility,
            })
    frame_idx += 1
    if frame_idx % 30 == 0:
        print(f"已处理 {frame_idx} 帧")

reader.close()
pose.close()

df = pd.DataFrame(pose_rows)
np.savez("data/raw_keypoints/squat.npz", data=df.to_numpy())
print(f"提取完成！共 {frame_idx} 帧，保存到 data/raw_keypoints/squat.npz")