import numpy as np
from scipy.ndimage import uniform_filter1d
import os

# 加载原始
raw = np.load("data/processed/punch_raw.npy")

# 高度校正（和原来一样）
LEFT_FOOT = 31
RIGHT_FOOT = 32
seq = raw.copy()
foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
frame_ground = foot_y[:, None]
seq[:, :, 1] -= frame_ground
seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

# 额外平滑（窗口=5）
smoothed = uniform_filter1d(seq, size=5, axis=0, mode='nearest')

np.save("data/processed/punch_smooth.npy", smoothed)
print("平滑后文件已保存: data/processed/punch_smooth.npy")