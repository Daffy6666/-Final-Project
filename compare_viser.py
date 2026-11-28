import numpy as np
from utils.viser_test import PoseViser

raw = np.load("data/processed/punch_raw.npy")
target = np.load("data/processed/punch_target.npy")

print("Raw shape:", raw.shape)
print("Target shape:", target.shape)

vis = PoseViser(fps=30)
print("打开浏览器 → http://localhost:4242")
vis.play_two_sequences(raw, target, offset=1.5)