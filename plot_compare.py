"""Static raw-vs-processed comparison PNGs -> data/processed/plots/<action>_<clip>_compare.png"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
OUT = PROC / "plots"
CLIPS = [
    "punch/punch_front_alternating_straight",
    "squat/squat_front_normal",
    "kick/kick_front_left_frontkick",
    "idle/idle_front_guard",
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for c in CLIPS:
        raw = np.load(PROC / f"{c}_raw.npy")
        tgt = np.load(PROC / f"{c}_target.npy")
        t = np.arange(len(raw)) / 30.0
        fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        rf = np.minimum(raw[:, 31, 1], raw[:, 32, 1]); tf = np.minimum(tgt[:, 31, 1], tgt[:, 32, 1])
        ax[0].plot(t, rf, label="raw lowest-foot y (landmarks 31/32)", color="tab:orange")
        ax[0].plot(t, tf, label="processed lowest-foot y", color="tab:green")
        ax[0].axhline(0, color="gray", lw=0.8, ls="--"); ax[0].set_ylabel("foot y (m, up=+)"); ax[0].legend(loc="best")
        for idx, nm, col in [(15, "left wrist", "tab:blue"), (16, "right wrist", "tab:red")]:
            ax[1].plot(t, raw[:, idx, 1], color=col, alpha=0.4, label=f"raw {nm}")
            ax[1].plot(t, tgt[:, idx, 1], color=col, label=f"processed {nm}")
        ax[1].set_ylabel("wrist y (m)"); ax[1].legend(loc="best", ncol=2, fontsize=8)
        rh = raw[:, [23, 24], 1].mean(axis=1); th = tgt[:, [23, 24], 1].mean(axis=1)
        ax[2].plot(t, rh, color="tab:orange", label="raw hip y"); ax[2].plot(t, th, color="tab:green", label="processed hip y")
        ax[2].set_ylabel("hip y (m)"); ax[2].set_xlabel("time (s, 30 fps)"); ax[2].legend(loc="best")
        fig.suptitle(f"{c}  -  raw vs processed (foot-to-ground + uniform_filter1d size 5)")
        fig.tight_layout()
        out = OUT / (c.replace("/", "_") + "_compare.png")
        fig.savefig(out, dpi=110); plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()