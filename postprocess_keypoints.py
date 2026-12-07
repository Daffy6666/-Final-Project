"""Post-process training keypoints: data/raw_keypoints -> data/processed (same folder layout).

Same steps as scripts/p1_2_post_processing.py (create_height_corrected_target):
  1. Foot height: y is stored NEGATED (y_up = -mediapipe_y, so UP is +y). The lowest foot is
     therefore min(y[31], y[32]). Each frame is shifted so that min sits at y = 0, then y is
     clamped to >= 0.
  2. Smoothing: scipy.ndimage.uniform_filter1d, size=5, along the frame axis (mode='nearest').
Outputs per clip (relative folder kept), e.g. data/processed/punch/<name>.*:
  <name>.npz         processed, same long format as raw (key "data": frame,landmark,x,y,z,visibility)
                     -> loadable by p2/p4 load_raw_keypoints()
  <name>_raw.npy     raw (T,33,3);  <name>_target.npy  processed (T,33,3)   (p1_2 naming)
Raw files are never written; their SHA-256 is checked before/after.
Root-level files in raw_keypoints (e.g. generated_video.npz) are skipped.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "data" / "processed"
LEFT_FOOT, RIGHT_FOOT = 31, 32
SMOOTH_SIZE = 5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_long(npz_path):
    """Return (T,33,3) xyz and (T,33) visibility, same as p2 load_raw_keypoints (+visibility)."""
    d = np.load(npz_path, allow_pickle=True)["data"]
    frames = np.unique(d[:, 0])
    xyz, vis = [], []
    for f in frames:
        g = d[d[:, 0] == f]
        g = g[np.argsort(g[:, 1])]
        if g.shape[0] != 33:
            continue
        xyz.append(g[:, 2:5])
        vis.append(g[:, 5])
    return np.asarray(xyz), np.asarray(vis)


def correct_and_smooth(raw):
    seq = raw.copy()
    foot_min = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])  # lowest foot (y up = +)
    seq[:, :, 1] -= foot_min[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    corrected = seq.copy()
    smooth = uniform_filter1d(seq, size=SMOOTH_SIZE, axis=0, mode="nearest")
    return corrected, smooth


def to_long(seq, vis):
    T = seq.shape[0]
    fr = np.repeat(np.arange(T), 33)
    lm = np.tile(np.arange(33), T)
    return np.column_stack([fr, lm, seq.reshape(-1, 3), vis.reshape(-1)]).astype(np.float64)


def main():
    files = sorted(p for p in RAW_DIR.rglob("*.npz") if len(p.relative_to(RAW_DIR).parts) > 1)
    print(f"Found {len(files)} keypoint files (root-level files skipped)")
    ok, fail = {}, []
    for p in files:
        rel = p.relative_to(RAW_DIR)
        folder = rel.parent.as_posix()
        try:
            h0 = sha(p)
            raw, vis = load_long(p)
            if raw.ndim != 3 or raw.shape[1:] != (33, 3) or not np.isfinite(raw).all():
                raise ValueError(f"bad raw shape/values {raw.shape}")
            # sign sanity: head (0) must be above the lowest foot in y-up convention
            if not np.median(raw[:, 0, 1] - np.minimum(raw[:, 31, 1], raw[:, 32, 1])) > 0:
                raise ValueError("sign check failed: nose not above feet")
            corrected, target = correct_and_smooth(raw)
            # verification
            fmin_c = np.minimum(corrected[:, 31, 1], corrected[:, 32, 1])
            fmin_t = np.minimum(target[:, 31, 1], target[:, 32, 1])
            assert np.abs(fmin_c).max() < 1e-9, "foot not on ground after correction"
            assert target[:, :, 1].min() >= -1e-12 and np.isfinite(target).all()
            assert target.shape == raw.shape
            out_base = OUT_DIR / rel.with_suffix("")
            out_base.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(out_base) + "_raw.npy", raw)
            np.save(str(out_base) + "_target.npy", target)
            np.savez(str(out_base) + ".npz", data=to_long(target, vis))
            assert sha(p) == h0, "raw file changed!"
            ok.setdefault(folder, []).append((rel.name, raw.shape[0], float(fmin_t.max()),
                                              float(raw[:, 31:33, 1].min(axis=1).mean())))
            print(f"OK   {rel}  T={raw.shape[0]}  raw lowest-foot mean y={ok[folder][-1][3]:+.3f}"
                  f" -> corrected max|y|={np.abs(fmin_c).max():.1e}, smoothed foot max y={fmin_t.max():.4f}")
        except Exception as e:
            fail.append((str(rel), f"{type(e).__name__}: {e}"))
            print(f"FAIL {rel}: {type(e).__name__}: {e}")
    print("\n===== SUMMARY =====")
    for k in sorted(ok):
        print(f"  {k}: {len(ok[k])} processed")
    print(f"  total ok={sum(len(v) for v in ok.values())} failed={len(fail)}")
    for f, e in fail:
        print("  FAIL", f, e)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())