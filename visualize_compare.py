"""Interactive raw vs processed comparison with viser.

Run (from final_project):   python visualize_compare.py [--port 8080] [--fps 30]
Open:                       http://localhost:8080
Left skeleton (orange) = raw, right skeleton (green, +1.5 m in x) = processed.
GUI: clip dropdown, frame slider, Play checkbox. Ctrl+C to stop.
`--selftest` starts the server, loads clips, steps frames, then exits (no lingering server).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import viser

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
CONN = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]
OFFSET = 1.5


def list_clips():
    clips = sorted(p.relative_to(PROC).as_posix()[: -len("_target.npy")] for p in PROC.rglob("*_target.npy")
                   if len(p.relative_to(PROC).parts) > 1)
    return clips


def segs(pts):
    return np.array([[pts[a], pts[b]] for a, b in CONN], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    clips = list_clips()
    if not clips:
        raise SystemExit("no processed clips found; run postprocess_keypoints.py first")
    # prefer punch / squat / kick first in the list
    clips.sort(key=lambda c: (0 if c.startswith(("punch/", "squat/", "kick/")) else 1, c))
    cache = {}

    def load(c):
        if c not in cache:
            cache[c] = (np.load(PROC / f"{c}_raw.npy").astype(np.float32), np.load(PROC / f"{c}_target.npy").astype(np.float32))
        return cache[c]

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction("+y")
    g = np.arange(-2, 2.01, 0.2)
    grid = np.array([[[x, 0, -2], [x, 0, 2]] for x in g] + [[[-2, 0, z], [OFFSET + 2, 0, z]] for z in g[:0]] , dtype=np.float32)
    grid = np.concatenate([
        np.array([[[x, 0, -2], [x, 0, 2]] for x in np.arange(-2, OFFSET + 2.01, 0.2)], dtype=np.float32),
        np.array([[[-2, 0, z], [OFFSET + 2, 0, z]] for z in g], dtype=np.float32)])
    server.scene.add_line_segments("/ground", points=grid, colors=np.full((len(grid), 2, 3), 0.75, dtype=np.float32), line_width=1.5)

    z33 = np.zeros((33, 3), dtype=np.float32)
    raw_pts = server.scene.add_point_cloud("/raw/pts", points=z33, colors=np.tile([[1.0, 0.5, 0.2]], (33, 1)), point_size=0.03)
    raw_ln = server.scene.add_line_segments("/raw/lines", points=segs(z33), colors=np.tile([[1.0, 0.5, 0.2]], (len(CONN), 2, 1)), line_width=3.0)
    prc_pts = server.scene.add_point_cloud("/proc/pts", points=z33, colors=np.tile([[0.3, 0.9, 0.3]], (33, 1)), point_size=0.03)
    prc_ln = server.scene.add_line_segments("/proc/lines", points=segs(z33), colors=np.tile([[0.3, 0.9, 0.3]], (len(CONN), 2, 1)), line_width=3.0)

    dd = server.gui.add_dropdown("Clip", tuple(clips), initial_value=clips[0])
    sl = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    play = server.gui.add_checkbox("Play", True)
    info = server.gui.add_text("Info", initial_value="", disabled=True)
    state = {"clip": None}

    def show(t):
        raw, tgt = load(state["clip"])
        t = int(min(max(t, 0), len(raw) - 1))
        r, p = raw[t], tgt[t].copy()
        p[:, 0] += OFFSET
        raw_pts.points = r; raw_ln.points = segs(r)
        prc_pts.points = p; prc_ln.points = segs(p)

    def set_clip(c):
        state["clip"] = c
        n = len(load(c)[0])
        sl.max = n - 1
        sl.value = 0
        info.value = f"{c}: {n} frames (left=raw orange, right=processed green)"
        show(0)

    @dd.on_update
    def _(_):
        set_clip(dd.value)

    @sl.on_update
    def _(_):
        show(sl.value)

    set_clip(clips[0])
    print(f"{len(clips)} clips. Open http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    if a.selftest:
        for c in (clips[0], [x for x in clips if x.startswith('squat/')][0], [x for x in clips if x.startswith('punch/')][0]):
            set_clip(c)
            for t in range(0, min(10, len(load(c)[0]))):
                show(t)
            print("selftest ok:", c, load(c)[0].shape, flush=True)
        server.stop()
        print("selftest done, server stopped")
        return
    try:
        while True:
            if play.value:
                n = len(load(state["clip"])[0])
                sl.value = (int(sl.value) + 1) % n
            time.sleep(1.0 / a.fps)
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()