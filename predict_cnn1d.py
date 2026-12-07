"""Action prediction with the trained models (default: 1D-CNN) on processed keypoints.

Examples (run from final_project):
  python predict_cnn1d.py                                    # all clips in data\processed\test with the 1D-CNN
  python predict_cnn1d.py --input data\processed\squat\squat_front_normal.npz
  python predict_cnn1d.py --model mlp                        # p3 baseline MLP instead (raw 30x99 features)
  python predict_cnn1d.py --input data\raw_keypoints\test --raw   # raw keypoints: foot grounding + smoothing first
  python predict_cnn1d.py --video                            # also write annotated mp4 to results\demo\

Feature pipeline = train_experiments.py: processed (T,33,3) -> position(99) + frame velocity(99), z-score with
models/<model>_norm.npz, 30-frame windows, stride 15. Clip prediction = mean of window softmax probabilities (as p4).
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from train_experiments import CFG, CLASSES, SEQ, EVAL_STRIDE, windows, clip_features   # model classes + feature fn
from postprocess_keypoints import load_long, correct_and_smooth                         # --raw post-processing

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
ALIAS = {"mlp": "baseline"}
CONN = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]


def load_model(name):
    cfg = CFG[name]
    labels = json.load(open(MODELS / "labels.json", encoding="utf-8"))
    id2label = {v: k for k, v in labels.items()}
    assert [id2label[i] for i in range(len(labels))] == CLASSES, "labels.json order differs from training order"
    model = cfg["cls"]()
    model.load_state_dict(torch.load(MODELS / f"{name}_all21_seed42.pth", map_location="cpu", weights_only=True))
    model.eval()
    mu = sd = None
    if cfg["norm"]:
        z = np.load(MODELS / f"{name}_norm.npz"); mu, sd = z["mean"], z["std"]
    return model, cfg, mu, sd, id2label


def infer_truth(rel):
    for part in list(rel.parent.parts)[::-1] + [rel.name]:
        for c in CLASSES:
            if part == c or part.startswith(c + "_"):
                return c
    return None


def predict_motion(model, cfg, mu, sd, motion):
    feats = clip_features(motion)[cfg["feat"]]
    X = windows(feats, EVAL_STRIDE)
    if len(X) == 0:
        raise ValueError(f"clip has {len(motion)} frames, need >= {SEQ}")
    if mu is not None:
        X = (X - mu) / sd
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X.astype(np.float32))), 1).numpy()
    starts = list(range(0, len(feats) - SEQ + 1, EVAL_STRIDE))
    return prob, starts


def collect(inp):
    inp = Path(inp)
    if inp.is_file():
        return [(inp, Path(inp.name))]
    return [(p, p.relative_to(inp)) for p in sorted(inp.rglob("*.npz"))]


def find_video(npz, base_dirs):
    for b in base_dirs:
        try:
            rel = npz.resolve().relative_to(b.resolve())
        except ValueError:
            continue
        v = (ROOT / "data" / "raw_videos" / rel).with_suffix(".mp4")
        if v.exists():
            return v
    return None


def render_video(video, motion, prob, starts, clip_pred, conf, truth, id2label, out_mp4, out_png):
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    H = 480
    ok, f0 = cap.read()
    if not ok:
        raise RuntimeError("cannot read video")
    vw = int(f0.shape[1] * H / f0.shape[0])
    W = vw + 480
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    centers = np.array([s + SEQ // 2 for s in starts])
    colors = {"idle": (200, 200, 200), "kick": (60, 60, 255), "punch": (0, 165, 255), "squat": (80, 200, 80)}
    T = len(motion); png_at = T // 2; f = 0
    while f < T:
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.resize(fr, (vw, H))
        i = int(np.abs(centers - f).argmin()); p = prob[i]; k = int(p.argmax()); lab = id2label[k]
        panel = np.full((H, 480, 3), 30, np.uint8)
        cv2.line(panel, (20, 440), (460, 440), (120, 120, 120), 2)
        pts = [(int(310 + x * 170), int(440 - y * 170)) for x, y, _ in motion[f]]
        for a, b in CONN:
            cv2.line(panel, pts[a], pts[b], (255, 220, 120), 3)
        for q in pts:
            cv2.circle(panel, q, 4, (0, 255, 255), -1)
        for j, c in enumerate(CLASSES):
            cv2.rectangle(panel, (10, 72 + j * 22), (10 + int(150 * p[j]), 88 + j * 22), colors[c], -1)
            cv2.putText(panel, f"{c} {p[j]:.2f}", (170, 86 + j * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tr = f" truth: {truth} {'OK' if truth == clip_pred else 'WRONG'}" if truth else ""
        frame = np.hstack([fr, panel])
        cv2.rectangle(frame, (0, 0), (W, 62), (0, 0, 0), -1)
        cv2.putText(frame, f"window: {lab} ({p[k]:.2f})  frames {starts[i]}-{starts[i]+SEQ-1}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[lab], 2)
        cv2.putText(frame, f"CLIP: {clip_pred} ({conf:.2f}){tr}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[clip_pred], 2)
        wr.write(frame)
        if f == png_at:
            cv2.imwrite(str(out_png), frame)
        f += 1
    wr.release(); cap.release()
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="cnn1d", choices=["cnn1d", "mlp", "mlp_plus", "gru", "baseline"])
    ap.add_argument("--input", default=str(ROOT / "data" / "processed" / "test"), help=".npz file or folder (recursive)")
    ap.add_argument("--raw", action="store_true", help="input is RAW keypoints: apply foot grounding + smoothing first")
    ap.add_argument("--video", action="store_true", help="write annotated mp4 (matching video in data/raw_videos) to results/demo/")
    ap.add_argument("--video-file", help="explicit mp4 for a single --input file")
    ap.add_argument("--out-tag", default="", help="suffix for results/predictions_<model>_<tag>.csv (avoids overwriting)")
    ap.add_argument("--export-unity-csv", action="store_true", help="also write p4-style Unity CSV to data/output/")
    a = ap.parse_args()
    name = ALIAS.get(a.model, a.model)
    model, cfg, mu, sd, id2label = load_model(name)
    print(f"model={name} weights=models/{name}_all21_seed42.pth feat={cfg['feat']} norm={cfg['norm']} window={SEQ} stride={EVAL_STRIDE}")
    items = collect(a.input)
    print(f"input={a.input}  clips={len(items)}  raw={a.raw}\n")
    rows, jrows = [], []
    for path, rel in items:
        try:
            if a.raw:
                xyz, _ = load_long(path)
                _, motion = correct_and_smooth(xyz)
            else:
                xyz, _ = load_long(path); motion = xyz
            prob, starts = predict_motion(model, cfg, mu, sd, motion)
        except Exception as e:
            print(f"=== {rel}\n  ERROR: {type(e).__name__}: {e}\n")
            rows.append(dict(clip=rel.as_posix(), true="", pred="ERROR", conf="", correct="")); continue
        mean = prob.mean(0); k = int(mean.argmax()); pred = id2label[k]; conf = float(mean[k]); truth = infer_truth(rel)
        print(f"=== {rel.as_posix()}  ({len(motion)} frames, {len(prob)} windows)")
        print(f"  clip prediction : {pred}  (confidence {conf:.3f})   true label: {truth if truth else 'unknown'}"
              + (f"   -> {'CORRECT' if truth == pred else 'WRONG'}" if truth else ""))
        print("  probabilities   : " + "  ".join(f"{id2label[i]}={mean[i]:.3f}" for i in range(len(CLASSES))))
        print("  timeline        : " + " | ".join(f"f{s}-{s+SEQ-1} {id2label[int(p.argmax())]}({p.max():.2f})" for s, p in zip(starts, prob)))
        print()
        rows.append(dict(clip=rel.as_posix(), true=truth or "", pred=pred, conf=round(conf, 4), correct=("" if not truth else int(truth == pred)),
                         n_frames=len(motion), n_windows=len(prob), **{f"p_{id2label[i]}": round(float(mean[i]), 4) for i in range(len(CLASSES))}))
        jrows.append(dict(rows[-1], windows=[dict(start=s, end=s + SEQ - 1, pred=id2label[int(p.argmax())], probs=[round(float(v), 4) for v in p]) for s, p in zip(starts, prob)]))
        if a.export_unity_csv:
            import pandas as pd
            out = ROOT / "data" / "output" / f"{path.stem}_{pred}.csv"; out.parent.mkdir(parents=True, exist_ok=True)
            T = len(motion)
            pd.DataFrame([[t, b, *motion[t, b], 1.0] for t in range(T) for b in range(33)], columns=["frame", "landmark", "x", "y", "z", "visibility"]).to_csv(out, index=False)
            print(f"  Unity CSV saved: {out}")
        if a.video:
            v = Path(a.video_file) if a.video_file else find_video(path, [ROOT / "data" / "processed", ROOT / "data" / "raw_keypoints"])
            if v is None or not Path(v).exists():
                print("  [video] no matching mp4 found, skipped")
            else:
                out_mp4 = RESULTS / "demo" / f"{path.stem}_pred.mp4"; out_png = RESULTS / "demo" / f"{path.stem}_frame.png"
                n = render_video(v, motion, prob, starts, pred, conf, truth, id2label, out_mp4, out_png)
                print(f"  [video] {n} frames written: {out_mp4}  (sample frame: {out_png})")
    # summary
    print("=" * 78)
    print(f"{'clip':<50}{'true':<8}{'pred':<8}{'conf':<7}ok")
    for r in rows:
        print(f"{r['clip']:<50}{r['true'] or '-':<8}{r['pred']:<8}{str(r['conf']):<7}{'' if r['correct'] == '' else ('Y' if r['correct'] else 'N')}")
    lab = [r for r in rows if r["correct"] != ""]
    if lab:
        print(f"\naccuracy on labelled clips: {sum(r['correct'] for r in lab)}/{len(lab)} = {sum(r['correct'] for r in lab)/len(lab):.3f}")
    RESULTS.mkdir(exist_ok=True)
    tag = name + (f"_{a.out_tag}" if a.out_tag else "")
    fields = ["clip", "true", "pred", "conf", "correct", "n_frames", "n_windows"] + [f"p_{c}" for c in CLASSES]
    with open(RESULTS / f"predictions_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    json.dump(jrows, open(RESULTS / f"predictions_{tag}.json", "w", encoding="utf-8"), indent=1)
    print(f"saved results\\predictions_{tag}.csv / .json")


if __name__ == "__main__":
    main()