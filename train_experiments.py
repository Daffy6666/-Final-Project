"""Leave-one-clip-out (LOCO) experiments on data/processed (training clips only) + held-out test clips.

Models: baseline (p3 ActionMLP: raw 30x99 window, Adam 1e-3, bs16, 30 epochs, last epoch),
        mlp_plus (z-score + velocity features + dropout + weight decay + stride-5 training windows),
        cnn1d, gru (same features / recipe as mlp_plus).
Windows: 30 frames, stride 15 for evaluation (same as p2). A held-out clip contributes ONLY to evaluation in
its fold, so windows of one clip never appear on both sides of a split. Test clips (data/processed/test) are
never used for training or model selection. Selection of the "best" model uses LOCO accuracy only.
Run:  python train_experiments.py [--seeds 42 43 44]
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CLASSES = ["idle", "kick", "punch", "squat"]   # sorted order == p2 label ids
SEQ = 30
EVAL_STRIDE = 15
torch.set_num_threads(4)


# ---------------- data ----------------
def clip_features(a):
    """a: (T,33,3) processed keypoints -> {'pos': (T,99), 'posvel': (T,198)} (position + frame-to-frame velocity)."""
    pos = np.asarray(a, dtype=np.float32).reshape(len(a), 99)
    vel = np.diff(pos, axis=0, prepend=pos[:1])
    return dict(pos=pos, posvel=np.concatenate([pos, vel], 1))


def load_clips(split_dir, with_class_dirs=True):
    clips = []
    for ci, c in enumerate(CLASSES):
        for p in sorted((split_dir / c).glob("*_target.npy")):
            a = np.load(p).astype(np.float32)                  # (T,33,3) processed
            clips.append(dict(name=f"{c}/{p.name[:-11]}", y=ci, **clip_features(a)))
    return clips


def windows(feat, stride):
    return np.stack([feat[s:s + SEQ] for s in range(0, len(feat) - SEQ + 1, stride)]) if len(feat) >= SEQ else np.zeros((0, SEQ, feat.shape[1]), np.float32)


def make_xy(clips, feat, stride):
    X, y, cid = [], [], []
    for i, c in enumerate(clips):
        w = windows(c[feat], stride)
        X.append(w); y += [c["y"]] * len(w); cid += [i] * len(w)
    return np.concatenate(X), np.array(y), np.array(cid)


# ---------------- models ----------------
class MLPBase(nn.Module):          # identical to scripts/p3_train_mlp.py ActionMLP
    def __init__(self, F=99, nc=4):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(SEQ * F, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, nc))
    def forward(self, x): return self.network(x)


class MLPPlus(nn.Module):
    def __init__(self, F=198, nc=4, p=0.3):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(SEQ * F, 256), nn.ReLU(), nn.Dropout(p),
                                     nn.Linear(256, 128), nn.ReLU(), nn.Dropout(p), nn.Linear(128, nc))
    def forward(self, x): return self.network(x)


class CNN1D(nn.Module):
    def __init__(self, F=198, nc=4, p=0.3):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(F, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(64, nc))
    def forward(self, x): return self.head(self.conv(x.transpose(1, 2)).mean(dim=2))


class GRUNet(nn.Module):
    def __init__(self, F=198, nc=4, p=0.3):
        super().__init__()
        self.gru = nn.GRU(F, 64, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(64, nc))
    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1])


CFG = {
    "baseline": dict(cls=MLPBase, feat="pos", norm=False, stride=15, epochs=30, lr=1e-3, wd=0.0, bs=16),
    "mlp_plus": dict(cls=MLPPlus, feat="posvel", norm=True, stride=5, epochs=40, lr=1e-3, wd=1e-3, bs=32),
    "cnn1d": dict(cls=CNN1D, feat="posvel", norm=True, stride=5, epochs=40, lr=1e-3, wd=1e-3, bs=32),
    "gru": dict(cls=GRUNet, feat="posvel", norm=True, stride=5, epochs=40, lr=1e-3, wd=1e-3, bs=32),
}


def fit(name, train_clips, seed):
    cfg = CFG[name]
    X, y, _ = make_xy(train_clips, cfg["feat"], cfg["stride"])
    mu = sd = None
    if cfg["norm"]:
        mu = X.mean(axis=(0, 1), keepdims=True); sd = X.std(axis=(0, 1), keepdims=True) + 1e-6
        X = (X - mu) / sd
    torch.manual_seed(seed); np.random.seed(seed)
    model = cfg["cls"]()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=cfg["bs"], shuffle=True, generator=g)
    lossf = nn.CrossEntropyLoss()
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(); lossf(model(xb), yb).backward(); opt.step()
    model.eval()
    return model, mu, sd


def predict(name, model, mu, sd, clips):
    cfg = CFG[name]
    X, y, cid = make_xy(clips, cfg["feat"], EVAL_STRIDE)
    if mu is not None:
        X = (X - mu) / sd
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X.astype(np.float32))), 1).numpy()
    return y, prob, cid


def summarize(y, prob, cid, clips):
    """window-level and clip-level (mean prob over windows, like p4) predictions."""
    wp = prob.argmax(1)
    cl_true, cl_pred = [], []
    for i, c in enumerate(clips):
        m = cid == i
        if m.any():
            cl_true.append(c["y"]); cl_pred.append(int(prob[m].mean(0).argmax()))
    return wp, np.array(cl_true), np.array(cl_pred)


def acc(a, b): return float((np.asarray(a) == np.asarray(b)).mean())


def plot_cms(path, title, panels):
    fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8))
    axs = np.atleast_1d(axs)
    for ax, (t, yt, yp) in zip(axs, panels):
        cm = confusion_matrix(yt, yp, labels=range(4))
        ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{t}\nacc={acc(yt, yp):.3f} (n={len(yt)})", fontsize=10)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44]); a = ap.parse_args()
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    train = load_clips(PROC); test = load_clips(PROC / "test")
    print("train clips:", len(train), {c: sum(x["y"] == i for x in train) for i, c in enumerate(CLASSES)})
    print("test clips:", len(test), [t["name"] for t in test], flush=True)
    stats = {}
    for i, c in enumerate(CLASSES):
        cl = [x for x in train if x["y"] == i]
        stats[c] = dict(clips=len(cl), windows_stride15=int(sum(len(windows(x["pos"], 15)) for x in cl)),
                        windows_stride5=int(sum(len(windows(x["pos"], 5)) for x in cl)))
    stats["test"] = dict(clips=len(test), windows_stride15=int(sum(len(windows(x["pos"], 15)) for x in test)))
    res = {"data": stats, "seeds": a.seeds, "models": {}}
    t0 = time.time()
    for name in CFG:
        R = res["models"][name] = {"loco": {}, "test": {}}
        for seed in a.seeds:
            W_true, W_pred, C_true, C_pred = [], [], [], []
            for k in range(len(train)):
                tr = [c for j, c in enumerate(train) if j != k]
                model, mu, sd = fit(name, tr, seed)
                y, prob, cid = predict(name, model, mu, sd, [train[k]])
                wp, ct, cp = summarize(y, prob, cid, [train[k]])
                W_true += list(y); W_pred += list(wp); C_true += list(ct); C_pred += list(cp)
            R["loco"][seed] = dict(window_acc=acc(W_true, W_pred), clip_acc=acc(C_true, C_pred), n_windows=len(W_true), n_clips=len(C_true),
                                   W_true=[int(v) for v in W_true], W_pred=[int(v) for v in W_pred], C_true=[int(v) for v in C_true], C_pred=[int(v) for v in C_pred])
            print(f"[{time.time()-t0:6.0f}s] {name} seed={seed} LOCO window_acc={R['loco'][seed]['window_acc']:.3f} clip_acc={R['loco'][seed]['clip_acc']:.3f}", flush=True)
            # final model on all 21 training clips -> held-out test clips
            model, mu, sd = fit(name, train, seed)
            y, prob, cid = predict(name, model, mu, sd, test)
            wp, ct, cp = summarize(y, prob, cid, test)
            R["test"][seed] = dict(window_acc=acc(y, wp), clip_acc=acc(ct, cp), n_windows=int(len(y)),
                                   W_true=[int(v) for v in y], W_pred=[int(v) for v in wp], C_true=[int(v) for v in ct], C_pred=[int(v) for v in cp],
                                   clips=[t["name"] for t in test])
            print(f"           {name} seed={seed} TEST window_acc={R['test'][seed]['window_acc']:.3f} clip_acc={R['test'][seed]['clip_acc']:.3f}", flush=True)
            if seed == a.seeds[0]:   # save weights (trained on all 21 clips, first seed)
                torch.save(model.state_dict(), MODELS / f"{name}_all21_seed{seed}.pth")
                if mu is not None:
                    np.savez(MODELS / f"{name}_norm.npz", mean=mu, std=sd)
        L = R["loco"]
        R["loco_window_acc_mean"] = float(np.mean([v["window_acc"] for v in L.values()])); R["loco_window_acc_std"] = float(np.std([v["window_acc"] for v in L.values()]))
        R["loco_clip_acc_mean"] = float(np.mean([v["clip_acc"] for v in L.values()])); R["loco_clip_acc_std"] = float(np.std([v["clip_acc"] for v in L.values()]))
        R["test_window_acc_mean"] = float(np.mean([v["window_acc"] for v in R["test"].values()]))
        R["test_clip_acc_mean"] = float(np.mean([v["clip_acc"] for v in R["test"].values()]))
        s0 = a.seeds[0]
        R["loco_report_seed0"] = classification_report(L[s0]["W_true"], L[s0]["W_pred"], labels=range(4), target_names=CLASSES, output_dict=True, zero_division=0)
        R["loco_report_seed0_text"] = classification_report(L[s0]["W_true"], L[s0]["W_pred"], labels=range(4), target_names=CLASSES, zero_division=0)
        R["loco_cm_window_seed0"] = confusion_matrix(L[s0]["W_true"], L[s0]["W_pred"], labels=range(4)).tolist()
        R["loco_cm_clip_seed0"] = confusion_matrix(L[s0]["C_true"], L[s0]["C_pred"], labels=range(4)).tolist()
        R["test_cm_clip_seed0"] = confusion_matrix(R["test"][s0]["C_true"], R["test"][s0]["C_pred"], labels=range(4)).tolist()
        T0 = R["test"][s0]
        plot_cms(RESULTS / f"cm_{name}.png", f"{name} (seed {s0})", [
            ("LOCO, window-level (21 train clips)", L[s0]["W_true"], L[s0]["W_pred"]),
            ("LOCO, clip-level", L[s0]["C_true"], L[s0]["C_pred"]),
            ("TEST clips, window-level", T0["W_true"], T0["W_pred"]),
            ("TEST clips, clip-level", T0["C_true"], T0["C_pred"])])
        json.dump(res, open(RESULTS / "metrics.json", "w"), indent=1)
    best = max((n for n in CFG if n != "baseline"), key=lambda n: (res["models"][n]["loco_window_acc_mean"], res["models"][n]["loco_clip_acc_mean"]))
    res["best_by_loco"] = best
    json.dump(res, open(RESULTS / "metrics.json", "w"), indent=1)
    # markdown summary
    md = ["# Results (processed keypoints, 4 classes)", "", f"seeds: {a.seeds}", "", "| model | LOCO window acc | LOCO clip acc | TEST window acc (mean seeds) | TEST clip acc (mean seeds) |", "|---|---|---|---|---|"]
    for n in CFG:
        r = res["models"][n]
        md.append(f"| {n} | {r['loco_window_acc_mean']:.3f} ± {r['loco_window_acc_std']:.3f} | {r['loco_clip_acc_mean']:.3f} ± {r['loco_clip_acc_std']:.3f} | {r['test_window_acc_mean']:.3f} | {r['test_clip_acc_mean']:.3f} |")
    md += ["", f"Best non-baseline by LOCO: **{best}**", "", "## data", "```", json.dumps(stats, indent=1), "```"]
    for n in ("baseline", best):
        md += ["", f"## {n}: LOCO window-level classification report (seed {a.seeds[0]})", "```", res["models"][n]["loco_report_seed0_text"], "```", f"confusion (window): {res['models'][n]['loco_cm_window_seed0']}", f"confusion (clip): {res['models'][n]['loco_cm_clip_seed0']}"]
    (RESULTS / "metrics.md").write_text("\n".join(md), encoding="utf-8")
    print("\nBEST:", best, " total time", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()