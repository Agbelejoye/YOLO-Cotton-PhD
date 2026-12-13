#!/usr/bin/env python3
#===================================================
# 42_xu_tune.py  (Xu et al. 2018 given the SAME fair tuning our own methods got: every choice made on the
#                 OLD 40 tiles only, then frozen, then ONE run on the 50 new test tiles)
#
#   RUN:  .venv/bin/python scripts/42_xu_tune.py choose   (old tiles only; writes results/xu2018/XU_FROZEN.txt)
#         .venv/bin/python scripts/42_xu_tune.py test     (frozen settings; writes results/xu2018/tuned/<set>/<tile>.csv)
#         /usr/bin/python3 scripts/41_count_error.py      (scores everything, Xu tuned included)
#
#   What is tuned (the paper's own method stays: bright-spot candidates + the same small CNN on 36 x 36 patches):
#     L threshold     : 0.85, 0.90, 0.95  (0.75 = published fails on our bright soil, see 40)
#     training data   : "old"   = our old marked tiles only (as 40)
#                       "dryad" = their group's own marked DRONE images (Dryad 10.5061/dryad.5qfttdzhb: 2016-08-26 is
#                                 one of Xu's own survey dates, plus 2018 and 2021; ~6,700 flowers, close to the
#                                 ~9,000 blooms of the paper). Tractor (ground) sessions flower0x are left out.
#                       "both"  = dryad + our old tiles
#     CNN cut-off     : 0.3, 0.5, 0.7, 0.9  (the paper keeps class "bloom" = 0.5)
#   How chosen: train on one old day (+ Dryad when used), score white F1 on the OTHER old day, both ways;
#   the setting with the best mean F1 wins (ties: the simpler / published-closer one = listed first).
#   Dryad flowers are 16-29 px across, ours ~21 px, so no rescaling.
#===================================================
import os, sys, glob, json, time
import numpy as np
import cv2
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import RESULTS, DRYAD
import importlib
X40 = importlib.import_module("40_xu2018")                # candidates, patches, XuCNN, prob, load_set, score
torch.set_num_threads(8)                                  # training speed only (run time is measured on one core in 40)

OUT = os.path.join(RESULTS, "xu2018"); CACHE = os.path.join(OUT, "cache"); os.makedirs(CACHE, exist_ok=True)
THRS, DATA, CUTS = (0.85, 0.90, 0.95), ("old", "dryad", "both"), (0.3, 0.5, 0.7, 0.9)
DRYAD_UAV = ["2016-08-26", "2018-08-22", "2018-09-21"] + ["active_%d" % i for i in range(1, 10)]
PER_EPOCH = 10000                                          # bloom + non-bloom patches drawn per epoch (each half)

def dryad_patches(thr):                                    # candidates on every Dryad drone image; bloom = centre inside a flower box
    f = os.path.join(CACHE, "dryad_%.2f.npz" % thr)
    if os.path.exists(f):
        z = np.load(f); return z["X"], z["y"]
    X, y = [], []
    for s in DRYAD_UAV:
        for im in sorted(f for f in glob.glob(os.path.join(DRYAD, s, "images", "*")) if f.lower().endswith((".jpg", ".png"))):
            bgr = cv2.imread(im); H, W = bgr.shape[:2]
            lab = os.path.join(DRYAD, s, "labels", os.path.splitext(os.path.basename(im))[0] + ".txt")
            B = [list(map(float, l.split()[1:])) for l in open(lab) if l.strip()] if os.path.exists(lab) else []
            c = X40.candidates(bgr, thr)
            for x0, y0 in c:
                y.append(int(any(abs(x0 / W - bx) <= bw / 2 and abs(y0 / H - by) <= bh / 2 for bx, by, bw, bh in B)))
            X.append((X40.patches(bgr, c) * 255).astype(np.uint8))
    X, y = np.concatenate(X), np.array(y)
    np.savez_compressed(f, X=X, y=y); return X, y

def old_patches(T, thr):
    X, y = X40.training_patches(T, thr)
    return (X * 255).astype(np.uint8), y

def train(Xs, ys, seed=0):                                 # the paper's training: 20 epochs, lr 0.01 / 10 every 10, batch 256, reg 0.01, balanced
    X = np.concatenate(Xs); y = np.concatenate(ys)
    pos, neg = X[y == 1], X[y == 0]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = X40.XuCNN()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, 10, 0.1)
    for ep in range(20):
        n = min(PER_EPOCH, len(neg))
        P = pos[rng.choice(len(pos), n, len(pos) < n)]
        f, k = rng.integers(0, 2, n), rng.integers(0, 4, n)                    # random flip / rotation of bloom patches
        P = np.stack([np.rot90(np.flip(p, 1) if a else p, b) for p, a, b in zip(P, f, k)])
        Xe = np.concatenate([P, neg[rng.choice(len(neg), n, False)]]).astype(np.float32) / 255.0
        ye = np.r_[np.ones(n), np.zeros(n)].astype(np.int64); o = rng.permutation(len(ye))
        Xt = torch.tensor(Xe[o]).permute(0, 3, 1, 2); yt = torch.tensor(ye[o])
        for i in range(0, len(yt), 256):
            opt.zero_grad(); nn.functional.cross_entropy(model(Xt[i:i + 256]), yt[i:i + 256]).backward(); opt.step()
        sched.step()
    model.eval(); return model

def sources(data, thr, T):
    Xs, ys = [], []
    if data in ("dryad", "both"):
        a, b = dryad_patches(thr); Xs.append(a); ys.append(b)
    if data in ("old", "both"):
        a, b = old_patches(T, thr); Xs.append(a); ys.append(b)
    return Xs, ys

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "choose"
    OLD = {"8.22.25": X40.load_set("8.22.25"), "8.25.25": X40.load_set("8.25.25")}
    if step == "choose":
        rows = []; t0 = time.time()
        for thr in THRS:
            if True:
                a, b = dryad_patches(thr)
                print("L %.2f: Dryad candidates %d, of which bloom %d   (%.0f s)" % (thr, len(b), b.sum(), time.time() - t0), flush=True)
            for data in DATA:
                F = {c: [] for c in CUTS}
                for tr, te in (("8.22.25", "8.25.25"), ("8.25.25", "8.22.25")):
                    Xs, ys = sources(data, thr, OLD[tr])
                    model = train(Xs, ys)
                    D = [X40.detect(model, t["bgr"], thr) for t in OLD[te]]
                    for c in CUTS:
                        F[c].append(X40.score(OLD[te], D, c)[5])
                for c in CUTS:
                    rows.append(dict(thr=thr, data=data, cut=c, F_25=F[c][0], F_22=F[c][1], mean=float(np.mean(F[c]))))
                    print("L %.2f  data %-5s  cut %.1f : F1 on 25 Aug %.3f, on 22 Aug %.3f, mean %.3f   (%.0f s)"
                          % (thr, data, c, F[c][0], F[c][1], np.mean(F[c]), time.time() - t0), flush=True)
        best = max(rows, key=lambda r: r["mean"])                  # max() keeps the FIRST of equal values
        with open(os.path.join(OUT, "XU_FROZEN.txt"), "w") as fh:
            fh.write("Chosen by 42_xu_tune.py on the OLD 40 tiles only (train one day, score the other), before the test tiles were used.\n")
            fh.write("CHOSEN: %s\n" % json.dumps(dict(thr=best["thr"], data=best["data"], cut=best["cut"], mean_F1=round(best["mean"], 3))))
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print("CHOSEN:", best)
    else:
        L = open(os.path.join(OUT, "XU_FROZEN.txt")).read().splitlines()
        CH = json.loads([l for l in L if l.startswith("CHOSEN")][0].split(": ", 1)[1])
        Xs, ys = sources(CH["data"], CH["thr"], OLD["8.22.25"] + OLD["8.25.25"])
        model = train(Xs, ys)
        torch.save(model.state_dict(), os.path.join(OUT, "xu_cnn_tuned.pt"))
        for s in ("new_8.19.25", "new_8.22.25", "new_8.25.25", "8.22.25", "8.25.25"):
            T = OLD.get(s) or X40.load_set(s); d = os.path.join(OUT, "tuned", s); os.makedirs(d, exist_ok=True)
            for t in T:
                with open(os.path.join(d, t["name"] + ".csv"), "w") as fh:
                    fh.write("x,y,prob\n")
                    for x, y, p in X40.detect(model, t["bgr"], CH["thr"]):
                        fh.write("%.1f,%.1f,%.4f\n" % (x, y, p))
            print(s, len(T), "tiles written", flush=True)
        torch.set_num_threads(1)                                   # time: one core, whole 8192 x 6144 image (as 40)
        lines = []
        for day, fn in (("day_08-19", "S1038807.JPG"), ("day_08-22", "S1039581.JPG"), ("day_08-25", "S1040917.JPG")):
            bgr = cv2.imread(os.path.join(X40.OLD_PROJECT, "IMAGES/by_day", day, fn))
            t0 = time.perf_counter(); d = X40.detect(model, bgr, CH["thr"]); sec = time.perf_counter() - t0
            lines.append("tuned,%s,%s,%d,%d,%.1f" % (day, fn, len(d), sum(p >= CH["cut"] for *_, p in d), sec))
        tf = os.path.join(OUT, "time.csv"); old = [l for l in open(tf).read().splitlines() if not l.startswith("tuned,")]
        open(tf, "w").write("\n".join(old + lines) + "\n"); print("\n".join(lines))
        print("cut-off for scoring:", CH["cut"])
