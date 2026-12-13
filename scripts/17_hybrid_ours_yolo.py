#!/usr/bin/env python3
#===================================================
# 17_hybrid_ours_yolo.py  (Best of both: our pink + white, plus YOLO's white flowers we missed)
#
#   RUN:  .venv/bin/python scripts/17_hybrid_ours_yolo.py 8.22.25 8.25.25
#            (first date = TUNING day, second = TEST day; needs pred_ours/ and 13's YOLO output)
#
#   Rule (C and M chosen on the TUNING day only):
#     ours (pink + white)  +  every YOLO box (conf >= C) that is not within M px of one of ours
#   Pink always comes from ours (YOLO has no pink class).
#   Writes results/test_set/<date>/pred_hybrid/<tile>.csv   (scored by 08_evaluate.py)
#===================================================
import os, sys, glob, itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
TUNE, TEST = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("8.22.25", "8.25.25")
YSUB = open(os.path.join(RESULTS, "test_set", "yolo_chosen.txt")).read().split()[0]
GRID = dict(C=[0.25, 0.35, 0.50, 0.60, 0.70], M=[15, 25, 35])

def rows(path):
    return [l.strip().split(",") for l in open(path).readlines()[1:] if l.strip()] if os.path.exists(path) else []

def load(date):
    folder = os.path.join(RESULTS, "test_set", date); T = []
    for lab in sorted(glob.glob(os.path.join(folder, "labels", "*.csv"))):
        n = os.path.basename(lab)
        T.append(dict(name=n, gt=[(float(a), float(b), c) for a, b, c in rows(lab)],
                      ours=[(float(r[0]), float(r[1]), r[2]) for r in rows(os.path.join(folder, "pred_ours", n))],
                      yolo=[(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(folder, YSUB, n))]))
    return folder, T

def predict(t, p):
    out = list(t["ours"])
    for x, y, c in t["yolo"]:
        if c >= p["C"] and all(np.hypot(x - a, y - b) > p["M"] for a, b, _ in out):
            out.append((x, y, "white"))
    return out

def score(T, p, cls="any"):
    nr = npd = nh = 0
    for t in T:
        pr = predict(t, p) if p else t["ours"]
        g = [q[:2] for q in t["gt"] if cls == "any" or q[2] == cls]; q2 = [q[:2] for q in pr if cls == "any" or q[2] == cls]
        nr += len(g); npd += len(q2)
        if g and q2:
            D = np.linalg.norm(np.array(g)[:, None] - np.array(q2)[None], axis=2); r, c = linear_sum_assignment(D); nh += int((D[r, c] <= 30).sum())
    R = nh / max(nr, 1); P = nh / max(npd, 1)
    return R, P, (2 * P * R / (P + R) if P + R else 0)

ft, tune = load(TUNE); fs, test = load(TEST)
best = max((dict(zip(GRID, v)) for v in itertools.product(*GRID.values())), key=lambda p: score(tune, p)[2])
print("YOLO used:", YSUB, "| chosen on", TUNE, ":", best)
for name, T in (("TUNING " + TUNE, tune), ("TEST   " + TEST, test)):
    for lab, p in (("ours alone", None), ("hybrid", best)):
        w = score(T, p, "white"); k = score(T, p, "pink"); a = score(T, p)
        print("%s %-10s white R %3.0f%% P %3.0f%% | pink R %3.0f%% P %3.0f%% | ALL R %3.0f%% P %3.0f%% F1 %.2f"
              % (name, lab, 100*w[0], 100*w[1], 100*k[0], 100*k[1], 100*a[0], 100*a[1], a[2]))
for folder, T in ((ft, tune), (fs, test)):
    out = os.path.join(folder, "pred_hybrid"); os.makedirs(out, exist_ok=True)
    for t in T:
        with open(os.path.join(out, t["name"]), "w") as fh:
            fh.write("x,y,class\n")
            for x, y, c in predict(t, best):
                fh.write("%.1f,%.1f,%s\n" % (x, y, c))
open(os.path.join(RESULTS, "test_set", "hybrid_chosen.txt"), "w").write("%s C %.2f M %d\n" % (YSUB, best["C"], best["M"]))
print("Saved pred_hybrid/ for both days")
