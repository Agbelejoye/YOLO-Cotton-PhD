#!/usr/bin/env python3
#===================================================
# 19b_dryad_yolo_and_score.py  (External test, step 2: YOLO on the same images + all the scores)
#
#   RUN:  .venv/bin/python scripts/19b_dryad_yolo_and_score.py size   (flower sizes only; do this first)
#         .venv/bin/python scripts/19b_dryad_yolo_and_score.py        (after 19a)
#
#   Part 1: how big is a flower, in pixels, when it reaches the model?
#           their training sessions at imgsz 720  vs  our tiles at imgsz 512
#   Part 2: YOLO at 512, 720 (training size), 1152 (native), 1376 (their inference size) with cut-offs
#           0.10 / 0.25 / 0.50, against OUR pipeline, on their own labels.
#   Their labels have ONE class (flower, mostly white), so the fair comparison is ours WHITE vs their labels.
#   A hit = within 1.2 x the session's median flower box (same ratio as our 30 px / 25 px), one-to-one.
#   Writes results/dryad/flower_size.txt and results/dryad/scores.csv
#===================================================
import os, sys, glob
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "dryad"); os.makedirs(OUT, exist_ok=True)
SIZES = [512, 720, 1152, 1376]; CONFS = [0.10, 0.25, 0.50]
TRAIN = ["active_1", "active_2", "active_3", "active_4", "active_6", "active_7", "active_8", "active_9"]
rng = np.random.default_rng(2026)
model = YOLO(YOLO_WEIGHTS)

def labelled(session):
    for l in sorted(glob.glob(os.path.join(DRYAD, session, "labels", "*.txt"))):
        im = os.path.join(DRYAD, session, "images", os.path.basename(l)[:-4] + ".JPG")
        if os.path.exists(im):
            yield im, l

def boxes(im, l):
    H, W = cv2.imread(im).shape[:2]; out = []
    for r in open(l):
        if r.strip():
            c, x, y, w, h = r.split()[:5]; out.append((float(x) * W, float(y) * H, float(w) * W, float(h) * H))
    return W, H, out

#--- Part 1 ---
print("How big is a flower when it reaches the model? (median box side, px)")
for s in TRAIN:
    v = []
    for im, l in labelled(s):
        W, H, b = boxes(im, l); v += [(np.sqrt(q[2] * q[3]), np.sqrt(q[2] * q[3]) * 720 / max(W, H)) for q in b]
    print("  their training session %-10s original %5.1f  at training size 720: %5.1f" % (s, np.median([a for a, _ in v]), np.median([a for _, a in v])))
side = []
for d in ("8.25.25", "8.22.25"):
    f = os.path.join(RESULTS, "test_set", d)
    for t in sorted(glob.glob(os.path.join(f, "tile_*.png"))):
        g = [(float(a.split(",")[0]), float(a.split(",")[1])) for a in open(os.path.join(f, "labels", os.path.basename(t)[:-4] + ".csv")).readlines()[1:] if a.strip() and a.strip().endswith("white")]
        r = model.predict(cv2.imread(t), imgsz=928, conf=0.25, verbose=False)[0]
        for x1, y1, x2, y2 in r.boxes.xyxy.cpu().numpy():
            if any(np.hypot((x1 + x2) / 2 - a, (y1 + y2) / 2 - b) <= 30 for a, b in g):      # boxes on real white flowers only
                side.append(np.sqrt((x2 - x1) * (y2 - y1)))
ours = float(np.median(side))
open(os.path.join(OUT, "flower_size.txt"), "w").write("%.1f\n" % ours)
print("  OUR white flowers (%d boxes)    original %5.1f" % (len(side), ours))
for z in (448, 512, 640, 928, 1376):
    print("     on our 900 px tiles at imgsz %-5d: %5.1f" % (z, ours * z / 900))
if len(sys.argv) > 1 and sys.argv[1] == "size":
    print("Saved flower_size.txt; now run 19a"); sys.exit()

#--- Part 2 ---
SESS = DRYAD_TEST + DRYAD_VAL
for s in SESS:
    for z in SIZES:
        out = os.path.join(OUT, s, "pred_yolo_%d" % z); os.makedirs(out, exist_ok=True)
        for im, l in labelled(s):
            p = os.path.join(out, os.path.basename(l)[:-4] + ".csv")
            if os.path.exists(p):
                continue
            r = model.predict(im, imgsz=z, conf=0.10, verbose=False)[0]
            with open(p, "w") as fh:
                fh.write("x,y,class,conf\n")
                for (x1, y1, x2, y2), q in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    fh.write("%.1f,%.1f,white,%.3f\n" % ((x1 + x2) / 2, (y1 + y2) / 2, q))
    print(s, "YOLO done", flush=True)

def rows(p):
    return [l.strip().split(",") for l in open(p).readlines()[1:] if l.strip()]

GT = {}
for s in SESS:
    GT[s] = {}
    for im, l in labelled(s):
        W, H, b = boxes(im, l); GT[s][os.path.basename(l)[:-4]] = b
    GT[s]["_r"] = 1.2 * np.median([np.sqrt(q[2] * q[3]) for n, v in GT[s].items() if n != "_r" for q in v])

def per_image(sessions, pred):
    """pred(session, name) -> list of (x, y); returns rows of (real, predicted, hits) per image"""
    R = []
    for s in sessions:
        for n, b in GT[s].items():
            if n == "_r":
                continue
            g = [q[:2] for q in b]; p = pred(s, n); h = 0
            if g and p:
                D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); a, c = linear_sum_assignment(D); h = int((D[a, c] <= GT[s]["_r"]).sum())
            R.append((len(g), len(p), h))
    return np.array(R, float)

def prf(R):
    n, p, h = R.sum(0); r = h / max(n, 1); q = h / max(p, 1)
    return r, q, (2 * r * q / (r + q) if r + q else 0)

def ci(R):
    v = [prf(R[rng.integers(0, len(R), len(R))])[2] for _ in range(1000)]
    return np.percentile(v, [2.5, 97.5])

def yolo(z, c):
    return lambda s, n: [(float(r[0]), float(r[1])) for r in rows(os.path.join(OUT, s, "pred_yolo_%d" % z, n + ".csv")) if float(r[3]) >= c]

def ours(mode, cls):
    return lambda s, n: [(float(r[0]), float(r[1])) for r in rows(os.path.join(OUT, s, "pred_ours_" + mode, n + ".csv")) if cls == "any" or r[2] == cls]

def hybrid(s, n):
    a = ours("scale", "white")(s, n); out = list(a); m = 15 * GT[s]["_r"] / 30
    for x, y in yolo(720, 0.25)(s, n):
        if all(np.hypot(x - u, y - v) > m for u, v in out):
            out.append((x, y))
    return out

METHODS = [("YOLO 1376 conf .50 (their exact settings)", yolo(1376, .50))]
METHODS += [("YOLO %d conf %.2f" % (z, c), yolo(z, c)) for z in SIZES for c in CONFS if (z, c) != (1376, .50)]
METHODS += [("Ours WHITE, fixed limits", ours("fixed", "white")), ("Ours WHITE, scaled limits", ours("scale", "white")),
            ("Ours ALL, scaled limits", ours("scale", "any")), ("Hybrid (ours white scaled + YOLO 720 .25)", hybrid)]
lines = ["group,method,images,real,predicted,hits,recall,precision,F1,F1_lo,F1_hi"]
for group, ss in (("TEST 2018", DRYAD_TEST), ("VAL 2016", ["2016-08-26"]), ("VAL active_5", ["active_5"])):
    print("\n%s  (images %d, flowers %d)" % (group, sum(len(GT[s]) - 1 for s in ss), sum(len(v) for s in ss for n, v in GT[s].items() if n != "_r")))
    for name, f in METHODS:
        R = per_image(ss, f); r, q, F = prf(R); lo, hi = ci(R)
        print("  %-44s R %3.0f%% P %3.0f%% F1 %.2f [%.2f-%.2f]  pred %d" % (name, 100*r, 100*q, F, lo, hi, R[:, 1].sum()))
        lines.append("%s,%s,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f" % (group, name, len(R), R[:, 0].sum(), R[:, 1].sum(), R[:, 2].sum(), r, q, F, lo, hi))
open(os.path.join(OUT, "scores.csv"), "w").write("\n".join(lines) + "\n")
print("\nSaved", os.path.join(OUT, "scores.csv"))
