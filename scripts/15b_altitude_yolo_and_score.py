#!/usr/bin/env python3
#===================================================
# 15b_altitude_yolo_and_score.py  (YOLO on the same shrunk tiles + the scores; run after 15a)
#
#   RUN:  .venv/bin/python scripts/15b_altitude_yolo_and_score.py 8.25.25
#
#   YOLO is run with the image size and cut-off chosen in 13_yolo_their_settings.py
#   (results/test_set/yolo_chosen.txt): the model input stays the same size, so the shrunk tile's
#   flowers reach the model as large as they can be (the fairest choice for YOLO).
#   Also: does recall change with the REAL altitude of each tile (9-11 m)?  (Spearman correlation)
#===================================================
import os, sys, glob
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
SCALES = [1.0, 0.8, 0.67, 0.5]
folder = os.path.join(RESULTS, "test_set", date)
SUB, CONF = open(os.path.join(RESULTS, "test_set", "yolo_chosen.txt")).read().split()
CONF = float(CONF); SIZE = int(SUB.split("_")[-1])
model = YOLO(YOLO_WEIGHTS)
tiles = sorted(glob.glob(os.path.join(folder, "tile_*.png")))

for s in SCALES:
    out = os.path.join(folder, "pred_alt%.2f_yolo" % s); os.makedirs(out, exist_ok=True)
    for t in tiles:
        img = cv2.imread(t)
        if s != 1.0:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        r = model.predict(img, imgsz=SIZE, conf=CONF, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy() / s
        with open(os.path.join(out, os.path.basename(t)[:-4] + ".csv"), "w") as fh:
            fh.write("x,y,class\n")
            for x1, y1, x2, y2 in b:
                fh.write("%.1f,%.1f,white\n" % ((x1 + x2) / 2, (y1 + y2) / 2))

def tile_scores(sub, cls):
    rows = []
    for t in tiles:
        n = os.path.basename(t)[:-4]
        g = [(float(a), float(b)) for a, b, c in (l.strip().split(",") for l in open(os.path.join(folder, "labels", n + ".csv")).readlines()[1:] if l.strip()) if cls == "any" or c == cls]
        p = [(float(r[0]), float(r[1])) for r in (l.strip().split(",") for l in open(os.path.join(folder, sub, n + ".csv")).readlines()[1:] if l.strip()) if cls == "any" or r[2] == cls]
        h = 0
        if g and p:
            D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); r, c = linear_sum_assignment(D); h = int((D[r, c] <= 30).sum())
        rows.append((len(g), len(p), h))
    return rows

def total(rows):
    nr, npd, nh = np.sum(rows, axis=0); R = nh / max(nr, 1); P = nh / max(npd, 1)
    return R, P, (2 * P * R / (P + R) if P + R else 0)

print("%s  (scale 1.0 = real flight ~10 m; 0.5 = same camera at ~20 m)" % date)
print("%-6s %-12s %-24s %-24s" % ("scale", "method", "white R / P / F1", "all flowers R / P / F1"))
for s in SCALES:
    for name, sub in (("ours fixed", "pred_alt%.2f_ours_fixed" % s), ("ours gsd", "pred_alt%.2f_ours_gsd" % s), ("YOLO", "pred_alt%.2f_yolo" % s)):
        if not os.path.isdir(os.path.join(folder, sub)):
            continue
        w = total(tile_scores(sub, "white")); a = total(tile_scores(sub, "any") if name != "YOLO" else tile_scores(sub, "any"))
        print("%-6.2f %-12s R %3.0f%% P %3.0f%% F1 %.2f    R %3.0f%% P %3.0f%% F1 %.2f" % (s, name, 100*w[0], 100*w[1], w[2], 100*a[0], 100*a[1], a[2]))

alt = [float(l.split(",")[8]) for l in open(os.path.join(folder, "tiles.csv")).readlines()[1:]]
print("\nReal altitude of the tiles: %.1f-%.1f m (GSD %.2f-%.2f cm/px)" % (min(alt), max(alt), 0.0211*min(alt), 0.0211*max(alt)))
for name, sub in (("ours", "pred_ours"), ("YOLO", "pred_alt1.00_yolo")):
    rec = [h / n if n else np.nan for n, p, h in tile_scores(sub, "white")]
    ok = [i for i, v in enumerate(rec) if np.isfinite(v)]
    rho, pv = spearmanr([alt[i] for i in ok], [rec[i] for i in ok])
    print("  %-5s white recall vs altitude: Spearman rho %+.2f (p=%.2f, %d tiles)" % (name, rho, pv, len(ok)))
