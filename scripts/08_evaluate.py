#!/usr/bin/env python3
#===================================================
# 08_evaluate.py  (Score every algorithm against YOUR marks on the test tiles)
#
#   RUN:  .venv/bin/python scripts/08_evaluate.py 8.25.25 8.22.25
#
#   A prediction and a marked flower closer than MATCH_PX = a hit (one-to-one,
#   Hungarian matching), done separately for white, for pink, and for "any flower".
#     recall    = hits / real flowers        (how many real flowers were found)
#     precision = hits / predictions         (how many predictions are real)
#     F1        = 2 * P * R / (P + R)
#     count error per tile = |predicted count - real count|
#   95% intervals: bootstrap over tiles (tiles resampled 2000 times).
#   Only tiles you have marked (labels/*.csv) are used.
#   Writes results/test_set/scores.csv and review pictures in results/test_set/<date>/review/
#===================================================
import os, sys, glob
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

dates = sys.argv[1:] or ["8.25.25", "8.22.25"]
MATCH_PX = 30          # ~7 cm at 0.23 cm/px; a flower is 20-30 px wide
rng = np.random.default_rng(2026)

def read(path, min_conf=None):
    if not os.path.exists(path):
        return []
    rows = [l.strip().split(",") for l in open(path).readlines()[1:] if l.strip()]
    if min_conf is not None:
        rows = [r for r in rows if float(r[3]) >= min_conf]
    return [(float(r[0]), float(r[1]), r[2]) for r in rows]

def hits(gt, pr):
    if not gt or not pr:
        return 0
    D = np.linalg.norm(np.array(gt)[:, None, :] - np.array(pr)[None, :, :], axis=2)
    r, c = linear_sum_assignment(D)
    return int((D[r, c] <= MATCH_PX).sum())

ALGOS = [("ours", "pred_ours", None), ("yolo_conf50", "pred_yolo", YOLO_MIN_CONF), ("yolo_conf25", "pred_yolo", YOLO_LOW_CONF)]
#--- every classifier tried inside our pipeline (10_classifier_comparison_pipeline.py) is scored too ---
for p in sorted(set(os.path.basename(f) for d in dates for f in glob.glob(os.path.join(RESULTS, "test_set", d, "pred_*")))):
    if p not in ("pred_ours", "pred_yolo"):
        ALGOS.append(("pipe_" + p[5:], p, None))
per_tile = {a[0]: [] for a in ALGOS}        # rows of (date, tile, cls, n_real, n_pred, n_hit)
for date in dates:
    folder = os.path.join(RESULTS, "test_set", date)
    labs = sorted(glob.glob(os.path.join(folder, "labels", "*.csv")))
    print("%s: %d marked tiles" % (date, len(labs)))
    os.makedirs(os.path.join(folder, "review"), exist_ok=True)
    for lab in labs:
        t = os.path.basename(lab)[:-4]; gt = read(lab)
        vis = cv2.imread(os.path.join(folder, t + ".png"))
        for x, y, c in gt:            # ground truth: big circles
            cv2.circle(vis, (int(x), int(y)), 16, (0, 230, 255) if c == "white" else (255, 0, 255), 2)
        for name, sub, mc in ALGOS:
            pr = read(os.path.join(folder, sub, t + ".csv"), mc)
            for cls in ("white", "pink", "any"):
                g = [(x, y) for x, y, c in gt if cls == "any" or c == cls]
                p = [(x, y) for x, y, c in pr if cls == "any" or c == cls]
                per_tile[name].append((date, t, cls, len(g), len(p), hits(g, p)))
            if name in ("ours", "yolo_conf50"):   # predictions: small crosses (ours green, YOLO cyan)
                col = (0, 200, 0) if name == "ours" else (255, 255, 0)
                for x, y, c in pr:
                    cv2.drawMarker(vis, (int(x), int(y)), col, cv2.MARKER_CROSS, 14, 2)
        cv2.imwrite(os.path.join(folder, "review", t + "_review.png"), vis)

def score(rows):
    n_real = sum(r[3] for r in rows); n_pred = sum(r[4] for r in rows); n_hit = sum(r[5] for r in rows)
    R = n_hit / n_real if n_real else np.nan; P = n_hit / n_pred if n_pred else np.nan
    F = 2 * P * R / (P + R) if (P + R) else np.nan
    mae = np.mean([abs(r[4] - r[3]) for r in rows]) if rows else np.nan
    return n_real, n_pred, n_hit, R, P, F, mae

def boot(rows, k):                    # 95% interval of recall (k=3) or precision (k=4)
    tiles = sorted(set((r[0], r[1]) for r in rows)); vals = []
    if len(tiles) < 3:
        return (np.nan, np.nan)
    for _ in range(2000):
        pick = [tiles[i] for i in rng.integers(0, len(tiles), len(tiles))]
        sub = [r for tt in pick for r in rows if (r[0], r[1]) == tt]
        v = score(sub)[k]
        if np.isfinite(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)

lines = ["algorithm,class,real,predicted,hits,recall,recall_lo,recall_hi,precision,precision_lo,precision_hi,F1,count_MAE_per_tile"]
print("\n%-12s %-6s %5s %5s %5s  %-20s %-20s %5s %6s" % ("algorithm", "class", "real", "pred", "hit", "recall [95%]", "precision [95%]", "F1", "MAE"))
for name, _, _ in ALGOS:
    for cls in ("white", "pink", "any"):
        rows = [r for r in per_tile[name] if r[2] == cls]
        if not rows:
            continue
        nr, npd, nh, R, P, F, mae = score(rows); rl, rh = boot(rows, 3); pl, ph = boot(rows, 4)
        print("%-12s %-6s %5d %5d %5d  %4.0f%% [%3.0f-%3.0f]      %4.0f%% [%3.0f-%3.0f]      %5.2f %6.2f"
              % (name, cls, nr, npd, nh, 100*R, 100*rl, 100*rh, 100*P, 100*pl, 100*ph, F, mae))
        lines.append("%s,%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f" % (name, cls, nr, npd, nh, R, rl, rh, P, pl, ph, F, mae))
open(os.path.join(RESULTS, "test_set", "scores.csv"), "w").write("\n".join(lines) + "\n")
print("\nSaved scores.csv and review pictures (big circle = your mark, green cross = ours, cyan cross = YOLO)")
