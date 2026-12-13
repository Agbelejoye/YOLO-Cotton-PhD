#!/usr/bin/env python3
#===================================================
# 14_split_flowers.py  (Fixes for SPLIT and HALF-SHOWN flowers, tested fairly)
#
#   RUN with the OLD project's python:   python3 scripts/14_split_flowers.py 8.22.25 8.25.25
#            (first date = TUNING day, second = TEST day; also run it the other way round)
#
#   Why flowers are lost:  a flower half hidden by a leaf, or cut by the image edge, gives only
#   a small confident core (or 2-3 small pieces); each piece is below MIN_FLOWER_AREA / WHITE_MIN
#   and is removed.   filters.py is NOT changed: every fix is applied around clean_mask().
#   Fixes tried (one at a time, then together):
#     A. GROW  (hysteresis): the confident pixels (rule 0.6) are seeds; the piece is grown into the
#        connected pixels with P(pink)+P(white) >= LOW. The size rule then sees the WHOLE visible
#        flower, not only its core. (Same idea as Canny edge hysteresis.)
#     B. BRIDGE: pieces closer than K px are joined (closing) BEFORE the size rule, so a flower
#        split by a leaf or stem is judged as one flower.
#     C. EDGE: a piece touching the image edge is cut, so it needs only half the size limits.
#        (In the whole-field count the advisor's rule replaces this: an edge flower is counted
#         in the neighbouring image where it is complete.)
#     D. MERGE: detections whose centres are closer than D px are one flower (one count).
#   Settings are chosen on the TUNING day (best F1, all flowers) and applied unchanged to the TEST day.
#   Also prints WHERE the missed flowers are (near the edge or inside) before and after.
#   Writes results/test_set/<date>/pred_split_fix/<tile>.csv   (scored by 08_evaluate.py)
#===================================================
import os, sys, glob, itertools
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
TUNE, TEST = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("8.22.25", "8.25.25")
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, logistic_regression_multiclass, class_map, flower_prob_map, class_color_means
from filters import clean_mask, is_pink_blob
from util_cotton_flowers import calibration_for
import warnings; warnings.filterwarnings("ignore")
GRID = dict(LOW=[None, 0.3, 0.4, 0.5], K=[0, 5, 7], EDGE=[False, True], D=[0, 15])
EDGE_PX = 3                                   # "touches the edge" = within 3 px of it

def clean(FL, DATA, MEANS, min_area=MIN_FLOWER_AREA, white_min=WHITE_MIN):
    return clean_mask(FL, OPEN_KSIZE, min_area, PCA_THRESH, ASPECT_THRESH, data=DATA, means=MEANS, pink_dist=PINK_DIST,
                      white_min=white_min, white_bright=WHITE_BRIGHT, white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM,
                      pink_surround=PINK_SURROUND, green_dilate=GREEN_DILATE, green_min_int=GREEN_MIN_INT,
                      fp_white_surround=FP_WHITE_SURROUND, fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG,
                      small_pink_area=SMALL_PINK_AREA, brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN)

def blobs(mask, DATA, MEANS):
    n, L, S, C = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8); out = []
    for i in range(1, n):
        x, y, w, h = S[i, :4]
        out.append([C[i][0], C[i][1], "pink" if is_pink_blob(DATA[y:y+h, x:x+w][L[y:y+h, x:x+w] == i], MEANS) else "white", S[i, 4]])
    return out

def predict(T, p):
    DATA, MEANS, CM, FP = T["DATA"], T["MEANS"], T["CM"], T["FP"]
    FL = ((CM == 3) | (CM == 4)) & (FP >= CONF_THRESH)
    if p["LOW"] is not None:                                     # A. grow seeds into connected likely-flower pixels
        n, L = cv2.connectedComponents((FP >= p["LOW"]).astype(np.uint8), connectivity=8)
        good = np.zeros(n, bool); good[np.unique(L[FL])] = True; good[0] = False
        FL = good[L]
    if p["K"]:                                                   # B. bridge pieces closer than K px
        FL = cv2.morphologyEx(FL.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["K"], p["K"]))).astype(bool)
    key = (p["LOW"], p["K"])
    if key not in T["cache"]:
        T["cache"][key] = clean(FL, DATA, MEANS)
        T["cache"][key + ("half",)] = clean(FL, DATA, MEANS, MIN_FLOWER_AREA // 2, WHITE_MIN // 2)
    final = T["cache"][key]
    det = blobs(final, DATA, MEANS)
    if p["EDGE"]:                                                # C. half size limits for pieces cut by the edge
        H, W = final.shape; e = EDGE_PX
        for x, y, c, a in blobs(T["cache"][key + ("half",)], DATA, MEANS):
            if (x < e + 15 or y < e + 15 or x > W - e - 15 or y > H - e - 15):
                n, L = cv2.connectedComponents(T["cache"][key + ("half",)].astype(np.uint8), connectivity=8)
                lab = L[int(round(y)), int(round(x))]
                piece = L == lab if lab else None
                if piece is not None and (piece[:e].any() or piece[-e:].any() or piece[:, :e].any() or piece[:, -e:].any()) and not (piece & final).any():
                    det.append([x, y, c, a])
    if p["D"]:                                                   # D. one flower = one count
        det.sort(key=lambda q: -q[3]); kept = []
        for q in det:
            if all(np.hypot(q[0] - k[0], q[1] - k[1]) > p["D"] for k in kept):
                kept.append(q)
        det = kept
    return [(x, y, c) for x, y, c, a in det]

def prepare(date):
    day = [k for k, v in DATES.items() if v == date][0]; folder = os.path.join(RESULTS, "test_set", date)
    first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
    extra, _ = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
    X, y = load_training_classes(TRAIN_CSV, extra); model = logistic_regression_multiclass(X, y); MEANS = class_color_means(TRAIN_CSV, extra)
    tiles = []
    for t in sorted(glob.glob(os.path.join(folder, "tile_*.png"))):
        DATA = cv2.cvtColor(cv2.imread(t), cv2.COLOR_BGR2RGB).astype(np.int32)
        gt = [l.strip().split(",") for l in open(os.path.join(folder, "labels", os.path.basename(t)[:-4] + ".csv")).readlines()[1:] if l.strip()]
        tiles.append(dict(name=os.path.basename(t)[:-4], DATA=DATA, MEANS=MEANS, CM=class_map(DATA, model), FP=flower_prob_map(DATA, model),
                          gt=[(float(a), float(b), c) for a, b, c in gt], cache={}))
    return folder, tiles

def score(tiles, preds, cls="any", where=None):
    nr = npd = nh = 0
    for t, pr in zip(tiles, preds):
        H, W = t["DATA"].shape[:2]
        near = lambda q: min(q[0], q[1], W - q[0], H - q[1]) < 20          # within 20 px of the tile edge
        g = [q[:2] for q in t["gt"] if (cls == "any" or q[2] == cls) and (where is None or near(q) == (where == "edge"))]
        p = [q[:2] for q in pr if cls == "any" or q[2] == cls]
        nr += len(g); npd += len(p)
        if g and p:
            D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); r, c = linear_sum_assignment(D); nh += int((D[r, c] <= 30).sum())
    R = nh / max(nr, 1); P = nh / max(npd, 1)
    return nr, R, P, (2 * P * R / (P + R) if P + R else 0)

print("Preparing", TUNE); fold_tune, tune = prepare(TUNE)
print("Preparing", TEST); fold_test, test = prepare(TEST)
BASE = dict(LOW=None, K=0, EDGE=False, D=0)
results = []
for vals in itertools.product(*GRID.values()):
    p = dict(zip(GRID, vals)); results.append((score(tune, [predict(t, p) for t in tune])[3], p))
best = max(results, key=lambda r: r[0])[1]
singles = [("baseline", BASE), ("A grow", dict(BASE, LOW=best["LOW"] or 0.4)), ("B bridge", dict(BASE, K=best["K"] or 5)),
           ("C edge", dict(BASE, EDGE=True)), ("D merge", dict(BASE, D=15)), ("BEST (chosen on %s)" % TUNE, best)]
print("\nChosen on the tuning day:", best)
for name, tiles in (("TUNING " + TUNE, tune), ("TEST   " + TEST, test)):
    print("\n" + name)
    for lab, p in singles:
        pr = [predict(t, p) for t in tiles]; w = score(tiles, pr, "white"); k = score(tiles, pr, "pink"); a = score(tiles, pr)
        e = score(tiles, pr, "any", "edge"); i = score(tiles, pr, "any", "inside")
        print("  %-22s white R %3.0f%% P %3.0f%% | pink R %3.0f%% P %3.0f%% | ALL R %3.0f%% P %3.0f%% F1 %.2f | recall edge %3.0f%% (n=%d) inside %3.0f%% (n=%d)"
              % (lab, 100*w[1], 100*w[2], 100*k[1], 100*k[2], 100*a[1], 100*a[2], a[3], 100*e[1], e[0], 100*i[1], i[0]))
for folder, tiles in ((fold_tune, tune), (fold_test, test)):
    out = os.path.join(folder, "pred_split_fix"); os.makedirs(out, exist_ok=True)
    for t in tiles:
        with open(os.path.join(out, t["name"] + ".csv"), "w") as fh:
            fh.write("x,y,class\n")
            for x, y, c in predict(t, best):
                fh.write("%.1f,%.1f,%s\n" % (x, y, c))
print("\nSaved pred_split_fix/ for both days (score with 08_evaluate.py for 95% intervals)")
