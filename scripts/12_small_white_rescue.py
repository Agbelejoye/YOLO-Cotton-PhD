#!/usr/bin/env python3
#===================================================
# 12_small_white_rescue.py  (Fix test: give back SMALL but very BRIGHT white flowers)
#
#   RUN with the OLD project's python:   python3 scripts/12_small_white_rescue.py 8.22.25 8.25.25
#            (first date = TUNING day, second date = TEST day: never tune on the test day)
#
#   Diagnosis (22 Aug): every missed white flower was correctly coloured and very bright
#   (brightness 211-245) but removed for being SMALL (5-59 px < MIN_FLOWER_AREA 30 / WHITE_MIN 60):
#   only the flower's confident core passes the 0.6 rule.
#   Rescue rule (added AFTER the normal pipeline; filters.py is NOT changed):
#     a piece found by the classifier (after the plant-area step, before opening) that the
#     pipeline dropped is given back as a WHITE flower if
#        area >= A_MIN  and  mean brightness >= B_MIN  and  it is brighter than the ring
#        of pixels around it by >= C_MIN  and  green surround >= S_MIN (it sits on the canopy)
#     pieces closer than 6 px are merged first, so one flower = one detection.
#   A_MIN, B_MIN, C_MIN, S_MIN are chosen on the TUNING day (best F1 for all flowers), then the
#   SAME values are applied to the TEST day.  Predictions -> pred_rescue/  (scored by 08_evaluate.py)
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
from filters import clean_mask, is_pink_blob, vegetation
from util_cotton_flowers import calibration_for
import warnings; warnings.filterwarnings("ignore")
GRID = dict(A_MIN=[5, 8, 12, 16, 20], B_MIN=[180, 200, 215, 230], C_MIN=[20, 40, 60], S_MIN=[0.0, 0.15, 0.30])

def prepare(date):
    """run the normal pipeline once per tile; keep what the rescue needs"""
    day = [k for k, v in DATES.items() if v == date][0]; folder = os.path.join(RESULTS, "test_set", date)
    first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
    extra, _ = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
    X, y = load_training_classes(TRAIN_CSV, extra); model = logistic_regression_multiclass(X, y); MEANS = class_color_means(TRAIN_CSV, extra)
    tiles = []
    for t in sorted(glob.glob(os.path.join(folder, "tile_*.png"))):
        DATA = cv2.cvtColor(cv2.imread(t), cv2.COLOR_BGR2RGB).astype(np.int32)
        CM = class_map(DATA, model); FP = flower_prob_map(DATA, model); FL = ((CM == 3) | (CM == 4)) & (FP >= CONF_THRESH)
        st = clean_mask(FL, OPEN_KSIZE, MIN_FLOWER_AREA, PCA_THRESH, ASPECT_THRESH, data=DATA, means=MEANS, pink_dist=PINK_DIST,
                        white_min=WHITE_MIN, white_bright=WHITE_BRIGHT, white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM,
                        pink_surround=PINK_SURROUND, green_dilate=GREEN_DILATE, green_min_int=GREEN_MIN_INT,
                        fp_white_surround=FP_WHITE_SURROUND, fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG,
                        small_pink_area=SMALL_PINK_AREA, brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN, return_stages=True)
        final = st["6_fp"]
        # normal detections
        n, L, S, C = cv2.connectedComponentsWithStats(final.astype(np.uint8), 8)
        base = []
        for i in range(1, n):
            x, yy, w, h = S[i, :4]
            base.append((C[i][0], C[i][1], "pink" if is_pink_blob(DATA[yy:yy+h, x:x+w][L[yy:yy+h, x:x+w] == i], MEANS) else "white"))
        # rescue candidates: classifier pieces (after plant area) that are white-ish and not already kept
        raw = st["1_raw"].astype(np.uint8)
        n2, L2, S2, C2 = cv2.connectedComponentsWithStats(cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), 8)   # pieces < 6 px apart -> one
        bright = DATA[..., :3].mean(axis=2); sur = cv2.blur(vegetation(DATA, VEG_EXG), (25, 25))
        cands = []
        for i in range(1, n2):
            blob = L2 == i
            if (blob & final).any():
                continue
            px = DATA[blob & raw.astype(bool)][:, :3]
            if len(px) == 0:
                continue
            mc = px.mean(0); near = int(np.sqrt(((MEANS - mc) ** 2).sum(1)).argmin())
            if near != 4:
                continue                                      # only white-coloured pieces
            x, yy, w, h = S2[i, :4]; H, W = blob.shape
            x0, y0, x1, y1 = max(0, x-6), max(0, yy-6), min(W, x+w+6), min(H, yy+h+6)
            b = blob[y0:y1, x0:x1]; ring = cv2.dilate(b.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~b
            contrast = bright[y0:y1, x0:x1][b].mean() - bright[y0:y1, x0:x1][ring].mean() if ring.any() else 0
            cands.append((C2[i][0], C2[i][1], int(raw[blob].sum()), float(bright[blob & raw.astype(bool)].mean()),
                          float(contrast), float(sur[blob].mean())))
        gt = [l.strip().split(",") for l in open(os.path.join(folder, "labels", os.path.basename(t)[:-4] + ".csv")).readlines()[1:] if l.strip()]
        tiles.append(dict(name=os.path.basename(t)[:-4], base=base, cands=cands,
                          gt=[(float(a), float(b), c) for a, b, c in gt]))
    return folder, tiles

def predict(tile, p):
    extra = [(x, y, "white") for x, y, a, b, c, s in tile["cands"]
             if a >= p["A_MIN"] and b >= p["B_MIN"] and c >= p["C_MIN"] and s >= p["S_MIN"]]
    return tile["base"] + extra

def score(tiles, p, cls="any"):
    nr = npd = nh = 0
    for t in tiles:
        g = [q[:2] for q in t["gt"] if cls == "any" or q[2] == cls]
        pr = [q[:2] for q in (predict(t, p) if p else t["base"]) if cls == "any" or q[2] == cls]
        nr += len(g); npd += len(pr)
        if g and pr:
            D = np.linalg.norm(np.array(g)[:, None] - np.array(pr)[None], axis=2); r, c = linear_sum_assignment(D); nh += int((D[r, c] <= 30).sum())
    R = nh / max(nr, 1); P = nh / max(npd, 1)
    return R, P, (2 * P * R / (P + R) if P + R else 0)

print("Preparing TUNING day", TUNE); fold_tune, tune = prepare(TUNE)
print("Preparing TEST day", TEST); fold_test, test = prepare(TEST)
best = None
for vals in itertools.product(*GRID.values()):
    p = dict(zip(GRID, vals)); f = score(tune, p)[2]
    if best is None or f > best[0]:
        best = (f, p)
p = best[1]
print("\nChosen on %s (tuning day): %s" % (TUNE, p))
for name, tiles in (("TUNING " + TUNE, tune), ("TEST   " + TEST, test)):
    for cls in ("white", "pink", "any"):
        b = score(tiles, None, cls); r = score(tiles, p, cls)
        print("%s %-5s  before: R %3.0f%% P %3.0f%% F1 %.2f   ->  with rescue: R %3.0f%% P %3.0f%% F1 %.2f"
              % (name, cls, 100*b[0], 100*b[1], b[2], 100*r[0], 100*r[1], r[2]))
for folder, tiles in ((fold_tune, tune), (fold_test, test)):
    out = os.path.join(folder, "pred_rescue"); os.makedirs(out, exist_ok=True)
    for t in tiles:
        with open(os.path.join(out, t["name"] + ".csv"), "w") as fh:
            fh.write("x,y,class\n")
            for x, y, c in predict(t, p):
                fh.write("%.1f,%.1f,%s\n" % (x, y, c))
print("Saved pred_rescue/ for both days (score with 08_evaluate.py for 95% intervals)")
