#!/usr/bin/env python3
#===================================================
# 21_dryad_retrain_ours.py  (A FAIR test of OUR algorithm on the authors' flowers)
#
#   RUN:  /usr/bin/python3 scripts/21_dryad_retrain_ours.py        then   .venv/bin/python scripts/22_dryad_final_scores.py
#
#   YOLO was trained on their data; our colour points have never seen it. So the same algorithm
#   (5-class logistic regression + the same cleanup) is given four levels of help:
#     L0 as-is    : our 361 points, unchanged. How well does it TRANSFER?
#     L1 gain     : L0 + each session's colours scaled so its leaves match ours. Needs no marking at all.
#     L2 calibrate: our points + 100 points per class from 2 photos of that session
#                   (what we already do for a new day). Those 2 photos are left out of scoring for ALL methods.
#     L3 retrain  : points taken from THEIR training sessions only (same sessions as YOLO's aerial training),
#                   no points from validation or test.
#   Points come from their boxes automatically:
#     white = bright pixels in the middle of a box; soil/leaves/shadow = pixels outside all boxes, named by
#     our model, half random + half "hard" (pixels our model wrongly called flower); pink-looking pixels
#     outside boxes are skipped (their labels do not mark pink). Pink = our own 60 points (they have none).
#   Settings: L0, L1 keep our settings. L2, L3 choose CONF and the white size limit on their VALIDATION
#   sessions only, then use them unchanged on the 2018 TEST sessions.
#   Size limits are scaled by (session's flower box / our flower box), the stand-in for GSD (see 15a).
#   Writes results/dryad/<session>/pred_L0..L3/<image>.csv, results/dryad/calib_parents.txt, chosen_settings.txt
#===================================================
import os, sys, glob, re, itertools
import numpy as np
import cv2
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "dryad")
OURS_PX = float(open(os.path.join(OUT, "flower_size.txt")).read().split()[0])
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, logistic_regression_multiclass, class_map, flower_prob_map, class_color_means, make_features
from filters import clean_mask, is_pink_blob, vegetation
import warnings; warnings.filterwarnings("ignore")
TRAIN = ["active_1", "active_2", "active_3", "active_4", "active_6", "active_7", "active_8", "active_9"]
SESS = DRYAD_TEST + DRYAD_VAL
GRID = list(itertools.product([0.5, 0.6, 0.7, 0.8], [0.5, 1.0]))       # (CONF, white-limit multiplier)
BEST0 = (CONF_THRESH, 1.0)
rng = np.random.default_rng(2026)

def labelled(s):
    return [(os.path.join(DRYAD, s, "images", os.path.basename(l)[:-4] + ".JPG"), l) for l in sorted(glob.glob(os.path.join(DRYAD, s, "labels", "*.txt")))
            if os.path.exists(os.path.join(DRYAD, s, "images", os.path.basename(l)[:-4] + ".JPG"))]

def parent(p):
    return re.sub(r"^p\d+_", "", os.path.splitext(os.path.basename(p))[0])

def read_rgb(im):
    return cv2.cvtColor(cv2.imread(im), cv2.COLOR_BGR2RGB).astype(np.int32)

def boxes(l, H, W):
    return [(float(r.split()[1])*W, float(r.split()[2])*H, float(r.split()[3])*W, float(r.split()[4])*H) for r in open(l) if r.strip()]

BASE_X, BASE_Y = load_training_classes(TRAIN_CSV, None); BASE_MEANS = class_color_means(TRAIN_CSV, None)
BASE_RGB = BASE_X[:, :3]
base = logistic_regression_multiclass(BASE_X, BASE_Y)

def points(pairs, n_white, n_bg, per_patch=60):
    """white + background pixels from boxes, as described above -> RGB array, class array"""
    W_, B_ = [], []
    for im, l in pairs:
        D = read_rgb(im); H, W = D.shape[:2]; b = boxes(l, H, W); out = np.ones((H, W), bool)
        for cx, cy, bw, bh in b:
            x0, x1, y0, y1 = int(cx-bw/2)-6, int(cx+bw/2)+7, int(cy-bh/2)-6, int(cy+bh/2)+7
            out[max(y0, 0):y1, max(x0, 0):x1] = False
            x0, x1, y0, y1 = int(cx-bw/4), int(cx+bw/4)+1, int(cy-bh/4), int(cy+bh/4)+1
            p = D[max(y0, 0):y1, max(x0, 0):x1].reshape(-1, 3)
            if len(p):
                p = p[p.mean(1) >= np.median(p.mean(1))]; W_.append(p[rng.integers(0, len(p), min(30, len(p)))])
        CM = class_map(D, base); FP = flower_prob_map(D, base)
        pinkish = (D[..., 0] - D[..., 1]) > 25
        hard = out & ((CM == 3) | (CM == 4)) & (FP >= 0.6) & ~pinkish
        easy = out & ~pinkish
        for m in (hard, easy):
            ys, xs = np.where(m)
            if len(ys):
                i = rng.integers(0, len(ys), min(per_patch, len(ys))); B_.append(D[ys[i], xs[i]])
    W_ = np.vstack(W_); B_ = np.vstack(B_)
    P = base.predict_proba(make_features(B_[:, 0], B_[:, 1], B_[:, 2]).astype(float))[:, :3]     # name it soil / leaves / shadow
    c = P.argmax(1); rgb = [W_[rng.integers(0, len(W_), min(n_white, len(W_)))]]; y = [np.full(len(rgb[0]), 4)]
    for k in range(3):
        q = B_[c == k]
        if len(q):
            q = q[rng.integers(0, len(q), min(n_bg, len(q)))]; rgb.append(q); y.append(np.full(len(q), k))
    return np.vstack(rgb), np.concatenate(y)

def build(rgb, y, keep_base=False):
    pk = BASE_RGB[BASE_Y == 3]
    if keep_base:
        rgb = np.vstack([BASE_RGB, rgb]); y = np.concatenate([BASE_Y, y])
    else:
        n = int(max((y == k).sum() for k in (0, 1, 2, 4))); pk = pk[np.arange(n) % len(pk)]      # repeat, so pink is not swamped
        rgb = np.vstack([rgb, pk]); y = np.concatenate([y, np.full(len(pk), 3)])
    X = make_features(rgb[:, 0], rgb[:, 1], rgb[:, 2]).astype(float)
    return logistic_regression_multiclass(X, y.astype(int)), np.array([rgb[y == c].mean(0) for c in range(5)])

def detect(D, model, MEANS, k, grid):
    """the same pipeline; returns {(conf, wmult): [(x, y, class), ...]}"""
    CM = class_map(D, model); FP = flower_prob_map(D, model); res = {}
    for conf, wm in grid:
        FL = ((CM == 3) | (CM == 4)) & (FP >= conf)
        fm = clean_mask(FL, OPEN_KSIZE, max(1, int(MIN_FLOWER_AREA*k*k*wm)), PCA_THRESH, ASPECT_THRESH, data=D, means=MEANS, pink_dist=PINK_DIST,
                        white_min=max(1, int(WHITE_MIN*k*k*wm)), white_bright=WHITE_BRIGHT, white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM,
                        pink_surround=PINK_SURROUND, green_dilate=max(1, int(GREEN_DILATE*k)), green_min_int=GREEN_MIN_INT,
                        fp_white_surround=FP_WHITE_SURROUND, fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG,
                        small_pink_area=max(1, int(SMALL_PINK_AREA*k*k)), brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN)
        n, L, S, C = cv2.connectedComponentsWithStats(fm.astype(np.uint8), 8); det = []
        for i in range(1, n):
            x, y, w, h = S[i, :4]
            det.append((C[i][0], C[i][1], "pink" if is_pink_blob(D[y:y+h, x:x+w][L[y:y+h, x:x+w] == i], MEANS) else "white"))
        res[(conf, wm)] = det
    return res

def job(im, model, MEANS, k, grid, gain):
    D = read_rgb(im)
    if gain is not None:
        D = np.clip(D * gain, 0, 255).astype(np.int32)
    return detect(D, model, MEANS, k, grid)

def run_all(session, pairs, model, MEANS, grid, gain=None):
    side = [np.sqrt(b[2]*b[3]) for im, l in labelled(session) for b in boxes(l, *cv2.imread(im).shape[:2])]
    k = float(np.median(side)) / OURS_PX
    return Parallel(n_jobs=4)(delayed(job)(im, model, MEANS, k, grid, gain) for im, l in pairs), k

def save(session, name, pairs, results, cfg):
    out = os.path.join(OUT, session, "pred_" + name); os.makedirs(out, exist_ok=True)
    for (im, l), r in zip(pairs, results):
        with open(os.path.join(out, os.path.basename(l)[:-4] + ".csv"), "w") as fh:
            fh.write("x,y,class\n")
            for x, y, c in r[cfg]:
                fh.write("%.1f,%.1f,%s\n" % (x, y, c))

def tune(val_runs):
    """best (conf, wmult) by white F1 over the validation sessions"""
    def score(cfg):
        nr = np_ = nh = 0
        for pairs, results, rad in val_runs:
            for (im, l), r in zip(pairs, results):
                H, W = cv2.imread(im).shape[:2]; g = [q[:2] for q in boxes(l, H, W)]; p = [q[:2] for q in r[cfg] if q[2] == "white"]
                nr += len(g); np_ += len(p)
                if g and p:
                    D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); a, c = linear_sum_assignment(D); nh += int((D[a, c] <= rad).sum())
        R = nh / max(nr, 1); P = nh / max(np_, 1)
        return 2*P*R/(P+R) if P+R else 0
    return max(GRID, key=score)

def radius(s):
    return 1.2 * float(np.median([np.sqrt(b[2]*b[3]) for im, l in labelled(s) for b in boxes(l, *cv2.imread(im).shape[:2])]))

#--- the 2 calibration photos of each session (left out of scoring for all methods) ---
CAL = {}
for s in SESS:
    ps = sorted(set(parent(l) for im, l in labelled(s))); CAL[s] = list(np.random.default_rng(2026).choice(ps, 2, replace=False))
open(os.path.join(OUT, "calib_parents.txt"), "w").write("".join("%s %s\n" % (s, p) for s in SESS for p in CAL[s]))
def scored(s):
    return [q for q in labelled(s) if parent(q[1]) not in CAL[s]]

log = open(os.path.join(OUT, "chosen_settings.txt"), "w")

#--- L0, L1 ---
for s in SESS:
    r, k = run_all(s, labelled(s), base, BASE_MEANS, [BEST0]); save(s, "L0", labelled(s), r, BEST0); print(s, "L0 k=%.2f" % k, flush=True)
TARGET = []
for d in ("8.25.25", "8.22.25"):
    for t in glob.glob(os.path.join(RESULTS, "test_set", d, "tile_*.png"))[:10]:
        D = cv2.cvtColor(cv2.imread(t), cv2.COLOR_BGR2RGB).astype(np.int32); TARGET.append(D[vegetation(D, VEG_EXG) > 0])
TARGET = np.median(np.vstack(TARGET), axis=0)
for s in SESS:
    v = []
    for im, l in labelled(s)[::8]:
        D = read_rgb(im); v.append(D[vegetation(D, VEG_EXG) > 0])
    gain = TARGET / np.maximum(np.median(np.vstack(v), axis=0), 1)
    r, k = run_all(s, labelled(s), base, BASE_MEANS, [BEST0], gain); save(s, "L1", labelled(s), r, BEST0); print(s, "L1 gain", np.round(gain, 2), flush=True)
    log.write("L1 %s gain %s\n" % (s, np.round(gain, 3)))

#--- L3: retrain on their training sessions only ---
pairs = []
for t in TRAIN:
    q = [p for p in labelled(t) if os.path.getsize(p[1]) > 0]
    pairs += [q[i] for i in np.random.default_rng(2026).choice(len(q), min(40, len(q)), replace=False)]
rgb, y = points(pairs, 1000, 1000)
print("L3 points per class:", np.bincount(y.astype(int), minlength=5), flush=True)
m3, M3 = build(rgb, y); log.write("L3 points %s\nL3 class colours %s\n" % (np.bincount(y.astype(int), minlength=5), np.round(M3).astype(int).tolist()))
val = [(scored(s), run_all(s, scored(s), m3, M3, GRID)[0], radius(s)) for s in DRYAD_VAL]
c3 = tune(val); print("L3 chosen on validation (conf, white-limit x):", c3, flush=True); log.write("L3 chosen %s\n" % (c3,))
for s in SESS:
    r, k = run_all(s, labelled(s), m3, M3, [c3]); save(s, "L3", labelled(s), r, c3)

#--- L2: calibrate on 2 photos per session (each session gets its own model) ---
def l2_model(s):
    q = [p for p in labelled(s) if parent(p[1]) in CAL[s]]
    rgb, y = points(q, 100, 100, per_patch=30); return build(rgb, y, keep_base=True)
models = {s: l2_model(s) for s in SESS}
val = [(scored(s), run_all(s, scored(s), models[s][0], models[s][1], GRID)[0], radius(s)) for s in DRYAD_VAL]
c2 = tune(val); print("L2 chosen on validation (conf, white-limit x):", c2, flush=True); log.write("L2 chosen %s\n" % (c2,))
for s in SESS:
    r, k = run_all(s, labelled(s), models[s][0], models[s][1], [c2]); save(s, "L2", labelled(s), r, c2)
log.close()
print("Saved; now run: .venv/bin/python scripts/22_dryad_final_scores.py")
