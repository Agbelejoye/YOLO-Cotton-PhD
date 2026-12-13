#!/usr/bin/env python3
#===================================================
# 24_dryad_why.py  (WHY does our algorithm score low on the authors' flowers? Real limit, or a flaw in the test?)
#
#   RUN:  /usr/bin/python3 scripts/24_dryad_why.py
#
#   A. Funnel: of their labelled flowers, how many survive each stage (as-is model)?
#      Shows whether the classifier misses them, or the cleanup removes them.
#   B. Pixel test: on photos it did not train on, how well can a colour classifier separate flower
#      pixels from everything else (ROC AUC)? If colour cannot separate them, no tuning will help.
#   C. Best case for our algorithm: retrain on the SAME session (train on half the photos, test on the
#      other half, both ways round), CONF + white limit chosen on the training half.
#        same-session        : our 6 colour features
#        same-session+contrast: + how much brighter the pixel is than its surroundings (a possible upgrade)
#      and camera-matched: train on active_1-4 (P-camera) or active_6-9 (DJI), test on that camera's sessions.
#   White points here are cleaner than in script 21: only the brightest 30% of the box centre.
#   A hit = within 1.2 x the session's median box; ours scored on WHITE only (their labels are white only).
#   Writes results/dryad/why_scores.csv
#===================================================
import os, sys, glob, re, itertools
import numpy as np
import cv2
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "dryad")
OURS_PX = float(open(os.path.join(OUT, "flower_size.txt")).read().split()[0])
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, class_color_means
from filters import clean_mask, is_pink_blob
import warnings; warnings.filterwarnings("ignore")
SESS = DRYAD_TEST + DRYAD_VAL
GRID = list(itertools.product([0.5, 0.7, 0.9], [0.5, 1.0]))
P_CAM, DJI_CAM = ["active_1", "active_2", "active_3", "active_4"], ["active_6", "active_7", "active_8", "active_9"]
CAMERA = {"2018-08-22": P_CAM, "2018-09-21": P_CAM, "2016-08-26": P_CAM, "active_5": DJI_CAM}
BASE_X, BASE_Y = load_training_classes(TRAIN_CSV, None); BASE_MEANS = class_color_means(TRAIN_CSV, None); BASE_RGB = BASE_X[:, :3].astype(float)
rng = np.random.default_rng(2026)

def labelled(s):
    return [(os.path.join(DRYAD, s, "images", os.path.basename(l)[:-4] + ".JPG"), l) for l in sorted(glob.glob(os.path.join(DRYAD, s, "labels", "*.txt")))
            if os.path.exists(os.path.join(DRYAD, s, "images", os.path.basename(l)[:-4] + ".JPG"))]

def parent(p):
    return re.sub(r"^p\d+_", "", os.path.splitext(os.path.basename(p))[0])

def rgb(im):
    return cv2.cvtColor(cv2.imread(im), cv2.COLOR_BGR2RGB).astype(np.int32)

def boxes(l, H, W):
    return [(float(r.split()[1])*W, float(r.split()[2])*H, float(r.split()[3])*W, float(r.split()[4])*H) for r in open(l) if r.strip()]

def feats(D, contrast):
    R, G, B = [D[..., i].astype(np.float32) for i in range(3)]
    f = [R, G, B, R-G, R-B, G-B]
    if contrast:
        br = (R+G+B)/3; f.append(br - cv2.blur(br, (61, 61)))
    return np.stack(f, -1)

SIDE = {s: float(np.median([np.sqrt(b[2]*b[3]) for im, l in labelled(s) for b in boxes(l, *cv2.imread(im).shape[:2])])) for s in SESS}

def clean(FL, D, MEANS, k, wm=1.0, stages=False):
    return clean_mask(FL, OPEN_KSIZE, max(1, int(MIN_FLOWER_AREA*k*k*wm)), PCA_THRESH, ASPECT_THRESH, data=D, means=MEANS, pink_dist=PINK_DIST,
                      white_min=max(1, int(WHITE_MIN*k*k*wm)), white_bright=WHITE_BRIGHT, white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM,
                      pink_surround=PINK_SURROUND, green_dilate=max(1, int(GREEN_DILATE*k)), green_min_int=GREEN_MIN_INT,
                      fp_white_surround=FP_WHITE_SURROUND, fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG,
                      small_pink_area=max(1, int(SMALL_PINK_AREA*k*k)), brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN, return_stages=stages)

def centres(m):
    n, L, S, C = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    return C[1:], L, S

def hits(g, p, rad):
    if not len(g) or not len(p):
        return 0
    D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); a, c = linear_sum_assignment(D); return int((D[a, c] <= rad).sum())

#--- A. funnel with our model as-is ---
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(BASE_X.astype(float), BASE_Y)
def predict_maps(model, D, contrast=False):
    F = feats(D, contrast).reshape(-1, 7 if contrast else 6)
    P = model.predict_proba(F); cl = P.argmax(1); H, W = D.shape[:2]
    return cl.reshape(H, W), (P[:, 3] + P[:, 4]).reshape(H, W)

def funnel_job(im, l, k, rad):
    D = rgb(im); H, W = D.shape[:2]; g = [b[:2] for b in boxes(l, H, W)]
    CM, FP = predict_maps(base, D); any_flower = (CM == 3) | (CM == 4); gate = any_flower & (FP >= CONF_THRESH)
    st = clean(gate, D, BASE_MEANS, k, stages=True); out = []
    for m in (any_flower, gate, st["1_raw"], st["3_opened"], st["4_conncomp"], st["5_shape"], st["6_fp"]):
        c, _, _ = centres(m); out.append((len(g), len(c), hits(g, [tuple(q) for q in c], rad)))
    return out
print("A. Of their labelled flowers, % still found after each stage (our model as-is)")
print("%-12s %7s | %10s %10s %10s %10s %10s %10s %10s" % ("session", "flowers", "class", "+0.6 rule", "plant", "opening", "size+col", "shape", "final"))
for s in SESS:
    k = SIDE[s] / OURS_PX; R = Parallel(n_jobs=6)(delayed(funnel_job)(im, l, k, 1.2*SIDE[s]) for im, l in labelled(s))
    T = np.array(R, float).sum(0); print("%-12s %7d | %s" % (s, T[0, 0], " ".join("%9.0f%%" % (100*t[2]/max(t[0], 1)) for t in T)), flush=True)

#--- points ---
def points(pairs, seed, per_box=20, per_patch=60):
    r = np.random.default_rng(seed); Wh, Bg = [], []
    for im, l in pairs:
        D = rgb(im); H, W = D.shape[:2]; out = np.ones((H, W), bool); idx = np.arange(H*W).reshape(H, W); F = feats(D, True)
        for cx, cy, bw, bh in boxes(l, H, W):
            out[max(int(cy-bh/2)-6, 0):int(cy+bh/2)+7, max(int(cx-bw/2)-6, 0):int(cx+bw/2)+7] = False
            q = F[max(int(cy-bh/4), 0):int(cy+bh/4)+1, max(int(cx-bw/4), 0):int(cx+bw/4)+1].reshape(-1, 7)
            if len(q):
                b = q[:, :3].mean(1); q = q[b >= np.percentile(b, 70)]; Wh.append(q[r.integers(0, len(q), min(per_box, len(q)))])
        ys, xs = np.where(out & ((D[..., 0] - D[..., 1]) <= 25))             # pink-looking pixels are left out: not labelled
        if len(ys):
            i = r.integers(0, len(ys), min(per_patch, len(ys))); Bg.append(F[ys[i], xs[i]])
            br = F[ys, xs, :3].mean(1); j = np.argsort(br)[-max(per_patch//2, 1):]; Bg.append(F[ys[j], xs[j]])   # bright background = the hard part
    return np.vstack(Wh), np.vstack(Bg)

def fit(Wh, Bg, contrast, seed):
    """5 classes as usual: white from boxes; background named soil/leaves/shadow by our model; pink = our points"""
    r = np.random.default_rng(seed); c = base.predict_proba(Bg[:, :6])[:, :3].argmax(1); n = 6 + int(contrast)
    Pk = np.column_stack([BASE_RGB[BASE_Y == 3], BASE_RGB[BASE_Y == 3][:, 0]-BASE_RGB[BASE_Y == 3][:, 1], BASE_RGB[BASE_Y == 3][:, 0]-BASE_RGB[BASE_Y == 3][:, 2], BASE_RGB[BASE_Y == 3][:, 1]-BASE_RGB[BASE_Y == 3][:, 2], np.full((BASE_Y == 3).sum(), 30.)])
    X, y = [Wh[r.integers(0, len(Wh), min(1000, len(Wh)))]], [None]; y[0] = np.full(len(X[0]), 4)
    for k in range(3):
        q = Bg[c == k]
        if len(q):
            q = q[r.integers(0, len(q), min(1000, len(q)))]; X.append(q); y.append(np.full(len(q), k))
    m_ = max(len(a) for a in X); pk = Pk[np.arange(m_) % len(Pk)]; X.append(pk); y.append(np.full(len(pk), 3))
    X = np.vstack(X); y = np.concatenate(y); model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[:, :n], y)
    return model, np.array([X[y == q, :3].mean(0) for q in range(5)])

def det_job(im, l, model, MEANS, k, contrast, grid, rad):
    D = rgb(im); H, W = D.shape[:2]; g = [b[:2] for b in boxes(l, H, W)]; CM, FP = predict_maps(model, D, contrast); res = {}
    for conf, wm in grid:
        fm = clean(((CM == 3) | (CM == 4)) & (FP >= conf), D, MEANS, k, wm); c, L, S = centres(fm); p = []
        for i, q in enumerate(c, start=1):
            x, y, w, h = S[i, :4]
            if not is_pink_blob(D[y:y+h, x:x+w][L[y:y+h, x:x+w] == i], MEANS):
                p.append(tuple(q))
        res[(conf, wm)] = (len(g), len(p), hits(g, p, rad))
    return res

def run(pairs, s, model, MEANS, contrast, grid):
    return Parallel(n_jobs=6)(delayed(det_job)(im, l, model, MEANS, SIDE[s]/OURS_PX, contrast, grid, 1.2*SIDE[s]) for im, l in pairs)

def f1(rows, cfg):
    T = np.array([r[cfg] for r in rows], float).sum(0); R = T[2]/max(T[0], 1); P = T[2]/max(T[1], 1)
    return R, P, (2*P*R/(P+R) if P+R else 0)

#--- B + C ---
lines = ["session,variant,auc,recall,precision,F1,conf,white_limit"]
print("\nB + C. Held-out photos only (white flowers). AUC = can colour separate flower pixels from the rest (1.0 = perfectly)")
print("%-12s %-24s %5s | %4s %4s %5s | chosen" % ("session", "variant", "AUC", "R", "P", "F1"))
for s in SESS:
    ph = sorted(set(parent(l) for im, l in labelled(s))); A, B = ph[::2], ph[1::2]
    for contrast in (False, True):
        tot = []; aucs = []; chosen = []
        for tr, te, seed in ((A, B, 1), (B, A, 2)):
            ptr = [q for q in labelled(s) if parent(q[1]) in tr]; pte = [q for q in labelled(s) if parent(q[1]) in te]
            Wh, Bg = points([q for q in ptr if os.path.getsize(q[1]) > 0], seed, per_patch=40); m, M = fit(Wh, Bg, contrast, seed)
            rtr = run(ptr, s, m, M, contrast, GRID); cfg = max(GRID, key=lambda c: f1(rtr, c)[2]); chosen.append(cfg)
            tot += [{"x": r[cfg]} for r in run(pte, s, m, M, contrast, [cfg])]
            W2, B2 = points([q for q in pte if os.path.getsize(q[1]) > 0], seed+10, per_patch=40); n = 6 + int(contrast)
            pw = m.predict_proba(np.vstack([W2, B2])[:, :n]); aucs.append(roc_auc_score(np.r_[np.ones(len(W2)), np.zeros(len(B2))], pw[:, 4]))
        R, P, F = f1(tot, "x"); name = "same-session" + ("+contrast" if contrast else "")
        print("%-12s %-24s %5.3f | %3.0f%% %3.0f%% %5.2f | %s" % (s, name, np.mean(aucs), 100*R, 100*P, F, chosen), flush=True)
        lines.append("%s,%s,%.3f,%.3f,%.3f,%.3f,%s,%s" % (s, name, np.mean(aucs), R, P, F, chosen[0][0], chosen[0][1]))
for cam, name in ((P_CAM, "P-camera"), (DJI_CAM, "DJI")):
    pairs = []
    for t in cam:
        q = [p for p in labelled(t) if os.path.getsize(p[1]) > 0]; pairs += [q[i] for i in np.random.default_rng(2026).choice(len(q), min(50, len(q)), replace=False)]
    Wh, Bg = points(pairs, 5); ss = [s for s in SESS if CAMERA[s] is cam]
    for contrast in (False, True):
        m, M = fit(Wh, Bg, contrast, 5); val = "2016-08-26" if cam is P_CAM else "active_5"
        rv = run(labelled(val), val, m, M, contrast, GRID); cfg = max(GRID, key=lambda c: f1(rv, c)[2])
        for s in ss:
            r = run(labelled(s), s, m, M, contrast, [cfg]); R, P, F = f1(r, cfg); nm = "%s%s" % (name, "+contrast" if contrast else "")
            print("%-12s %-24s %5s | %3.0f%% %3.0f%% %5.2f | %s%s" % (s, nm, "", 100*R, 100*P, F, cfg, " (chosen on this session)" if s == val else ""), flush=True)
            lines.append("%s,%s,,%.3f,%.3f,%.3f,%s,%s" % (s, nm, R, P, F, cfg[0], cfg[1]))
open(os.path.join(OUT, "why_scores.csv"), "w").write("\n".join(lines) + "\n")
print("Saved why_scores.csv")
