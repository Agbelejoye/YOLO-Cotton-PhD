#!/usr/bin/env python3
#===================================================
# 09_fit_model.py  -  step 2 of the FULL model: which candidates are real flowers, how many were never seen,
#                     white and pink counts.     (v2, 14 Dec 2026; v1 = .09_fit_model_v1.py.bak)
#
#   RUN:  /usr/bin/python3 new_algorithm/code/09_fit_model.py
#
#   Model for a candidate c (08_candidates.py) seen at least once, with the photos k that cover it:
#     real  (share pi):   found in photo k with p1_k = logistic(a1 + b1 * baseline_k);  each box: score bin x class ~ f1
#     false (share 1-pi): found in photo k with p0_k = logistic(a0 + b0 * baseline_k);  each box ~ f0
#     the score patterns f1, f0 are kept SEPARATELY for the tile's own photo and for the other photos
#     (false boxes are much more common, and score higher, in the other photos).
#   Conditional (Huggins) likelihood, fitted by EM; count N_hat = sum_c P(real | c) / P(seen | real)  (Horvitz-Thompson).
#   Colour: score-weighted vote of each candidate's boxes -> white / pink counts.
#
#   Two runs:
#     I   UNSUPERVISED: no labels at all.
#     II  ANCHORED: a few hand-checked candidates (labels) fix what "real" and "false" look like (theorem T2c).
#         Until the R5 marking exists, the hand marks of 1/4 of the tiles stand in for it; the count is checked
#         on the other 3/4 (4 folds, every tile counted once per fold it is unlabelled).
#   A 3-group version (easy real / hard real / false) was tried and is NOT identifiable without labels:
#   hard real flowers and false boxes are both mostly seen once (estimates of thousands). Kept out on purpose.
#   Writes new_algorithm/results/full_model/counts.txt
#===================================================
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize

WORK = "/Users/mac/Documents/Cotton-PhD-Work"
OUT = os.path.join(WORK, "new_algorithm", "results", "full_model")
CUT = {"white": 0.4, "pink": 0.6}
EDGES = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01])
NB = 44                                              # 11 score bins x 2 classes x (own photo, other photo)
lg = lambda x: 1 / (1 + np.exp(-x))

c = pd.read_csv(os.path.join(OUT, "candidates.csv"))
c["cid"] = c.tileset + "_" + c.tile.astype(str) + "_" + c.cand.astype(str)
c["z"] = c.baseline_px / 1000.0
c["bin"] = np.where(c.detected == 1, np.searchsorted(EDGES, c.conf.fillna(0), side="right") - 1
                    + 11 * (c["class"] == "pink") + 22 * (c.photo != "SELF"), -1)

def pack(df):
    g = list(df.groupby("cid", sort=True)); Kmax = max(len(G) for _, G in g); n = len(g)
    Z = np.zeros((n, Kmax)); Y = np.zeros((n, Kmax)); Mk = np.zeros((n, Kmax)); B = -np.ones((n, Kmax), int); info = []
    for i, (cid, G) in enumerate(g):
        k = len(G); Z[i, :k] = G.z; Y[i, :k] = G.detected; Mk[i, :k] = 1; B[i, :k] = G.bin
        d = G[G.detected == 1]; s = d[d.photo == "SELF"]
        info.append((G.tileset.iloc[0] + "_" + str(G.tile.iloc[0]), G.tileset.iloc[0],
                     (d.conf * (d["class"] == "white")).sum() / d.conf.sum(),
                     int(((d["class"] == "white") & (d.conf >= 0.4) | (d["class"] == "pink") & (d.conf >= 0.6)).any()),
                     int(len(s) > 0 and s.conf.values[0] >= CUT[s["class"].values[0]]),
                     int(pd.notna(G.mark.iloc[0]))))
    return Z, Y, Mk, B, pd.DataFrame(info, columns=["tile", "tileset", "white_frac", "above_cut", "self_above_cut", "marked"])

def comp_ll(th, Z, Y, Mk):
    p = np.clip(lg(th[0] + th[1] * Z), 1e-6, 1 - 1e-6)
    ll = (Mk * (Y * np.log(p) + (1 - Y) * np.log(1 - p))).sum(1)
    Ps = 1 - np.prod(np.where(Mk > 0, 1 - p, 1.0), axis=1)
    return ll - np.log(np.clip(Ps, 1e-12, 1)), Ps

def em(Z, Y, Mk, B, lab=None, iters=80):
    # lab: None, or array with -1 unknown, 1 real, 0 false (labelled rows are held fixed)
    n = len(Z); det = B >= 0
    lab = np.full(n, -1) if lab is None else lab
    w = np.where(Y.sum(1) >= 2, 0.8, 0.3); w = np.where(lab >= 0, lab, w)
    th1, th0 = np.array([1.0, -0.5]), np.array([-2.5, 0.0])
    for it in range(iters):
        th1 = minimize(lambda t: -(w * comp_ll(t, Z, Y, Mk)[0]).sum(), th1, method="BFGS").x
        th0 = minimize(lambda t: -((1 - w) * comp_ll(t, Z, Y, Mk)[0]).sum(), th0, method="BFGS").x
        hist = lambda v: np.bincount(B[det], weights=np.repeat(v, B.shape[1]).reshape(B.shape)[det], minlength=NB) + 0.5
        f1 = hist(w); f1 /= f1.sum(); f0 = hist(1 - w); f0 /= f0.sum()
        pi = np.clip(w[lab < 0].mean() if (lab < 0).any() else w.mean(), 1e-4, 1 - 1e-4)
        l1, P1 = comp_ll(th1, Z, Y, Mk); l0, _ = comp_ll(th0, Z, Y, Mk)
        a = np.log(pi) + l1 + np.where(det, np.log(f1[np.maximum(B, 0)]), 0).sum(1)
        b = np.log(1 - pi) + l0 + np.where(det, np.log(f0[np.maximum(B, 0)]), 0).sum(1)
        w_new = np.where(lab >= 0, lab, 1 / (1 + np.exp(np.clip(b - a, -50, 50))))
        if np.max(np.abs(w_new - w)) < 1e-5: w = w_new; break
        w = w_new
    return w, P1, th1, th0

truth = {}
for ts in ["new_8.25.25", "new_8.22.25", "new_8.19.25", "8.25.25", "8.22.25"]:
    for t, im in pd.read_csv(os.path.join(WORK, "results/test_set", ts, "tiles.csv"))[["tile", "image"]].values:
        L = pd.read_csv(os.path.join(WORK, "results/test_set/%s/labels/tile_%02d_%s.csv" % (ts, t, im[:-4])))
        truth["%s_%d" % (ts, t)] = (len(L), int((L["class"] == "white").sum()))

lines = []
def say(s=""): print(s); lines.append(s)
say("FULL MODEL v2  -  09_fit_model.py, 14 Dec 2026. Truth = hand marks of the tile's own photo (NOT used in run I).")
say("A = YOLO2 one photo at cut-offs, B = all photos with duplicates removed (Xu/Schulte style), C = ours.")
for group, sets in [("UNSEEN tiles", ["new_8.25.25", "new_8.22.25", "new_8.19.25"]), ("OLD (training) tiles", ["8.25.25", "8.22.25"])]:
    Z, Y, Mk, B, info = pack(c[c.tileset.isin(sets)])
    tiles = info.tile.values; ut = np.unique(tiles)
    say(""); say("=== %s: %d tiles, %d candidates" % (group, len(ut), len(info)))
    # run I: unsupervised
    w, P1, th1, th0 = em(Z, Y, Mk, B)
    N = w / P1
    say("I  UNSUPERVISED  real p = logistic(%.2f %+.2f*baseline), false p = logistic(%.2f %+.2f*baseline)" % (*th1, *th0))
    say("   %-12s %6s %6s %6s %8s" % ("day", "truth", "A", "B", "C ours"))
    for ts in sets + ["all"]:
        s = np.ones(len(info), bool) if ts == "all" else (info.tileset == ts).values
        T = sum(truth[t][0] for t in set(tiles[s]))
        say("   %-12s %6d %6d %6d %8.1f" % (ts, T, info.self_above_cut[s].sum(), info.above_cut[s].sum(), N[s].sum()))
    say("   mean P(real): marked candidates %.2f, unmarked %.2f" % (w[info.marked == 1].mean(), w[info.marked == 0].mean()))
    # run II: anchored by labels on 1/4 of the tiles
    rng = np.random.default_rng(3); order = ut.copy(); rng.shuffle(order)
    rows = []
    for f in range(4):
        isl = np.isin(tiles, order[f::4]); lab = np.where(isl, info.marked.values, -1)
        w, P1, _, _ = em(Z, Y, Mk, B, lab=lab); N = w / P1
        for t in set(tiles[~isl]):
            s = tiles == t
            rows.append((t, f, N[s].sum(), (N[s] * info.white_frac.values[s]).sum(), info.self_above_cut.values[s].sum(),
                         (info.self_above_cut.values[s] * (info.white_frac.values[s] >= 0.5)).sum(), *truth[t]))
    r = pd.DataFrame(rows, columns=["tile", "fold", "ours", "ours_w", "A", "A_w", "T", "T_w"])
    r["day"] = r.tile.str.rsplit("_", n=1).str[0]
    say("II ANCHORED (labels on 1/4 of tiles, counted on the other 3/4; averaged over folds)")
    say("   %-12s %6s %6s %8s   | white: %5s %5s %7s" % ("day", "truth", "A", "C ours", "truth", "A", "C ours"))
    for d, G in list(r.groupby("day")) + [("all", r)]:
        k = 3.0
        say("   %-12s %6.0f %6.0f %8.1f   |        %5.0f %5.0f %7.1f" % (d, G["T"].sum() / k, G.A.sum() / k, G.ours.sum() / k, G.T_w.sum() / k, G.A_w.sum() / k, G.ours_w.sum() / k))
    say("   per-tile mean absolute error: ours %.2f, A (YOLO2 one photo) %.2f" % ((r.ours - r["T"]).abs().mean(), (r.A - r["T"]).abs().mean()))
say("")
say("Reading: B (all photos, duplicates removed) counts 3x too many: every extra photo adds its own false boxes.")
say("Ours removes that, and the anchor (a few hand-checked candidates) is what makes real vs false identifiable (T2c).")
say("Not yet better than YOLO2 per tile: next = better matching across photos, false-box rate per photo, R5 labels.")
open(os.path.join(OUT, "counts.txt"), "w").write("\n".join(lines) + "\n")
