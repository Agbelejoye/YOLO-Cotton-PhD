#!/usr/bin/env python3
#===================================================
# 10_T3_numbers.py  -  the quantities in theorem T3 (matching error bound), measured on our data
#
#   RUN:  /usr/bin/python3 new_algorithm/code/10_T3_numbers.py
#
#   A flower at p (tile) is predicted in photo k at p + k* b_k; its box lands at p + k* b_k + e, e ~ N(0, Sigma),
#   Sigma = sd sigma_a along b (flower heights differ) and sigma_p across b.
#   1. sigma_a, sigma_p: from the boxes matched to hand marks (05_match_flowers.py), robust (MAD) estimates
#   2. mu: false boxes per px^2 in another photo (boxes not given to any mark, conf >= 0.05 and >= cut-off)
#   3. delta_ij: distance between neighbouring marked flowers in Sigma units (per photo, since b turns)
#   T3 bound per (flower, photo):  eps <= exp(-tau^2/2) + 1/2 sum_j exp(-delta_ij^2/8) + mu * pi * tau^2 * sigma_a * sigma_p
#   best gate: tau*^2 = 2 ln(1 / (2 pi mu sigma_a sigma_p))
#   Writes new_algorithm/results/T3_numbers.txt
#===================================================
import os, csv
import numpy as np
import pandas as pd

WORK = "/Users/mac/Documents/Cotton-PhD-Work"
NA = os.path.join(WORK, "new_algorithm", "results")
W, H = 8192, 6144
cap = pd.read_csv(os.path.join(NA, "yolo2_views", "captures.csv"))
det = pd.read_csv(os.path.join(NA, "yolo2_views", "detections.csv"))
unm = pd.read_csv(os.path.join(NA, "yolo2_views", "unmatched.csv"))
views = pd.read_csv(os.path.join(NA, "views.csv")); views = views[views.status == "ok"].set_index(["tileset", "tile", "other_photo"])
tiles = {}
for ts in cap.tileset.unique():
    for r in csv.DictReader(open(os.path.join(WORK, "results/test_set", ts, "tiles.csv"))): tiles[(ts, int(r["tile"]))] = (int(r["x0"]), int(r["y0"]))

def bvec(ts, t, ph):
    v = views.loc[(ts, t, ph)]; Ht = np.array(list(map(float, v.H_tile_to_other.split()))).reshape(3, 3)
    x0, y0 = tiles[(ts, t)]; c = np.linalg.inv(Ht) @ [W / 2, H / 2, 1]
    return np.array([W / 2 - x0, H / 2 - y0]) - c[:2] / c[2]

# 1. residuals of matched boxes, split along / across b
f = cap[(cap.status == "found") & (cap.photo != "SELF")]
ra, rp = [], []
for (ts, t, ph), G in f.groupby(["tileset", "tile", "photo"]):
    b = bvec(ts, t, ph); L = np.linalg.norm(b); u = b / L; up = np.array([-u[1], u[0]])
    D = det[(det.tileset == ts) & (det.tile == t) & (det.photo == ph)]
    Q = D[["x", "y"]].values
    for _, m in G.iterrows():
        pred = np.array([m.x, m.y]) + m.k_used * b
        j = np.argmin(np.abs(np.hypot(*(Q - pred).T) - m.det_dist_px))      # the matched box (same distance)
        e = Q[j] - pred; ra.append(e @ u); rp.append(e @ up)
ra, rp = np.array(ra), np.array(rp)
sa, sp = 1.4826 * np.median(np.abs(ra - np.median(ra))), 1.4826 * np.median(np.abs(rp - np.median(rp)))

# 2. false-box density in other photos
nv = cap[cap.photo != "SELF"].groupby(["tileset", "tile", "photo"]).ngroups
u_all = unm[unm.photo != "SELF"]
mu_all = len(u_all) / (nv * 900 * 600); mu_cut = u_all.pass_cutoff.sum() / (nv * 900 * 600)

# 3. neighbour separations in Sigma units, per (flower, photo)
Sinv = lambda u, up: np.outer(u, u) / sa ** 2 + np.outer(up, up) / sp ** 2
swap = []
for (ts, t, ph), G in cap[(cap.photo != "SELF") & (cap.status != "out")].groupby(["tileset", "tile", "photo"]):
    P = G[["x", "y"]].values
    if len(P) < 2: swap += [0.0] * len(P); continue
    b = bvec(ts, t, ph); u = b / np.linalg.norm(b); up = np.array([-u[1], u[0]]); Si = Sinv(u, up)
    for i in range(len(P)):
        d = P - P[i]; dl = np.sqrt(np.einsum("ij,jk,ik->i", d, Si, d)); dl = dl[np.arange(len(P)) != i]
        swap.append(0.5 * np.exp(-dl ** 2 / 8).sum())
swap = np.array(swap)
lines = ["Theorem T3 quantities on our data (10_T3_numbers.py)",
         "matched boxes used: %d" % len(ra),
         "sigma_a (along the camera line, robust) = %.1f px   sigma_p (across) = %.1f px   (median along %.1f, across %.1f)" % (sa, sp, np.median(ra), np.median(rp)),
         "false boxes per other photo: %.2f at conf>=0.05, %.2f above cut-off  ->  mu = %.2e / %.2e per px^2" % (mu_all * 540000, mu_cut * 540000, mu_all, mu_cut)]
for name, mu in [("all boxes (conf >= 0.05)", mu_all), ("boxes above cut-off", mu_cut)]:
    t2 = 2 * np.log(1 / (2 * np.pi * mu * sa * sp)); tau = np.sqrt(max(t2, 1.0))
    out = np.exp(-tau ** 2 / 2); fal = mu * np.pi * tau ** 2 * sa * sp
    eps = out + swap + fal
    lines += ["", "-- %s: best gate tau* = %.2f sigma  (ellipse %.0f x %.0f px)" % (name, tau, 2 * tau * sa, 2 * tau * sp),
              "   P(outside gate) %.3f + P(false box in gate) %.3f + P(confused with a neighbour): median %.2e, 90%% %.2e, max %.2e"
              % (out, fal, np.median(swap), np.percentile(swap, 90), swap.max()),
              "   bound on matching error per (flower, photo): median %.3f, 90%% %.3f;  share of pairs with bound < 0.10: %.0f%%"
              % (np.median(eps), np.percentile(eps, 90), 100 * (eps < 0.10).mean())]
lines += ["", "Reading: neighbour confusion is negligible (flowers are far apart). The error is set by the false boxes",
          "in the gate and by boxes landing outside it -> the scores (f1/f0) and a tighter sigma_a are what matter."]
open(os.path.join(NA, "T3_numbers.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
