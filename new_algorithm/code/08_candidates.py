#!/usr/bin/env python3
#===================================================
# 08_candidates.py  -  step 1 of the FULL model: group ALL YOLO2 boxes across photos into candidate flowers,
#                      WITHOUT the hand marks (the marks are only attached at the end, for checking)
#
#   RUN:  /usr/bin/python3 new_algorithm/code/08_candidates.py
#
#   For each marked tile (the counting region = the 900 x 600 tile) and its registered photos:
#     1. parallax k* per photo WITHOUT marks: the k in [0, 0.12] that lines up the most of the tile's OWN boxes
#        (conf >= 0.25) with boxes of that photo (conf >= 0.25); fewer than 2 -> median k* of the tile set
#     2. candidates = every box of the own photo (conf >= 0.05); then photos in order of camera distance (near first):
#        each box is matched one-to-one (Hungarian) to a candidate whose predicted spot p + k* b is inside the gate
#        (along b: max(20, 0.015|b|) px, across: 20 px); an unmatched box starts a NEW candidate at q - k* b
#     3. coverage: photo k can see candidate p if p + k* b is inside the 900 x 600 view and p maps inside photo k
#   Only candidates inside the tile are kept. Each candidate gets its capture history: for each photo that covers it,
#   detected 0/1, the box score and class.
#   For CHECKING only: the nearest hand mark within 20 px of the candidate (in the own photo frame) is recorded.
#   Writes new_algorithm/results/full_model/candidates.csv, kstar_nomarks.csv
#===================================================
import os, csv
import numpy as np
from scipy.optimize import linear_sum_assignment

WORK = "/Users/mac/Documents/Cotton-PhD-Work"
NA = os.path.join(WORK, "new_algorithm", "results")
OUT = os.path.join(NA, "full_model"); os.makedirs(OUT, exist_ok=True)
W, H, TW, TH = 8192, 6144, 900, 600
PERP, KGRID = 20.0, np.arange(0, 0.1201, 0.0025)

DET = {}
for r in csv.DictReader(open(os.path.join(NA, "yolo2_views", "detections.csv"))):
    DET.setdefault((r["tileset"], r["tile"], r["photo"]), []).append((float(r["x"]), float(r["y"]), r["class"], float(r["conf"])))
VIEWS = {}
for r in csv.DictReader(open(os.path.join(NA, "views.csv"))):
    if r["status"] == "ok": VIEWS.setdefault((r["tileset"], r["tile"]), []).append(r)

def geometry(v, x0, y0):
    Ht = np.array(list(map(float, v["H_tile_to_other"].split()))).reshape(3, 3)
    c = np.linalg.inv(Ht) @ [W / 2, H / 2, 1]
    return Ht, np.array([W / 2 - x0, H / 2 - y0]) - c[:2] / c[2]

def fit_k(P, Q, b):
    if len(P) == 0 or len(Q) == 0: return None, 0
    score = [sum(np.min(np.hypot(*(Q - p - k * b).T)) < PERP for p in P) for k in KGRID]
    i = int(np.argmax(score)); return float(KGRID[i]), int(score[i])

# pass 1: k* per view from the tile's own boxes (no marks)
TILES = []
for ts in ["8.25.25", "new_8.25.25", "8.22.25", "new_8.22.25", "new_8.19.25"]:
    for tr in csv.DictReader(open(os.path.join(WORK, "results", "test_set", ts, "tiles.csv"))):
        if (ts, tr["tile"], "SELF") in DET or (ts, tr["tile"]) in VIEWS:
            if os.path.isdir(os.path.join(NA, "views", ts, "tile_%02d_%s" % (int(tr["tile"]), tr["image"][:-4]))):
                TILES.append((ts, tr))
K = {}
for ts, tr in TILES:
    t, x0, y0 = tr["tile"], int(tr["x0"]), int(tr["y0"])
    P = np.array([[d[0], d[1]] for d in DET.get((ts, t, "SELF"), []) if d[3] >= 0.25]).reshape(-1, 2)
    for v in VIEWS.get((ts, t), []):
        Ht, b = geometry(v, x0, y0)
        Q = np.array([[d[0], d[1]] for d in DET.get((ts, t, v["other_photo"]), []) if d[3] >= 0.25]).reshape(-1, 2)
        K[(ts, t, v["other_photo"])] = fit_k(P, Q, b)
pooled = {}
for ts in set(k[0] for k in K):
    g = [k for key, (k, n) in K.items() if key[0] == ts and k is not None and n >= 2]
    pooled[ts] = float(np.median(g)) if g else 0.05
with open(os.path.join(OUT, "kstar_nomarks.csv"), "w") as fh:
    fh.write("tileset,tile,photo,k_fit,boxes_lined_up,k_used\n")
    for (ts, t, ph), (k, n) in sorted(K.items()):
        fh.write("%s,%s,%s,%s,%d,%.4f\n" % (ts, t, ph, "" if k is None else "%.4f" % k, n, k if (k is not None and n >= 2) else pooled[ts]))

# pass 2: candidates
fh = open(os.path.join(OUT, "candidates.csv"), "w")
fh.write("tileset,tile,cand,x,y,photo,baseline_px,covered,detected,conf,class,mark,mark_class\n")
for ts, tr in TILES:
    t, x0, y0 = tr["tile"], int(tr["x0"]), int(tr["y0"])
    name = "tile_%02d_%s" % (int(t), tr["image"][:-4])
    marks = list(csv.DictReader(open(os.path.join(WORK, "results", "test_set", ts, "labels", name + ".csv"))))
    M = np.array([[float(m["x"]), float(m["y"])] for m in marks]).reshape(-1, 2)
    photos = [("SELF", None, np.zeros(2), 0.0)]
    for v in VIEWS.get((ts, t), []):
        Ht, b = geometry(v, x0, y0); kf, n = K[(ts, t, v["other_photo"])]
        photos.append((v["other_photo"], Ht, b, kf if (kf is not None and n >= 2) else pooled[ts]))
    photos = photos[:1] + sorted(photos[1:], key=lambda x: np.linalg.norm(x[2]))
    pos, obs = [], []                      # candidate positions (tile frame); obs[c] = {photo: (conf, class)}
    for ph, Ht, b, k in photos:
        D = DET.get((ts, t, ph), [])
        L = float(np.linalg.norm(b)); u = b / L if L > 0 else np.array([1.0, 0.0]); up = np.array([-u[1], u[0]])
        tol = max(PERP, 0.015 * L)
        used = set()
        if pos and D:
            Pc = np.array(pos) + k * b
            Q = np.array([[d[0], d[1]] for d in D])
            rel = Q[:, None, :] - Pc[None, :, :]
            cost = np.hypot((rel @ u) / tol, (rel @ up) / PERP)
            big = cost >= 1.0; cost[big] = 1e6
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if not big[i, j]: obs[j][ph] = (D[i][3], D[i][2]); used.add(i)
        for i, d in enumerate(D):
            if i not in used:
                pos.append([d[0] - k * b[0], d[1] - k * b[1]]); obs.append({ph: (d[3], d[2])})
    for c, (p, o) in enumerate(zip(pos, obs)):
        if not (0 <= p[0] < TW and 0 <= p[1] < TH): continue
        mk, mc = "", ""
        if len(M):
            dd = np.hypot(*(M - p).T); j = int(np.argmin(dd))
            if dd[j] < 20: mk, mc = j + 1, marks[j]["class"]
        for ph, Ht, b, k in photos:
            q = np.array(p) + k * b
            cov = 0 <= q[0] < TW and 0 <= q[1] < TH
            if Ht is not None and cov:
                g = Ht @ [p[0], p[1], 1]; g = g[:2] / g[2]
                cov = 20 <= g[0] < W - 20 and 20 <= g[1] < H - 20
            if not cov: continue
            cf, cl = o.get(ph, ("", ""))
            fh.write("%s,%s,%d,%.1f,%.1f,%s,%.0f,1,%d,%s,%s,%s,%s\n" % (ts, t, c, p[0], p[1], ph, np.linalg.norm(b), int(ph in o), cf, cl, mk, mc))
fh.close()
print("pooled k* (no marks):", {k: round(v, 4) for k, v in pooled.items()})
