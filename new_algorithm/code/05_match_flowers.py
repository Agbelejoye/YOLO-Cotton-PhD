#!/usr/bin/env python3
#===================================================
# 05_match_flowers.py  -  step R4b: match every hand-marked flower to YOLO2 detections in every photo that shows it
#                         -> capture histories (which photos found which real flower) + the false-detection pool
#
#   RUN:  /usr/bin/python3 new_algorithm/code/05_match_flowers.py
#
#   Geometry (parallax). The views are lined up on the GROUND plane (homography of 03). A flower at height h above
#   that plane, seen from altitude A, lands at  p + k * b  in the view, where
#        p = its mark in the tile, k = h / (A - h), b = c_S - c_N  (tile pixels),
#        c_S = centre of photo S (the tile's photo), c_N = centre of photo N mapped into the tile frame.
#   So the shift is along the line joining the two cameras ("epipolar line"); only its length k depends on height.
#   Data check (14 Dec): k of boxes near marks peaks at 0.055-0.065 (h ~ 0.55 m above the fitted plane), 0.015 on 19 Aug.
#
#   Per view: k* = the k in [0, 0.12] that lines up the most marks with a box of conf >= 0.25 (within 20 px);
#             if fewer than 2 marks line up, k* = median k* of that tile set (pooled).
#   Match:    box d is a candidate for mark p if, measured along b, |(d - p).u / |b| - k*| * |b| < max(20, 0.015 |b|)
#             and across b, |(d - p).u_perp| < 20 px.  One box per mark, closest (scaled) first.
#   A mark is "out" of photo N if p (on the ground) maps outside photo N (20 px border).
#   Writes  new_algorithm/results/yolo2_views/captures.csv   one row per marked flower x photo (SELF + views)
#           new_algorithm/results/yolo2_views/unmatched.csv  boxes given to no marked flower
#           new_algorithm/results/yolo2_views/kstar.csv      k* per view
#===================================================
import os, csv, json
import numpy as np

WORK = "/Users/mac/Documents/Cotton-PhD-Work"
NA = os.path.join(WORK, "new_algorithm", "results")
OUT = os.path.join(NA, "yolo2_views")
F = json.load(open(os.path.join(WORK, "results", "yolo2", "colab", "YOLO2_FROZEN.json")))
CUT = {"white": F["cut_white"], "pink": F["cut_pink"]}
W, H = 8192, 6144
PERP, KGRID = 20.0, np.arange(0, 0.1201, 0.0025)

DET = {}
for r in csv.DictReader(open(os.path.join(OUT, "detections.csv"))):
    DET.setdefault((r["tileset"], r["tile"], r["photo"]), []).append((float(r["x"]), float(r["y"]), r["class"], float(r["conf"])))
TILE = {}
for ts in ["8.25.25", "new_8.25.25", "8.22.25", "new_8.22.25", "new_8.19.25"]:
    for tr in csv.DictReader(open(os.path.join(WORK, "results", "test_set", ts, "tiles.csv"))):
        name = "tile_%02d_%s" % (int(tr["tile"]), tr["image"][:-4])
        marks = list(csv.DictReader(open(os.path.join(WORK, "results", "test_set", ts, "labels", name + ".csv"))))
        TILE[(ts, tr["tile"])] = (int(tr["x0"]), int(tr["y0"]), marks)
VIEWS = [r for r in csv.DictReader(open(os.path.join(NA, "views.csv"))) if r["status"] == "ok"]

def geometry(v):
    Ht = np.array(list(map(float, v["H_tile_to_other"].split()))).reshape(3, 3)
    x0, y0, _ = TILE[(v["tileset"], v["tile"])]
    c = np.linalg.inv(Ht) @ [W / 2, H / 2, 1]
    b = np.array([W / 2 - x0, H / 2 - y0]) - c[:2] / c[2]
    return Ht, b

def best_k(P, D, b):
    if len(P) == 0 or len(D) == 0: return None, 0
    Q = np.array([[d[0], d[1]] for d in D if d[3] >= 0.25]).reshape(-1, 2)
    if len(Q) == 0: return None, 0
    score = [sum(np.min(np.hypot(*(Q - p - k * b).T)) < PERP for p in P) for k in KGRID]
    i = int(np.argmax(score))
    return float(KGRID[i]), int(score[i])

# pass 1: k* per view
K = {}
for v in VIEWS:
    _, b = geometry(v)
    P = np.array([[float(m["x"]), float(m["y"])] for m in TILE[(v["tileset"], v["tile"])][2]]).reshape(-1, 2)
    K[(v["tileset"], v["tile"], v["other_photo"])] = best_k(P, DET.get((v["tileset"], v["tile"], v["other_photo"]), []), b) + (float(np.linalg.norm(b)),)
pooled = {}
for ts in set(k[0] for k in K):
    good = [x[0] for key, x in K.items() if key[0] == ts and x[0] is not None and x[1] >= 2]
    pooled[ts] = float(np.median(good)) if good else 0.05
with open(os.path.join(OUT, "kstar.csv"), "w") as fh:
    fh.write("tileset,tile,photo,baseline_px,k_fit,marks_lined_up,k_used\n")
    for (ts, t, ph), (k, n, L) in sorted(K.items()):
        fh.write("%s,%s,%s,%.0f,%s,%d,%.4f\n" % (ts, t, ph, L, "" if k is None else "%.4f" % k, n, k if (k is not None and n >= 2) else pooled[ts]))

# pass 2: match
cap = open(os.path.join(OUT, "captures.csv"), "w")
cap.write("tileset,tile,flower,x,y,class,photo,baseline_px,k_used,status,det_class,det_conf,det_dist_px,pass_cutoff\n")
unm = open(os.path.join(OUT, "unmatched.csv"), "w")
unm.write("tileset,tile,photo,x,y,class,conf,pass_cutoff\n")
views_of = {}
for v in VIEWS: views_of.setdefault((v["tileset"], v["tile"]), []).append(v)
for (ts, t), (x0, y0, marks) in TILE.items():
    if not any(f.startswith("tile_%02d_" % int(t)) for f in os.listdir(os.path.join(NA, "views", ts))): continue   # YOLO2 not run here
    P = np.array([[float(m["x"]), float(m["y"])] for m in marks]).reshape(-1, 2)
    for v in [None] + views_of.get((ts, t), []):
        ph = "SELF" if v is None else v["other_photo"]
        D = DET.get((ts, t, ph), [])
        if v is None: Ht, b, k = None, np.zeros(2), 0.0
        else:
            Ht, b = geometry(v); kf, n, _ = K[(ts, t, ph)]; k = kf if (kf is not None and n >= 2) else pooled[ts]
        L = float(np.linalg.norm(b)); u = b / L if L > 0 else np.array([1.0, 0.0]); up = np.array([-u[1], u[0]])
        along_tol = max(PERP, 0.015 * L)
        pairs, out = [], set()
        for i, p in enumerate(P):
            if Ht is not None:
                q = Ht @ [p[0], p[1], 1]; q = q[:2] / q[2]
                if not (20 <= q[0] < W - 20 and 20 <= q[1] < H - 20): out.add(i); continue
            for j, d in enumerate(D):
                rel = np.array([d[0], d[1]]) - p - k * b
                a, c = abs(rel @ u), abs(rel @ up)
                if a < along_tol and c < PERP: pairs.append((np.hypot(a / along_tol, c / PERP), float(np.hypot(*rel)), i, j))
        used_f, used_d, hit = set(), set(), {}
        for s, dist, i, j in sorted(pairs):
            if i in used_f or j in used_d: continue
            used_f.add(i); used_d.add(j); hit[i] = (j, dist)
        for i, m in enumerate(marks):
            row = [ts, t, i + 1, m["x"], m["y"], m["class"], ph, "%.0f" % L, "%.4f" % k]
            if i in out: row += ["out", "", "", "", ""]
            elif i in hit:
                j, dist = hit[i]; c, q = D[j][2], D[j][3]
                row += ["found", c, "%.4f" % q, "%.1f" % dist, int(q >= CUT[c])]
            else: row += ["missed", "", "", "", 0]
            cap.write(",".join(map(str, row)) + "\n")
        for j, d in enumerate(D):
            if j not in used_d: unm.write("%s,%s,%s,%.1f,%.1f,%s,%.4f,%d\n" % (ts, t, ph, d[0], d[1], d[2], d[3], int(d[3] >= CUT[d[2]])))
cap.close(); unm.close()
print("pooled k* per tile set:", {k: round(v, 4) for k, v in pooled.items()})
