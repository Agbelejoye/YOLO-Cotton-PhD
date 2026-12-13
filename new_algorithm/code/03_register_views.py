#!/usr/bin/env python3
#===================================================
# 03_register_views.py  -  step R3: line up every OTHER photo that shows a marked tile with that tile
#
#   RUN:  /usr/bin/python3 new_algorithm/code/03_register_views.py            (all 5 tile sets)
#         /usr/bin/python3 new_algorithm/code/03_register_views.py 8.25.25 1  (one tile, for a test)
#
#   READ ONLY on the drive. For each marked tile (900 x 600 px of photo S) and each other photo N of the same
#   flight whose centre is close enough to show it (from GPS, as in 02_overlap_check.py):
#     1. coarse match: SIFT on both photos at 1/8 size (JPEG reduced decode) -> RANSAC homography
#     2. fine match:   SIFT on the tile (+250 px margin) and on the matching part of N at FULL size, GUIDED by
#                      the coarse homography (a match must land within 40 px of where step 1 predicts)
#                      -> RANSAC homography H (tile pixel -> pixel of N)
#     3. checks: number of inliers, how much of the tile N really shows, and the registration error
#        measured on HELD-OUT matches (fit on 70% of the matches, measure on the other 30%)
#     4. N is warped into the tile's own frame (900 x 600), so a flower at (x, y) in the tile is at (x, y)
#        in every view. These "views" are what YOLO2 will run on (04_yolo2_views.py).
#   NOTE (13 Dec eye check): the homography lines up the GROUND. Flowers are ~0.7-1 m higher, so in photos from
#   other passes they can still be off by tens of px (parallax along the drone's direction of travel).
#   The optical-flow version (views/.../flow/) fixes photos seconds apart but smears others -> do NOT treat
#   these images as exact; the flower-level matching (next script) searches along the parallax direction.
#   canopy_shift_dx/dy = median optical-flow shift of the canopy after the ground alignment (the parallax).
#   Writes  new_algorithm/results/views/<tileset>/<tile>/<photo>.jpg   (images: not committed to git)
#           new_algorithm/results/views.csv                             (one row per tile x photo)
#===================================================
import os, re, sys, csv, time
import numpy as np
import cv2
from PIL import Image

FIELD = "/Volumes/Seagate Portable Drive/Field 5"
WORK = "/Users/mac/Documents/Cotton-PhD-Work"
OUT = os.path.join(WORK, "new_algorithm", "results")
TILESETS = [("8.25.25", "8.25.25"), ("8.25.25", "new_8.25.25"), ("8.22.25", "8.22.25"), ("8.22.25", "new_8.22.25"), ("8.19.25", "new_8.19.25")]
MARGIN, MIN_INLIERS, MIN_INSIDE = 250, 40, 0.5
sift = cv2.SIFT_create(6000)
rng = np.random.default_rng(0)

def meta(path):
    x = Image.open(path).info.get("xmp", b"").decode("utf8", "ignore")
    g = lambda k: float(re.search(k + r'="([-\d.]+)"', x).group(1))
    t = re.search(r'xmp:CreateDate="([^"]+)"', x).group(1)
    return g("skydio:Latitude"), g("skydio:Longitude"), g("skydio:RelativeAltitude"), int(t[11:13]) * 3600 + int(t[14:16]) * 60 + int(t[17:19])

def match(gA, gB, ratio=0.75):
    kA, dA = sift.detectAndCompute(gA, None); kB, dB = sift.detectAndCompute(gB, None)
    if dA is None or dB is None or len(kA) < 10 or len(kB) < 10: return None, None
    good = [m for m, n in cv2.BFMatcher().knnMatch(dA, dB, k=2) if m.distance < ratio * n.distance]
    if len(good) < 10: return None, None
    return np.float32([kA[m.queryIdx].pt for m in good]), np.float32([kB[m.trainIdx].pt for m in good])

def canopy_mask(bgr):
    # green, sunlit canopy only: the flowers sit on top of the canopy, ~0.7-1 m above the soil. Soil and shadow
    # features would line up the GROUND instead, and from 10 m up that shifts flowers by up to ~100 px (parallax)
    b, g, r = [c.astype(np.int16) for c in cv2.split(bgr)]
    m = ((2 * g - r - b) > 20) & (g > 60)
    return cv2.dilate(m.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))

def guided_match(gA, gB, offA, offB, Hc, radius=40.0, mA=None, mB=None):
    # keep, for each point of A, the most similar point of B that lies within `radius` px of where the
    # coarse homography says it should be (vegetation repeats itself, so unguided matching is weak)
    kA, dA = sift.detectAndCompute(gA, mA); kB, dB = sift.detectAndCompute(gB, mB)
    if dA is None or dB is None or len(kA) < 10 or len(kB) < 10: return None, None
    PA = np.float32([k.pt for k in kA]) + offA; PB = np.float32([k.pt for k in kB]) + offB
    pred = cv2.perspectiveTransform(PA[None], Hc)[0]
    out_a, out_b = [], []
    for i, cand in enumerate(cv2.BFMatcher().knnMatch(dA, dB, k=15)):
        near = [m for m in cand if np.hypot(*(PB[m.trainIdx] - pred[i])) < radius]
        if len(near) >= 2 and near[0].distance > 0.85 * near[1].distance: continue
        if near: out_a.append(PA[i]); out_b.append(PB[near[0].trainIdx])
    if len(out_a) < 10: return None, None
    return np.float32(out_a), np.float32(out_b)

def heldout_error(pA, pB, thr):
    idx = rng.permutation(len(pA)); k = int(0.7 * len(pA)); fit, test = idx[:k], idx[k:]
    H, inl = cv2.findHomography(pA[fit], pB[fit], cv2.RANSAC, thr)
    if H is None: return np.nan
    e = np.linalg.norm(cv2.perspectiveTransform(pA[test][None], H)[0] - pB[test], axis=1)
    return float(np.median(e[e < 3 * thr])) if (e < 3 * thr).any() else np.nan

def register(S_full, S_small, tile, N_path):
    x0, y0, w, h = tile
    N_small = cv2.imread(N_path, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    pA, pB = match(S_small, N_small)
    if pA is None: return None
    Hc, inl = cv2.findHomography(pA, pB, cv2.RANSAC, 3.0)
    if Hc is None or inl is None or inl.sum() < 20: return None
    sc = np.diag([8.0, 8.0, 1.0]); Hc = sc @ Hc @ np.linalg.inv(sc)          # coarse homography at full size
    ax0, ay0 = max(0, x0 - MARGIN), max(0, y0 - MARGIN)
    A = S_full[ay0:y0 + h + MARGIN, ax0:x0 + w + MARGIN]
    corners = np.float32([[ax0, ay0], [ax0 + A.shape[1], ay0], [ax0 + A.shape[1], ay0 + A.shape[0]], [ax0, ay0 + A.shape[0]]])
    m = cv2.perspectiveTransform(corners[None], Hc)[0]
    N_full = cv2.imread(N_path)
    bx0, by0 = int(max(0, m[:, 0].min() - 200)), int(max(0, m[:, 1].min() - 200))
    bx1, by1 = int(min(N_full.shape[1], m[:, 0].max() + 200)), int(min(N_full.shape[0], m[:, 1].max() + 200))
    if bx1 - bx0 < 300 or by1 - by0 < 300: return None
    B = N_full[by0:by1, bx0:bx1]
    pA, pB = guided_match(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY),
                          np.float32([ax0, ay0]), np.float32([bx0, by0]), Hc)   # full-photo coordinates
    if pA is None: return None
    H, inl = cv2.findHomography(pA, pB, cv2.RANSAC, 5.0)
    if H is None or inl is None or inl.sum() < 4: return None
    inl = inl.ravel().astype(bool)
    err = np.linalg.norm(cv2.perspectiveTransform(pA[inl][None], H)[0] - pB[inl], axis=1)
    T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]]); Ht = H @ T          # tile pixel -> photo N pixel
    view = cv2.warpPerspective(N_full, Ht, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=0)
    inside = cv2.warpPerspective(np.full(N_full.shape[:2], 255, np.uint8), Ht, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
    # step 3b: the homography lines up the GROUND (soil + shadows give most matches); flowers sit ~0.7-1 m higher, so
    # they are still shifted by parallax. Dense optical flow (DIS) between the tile and the warped view moves every
    # small patch of canopy onto its place in the tile. flow[y, x] = where tile pixel (x, y) is found in the view.
    selfc = S_full[y0:y0 + h, x0:x0 + w]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST); dis.setFinestScale(1)
    dis.setPatchSize(16); dis.setPatchStride(4); dis.setGradientDescentIterations(25); dis.setVariationalRefinementIterations(5)
    dis.setVariationalRefinementAlpha(40.0)
    flow = dis.calc(cv2.cvtColor(selfc, cv2.COLOR_BGR2GRAY), cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), None)
    flow = cv2.GaussianBlur(flow, (0, 0), 6)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    view_h = view.copy()
    view = cv2.remap(view_h, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderValue=0)
    back = dis.calc(cv2.cvtColor(view_h, cv2.COLOR_BGR2GRAY), cv2.cvtColor(selfc, cv2.COLOR_BGR2GRAY), None)
    back = cv2.GaussianBlur(back, (0, 0), 6)
    bx = cv2.remap(back[..., 0], gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)
    by = cv2.remap(back[..., 1], gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)
    fb = np.hypot(flow[..., 0] + bx, flow[..., 1] + by)                     # forward-backward check (px)
    in_tile = (pA[inl][:, 0] >= x0) & (pA[inl][:, 0] < x0 + w) & (pA[inl][:, 1] >= y0) & (pA[inl][:, 1] < y0 + h)
    canopy = canopy_mask(selfc) > 0
    fl = flow[canopy] if canopy.sum() > 500 else flow.reshape(-1, 2)
    return dict(view=view_h, view_flow=view, flow_dx=float(np.median(fl[:, 0])), flow_dy=float(np.median(fl[:, 1])), flow=flow, fb=fb, H=Ht, flow_med=float(np.median(np.hypot(flow[..., 0], flow[..., 1]))), fb_med=float(np.median(fb)), inliers=int(inl.sum()), inliers_in_tile=int(in_tile.sum()), fit_err=float(np.median(err)),
                heldout_err=heldout_error(pA, pB, 5.0), inside=float((inside > 0).mean()))

only = sys.argv[1:]
rows, done = [], set()
VCSV = os.path.join(OUT, "views.csv")
if not only and os.path.exists(VCSV):                    # resume: keep tiles already finished
    for l in open(VCSV).read().splitlines()[1:]:
        x = l.split(","); rows.append(x); done.add((x[0], x[1]))
for date, ts in TILESETS:
    if only and only[0] != date: continue
    src = os.path.join(FIELD, date, "raw", "rgb")
    M = {}
    for f in sorted(os.listdir(src)):
        if f.lower().endswith(".jpg") and not f.startswith("."):
            try: M[f] = meta(os.path.join(src, f))
            except Exception: pass
    lat0 = np.median([v[0] for v in M.values()])
    E = {f: (v[1] * 111320.0 * np.cos(np.radians(lat0)), v[0] * 111320.0, v[2], v[3]) for f, v in M.items()}
    for r in csv.DictReader(open(os.path.join(WORK, "results", "test_set", ts, "tiles.csv"))):
        if only and len(only) > 1 and r["tile"] != only[1]: continue
        S = r["image"]
        if S not in E or (ts, r["tile"]) in done: continue
        tile = (int(r["x0"]), int(r["y0"]), int(r["width"]), int(r["height"]))
        e, n, _, t0 = E[S]
        nb = [f for f in E if f != S and np.hypot(E[f][0] - e, E[f][1] - n) < 0.864 * E[f][2]]
        S_full = cv2.imread(os.path.join(src, S)); S_small = cv2.imread(os.path.join(src, S), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        d = os.path.join(OUT, "views", ts, "tile_%02d_%s" % (int(r["tile"]), S[:-4])); os.makedirs(os.path.join(d, "flow"), exist_ok=True)
        cv2.imwrite(os.path.join(d, "SELF_" + S), S_full[tile[1]:tile[1] + tile[3], tile[0]:tile[0] + tile[2]])
        t1 = time.time(); ok = 0
        for f in sorted(nb, key=lambda f: np.hypot(E[f][0] - e, E[f][1] - n)):
            res = register(S_full, S_small, tile, os.path.join(src, f))
            gap = abs(E[f][3] - t0); dist = np.hypot(E[f][0] - e, E[f][1] - n)
            if res is None:
                rows.append([ts, r["tile"], S, f, gap, "%.2f" % dist, "failed", "", "", "", "", "", "", "", "", ""]); continue
            good = res["inliers_in_tile"] >= MIN_INLIERS and res["inside"] >= MIN_INSIDE
            if good:
                cv2.imwrite(os.path.join(d, f), res["view"]); ok += 1                  # ground-aligned (homography)
                cv2.imwrite(os.path.join(d, "flow", f), res["view_flow"])            # + optical-flow canopy correction
            rows.append([ts, r["tile"], S, f, gap, "%.2f" % dist, "ok" if good else "weak", res["inliers"], res["inliers_in_tile"],
                         "%.2f" % res["fit_err"], "%.2f" % res["heldout_err"], "%.3f" % res["inside"], "%.1f" % res["flow_dx"], "%.1f" % res["flow_dy"], "%.2f" % res["fb_med"], " ".join("%.6g" % v for v in res["H"].ravel())])
        print("%s tile %s (%s): %d of %d other photos registered, %.0f s" % (ts, r["tile"], S, ok, len(nb), time.time() - t1), flush=True)
        with open(os.path.join(OUT, "views.csv"), "w") as fh:            # rewritten after every tile (safe if stopped)
            fh.write("tileset,tile,image,other_photo,time_gap_s,centre_dist_m,status,inliers,inliers_in_tile,fit_err_px,heldout_err_px,frac_inside,canopy_shift_dx_px,canopy_shift_dy_px,flow_fb_err_px,H_tile_to_other\n")
            for x in rows: fh.write(",".join(map(str, x)) + "\n")
