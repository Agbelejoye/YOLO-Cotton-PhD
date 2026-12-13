#!/usr/bin/env python3
#===================================================
# 20_dryad_look.py  (Look at the authors' labels BEFORE judging anything on them)
#
#   RUN:  .venv/bin/python scripts/20_dryad_look.py
#
#   1. What colour are the flowers they labelled?  Mean colour of the middle of every box, split with
#      our own pink test (red well above green): are pink flowers labelled, or only white?
#   2. Do their validation/test sessions share parent photos with training?  (p0_DJI_0226 and
#      p5_DJI_0226 are two patches of the same photo)
#   3. A picture per session: their boxes on sample images -> results/dryad/inspect/
#===================================================
import os, sys, glob, re
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "dryad", "inspect"); os.makedirs(OUT, exist_ok=True)
SESS = ["2016-08-26", "2018-08-22", "2018-09-21", "active_1", "active_4", "active_5", "active_9"]
TRAIN = ["active_1", "active_2", "active_3", "active_4", "active_6", "active_7", "active_8", "active_9"]
rng = np.random.default_rng(2026)

def parent(n):
    return re.sub(r"^p\d+_", "", os.path.splitext(n)[0])

print("%-11s %6s %6s | colour of box centres: mean RGB       | pinkish  yellowish-white  dark" % ("session", "images", "boxes"))
for s in SESS:
    ls = sorted(glob.glob(os.path.join(DRYAD, s, "labels", "*.txt"))); C = []; shown = []
    for l in ls:
        im = os.path.join(DRYAD, s, "images", os.path.basename(l)[:-4] + ".JPG")
        rows = [r.split() for r in open(l) if r.strip()]
        if not rows or not os.path.exists(im):
            continue
        I = cv2.imread(im); H, W = I.shape[:2]
        for _, x, y, w, h in [r[:5] for r in rows]:
            cx, cy, bw, bh = float(x)*W, float(y)*H, float(w)*W, float(h)*H
            x0, x1, y0, y1 = int(cx-bw/4), int(cx+bw/4)+1, int(cy-bh/4), int(cy+bh/4)+1
            p = I[max(y0,0):y1, max(x0,0):x1, ::-1].reshape(-1, 3).astype(float)
            if len(p):
                C.append(np.median(p, axis=0))
        shown.append((im, rows))
    C = np.array(C); red = C[:, 0] - C[:, 1]
    print("%-11s %6d %6d | %-34s | %5.1f%%  %5.1f%%  %5.1f%%" % (s, len(ls), len(C), np.round(C.mean(0)).astype(int), 100*np.mean(red > 25), 100*np.mean((red <= 25) & (C.mean(1) >= 120)), 100*np.mean((red <= 25) & (C.mean(1) < 120))))
    #--- picture: 6 images with most boxes, boxes in cyan ---
    shown.sort(key=lambda q: -len(q[1])); tiles = []
    for im, rows in shown[:6]:
        I = cv2.imread(im); H, W = I.shape[:2]
        for _, x, y, w, h in [r[:5] for r in rows]:
            cx, cy, bw, bh = float(x)*W, float(y)*H, float(w)*W, float(h)*H
            cv2.rectangle(I, (int(cx-bw/2)-3, int(cy-bh/2)-3), (int(cx+bw/2)+3, int(cy+bh/2)+3), (255, 255, 0), 1)
        tiles.append(cv2.resize(I, (640, 480), interpolation=cv2.INTER_AREA))
    while len(tiles) < 6:
        tiles.append(np.zeros((480, 640, 3), np.uint8))
    cv2.imwrite(os.path.join(OUT, s + ".jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 85])

train = set(parent(f) for t in TRAIN for f in os.listdir(os.path.join(DRYAD, t, "labels")))
print("\nParent photos shared with the TRAINING sessions:")
for s in ["2016-08-26", "2018-08-22", "2018-09-21", "active_5"]:
    p = set(parent(f) for f in os.listdir(os.path.join(DRYAD, s, "labels")))
    print("  %-11s %4d parent photos, %4d also in training" % (s, len(p), len(p & train)))
    print("     patches per photo: %.1f" % (len(os.listdir(os.path.join(DRYAD, s, "labels"))) / max(len(p), 1)))
