#!/usr/bin/env python3
#===================================================
# 25b_yolo_low_conf.py  (YOLO gets the same flexibility: every image size down to confidence 0.01)
#
#   RUN:  .venv/bin/python scripts/25b_yolo_low_conf.py
#   Same weights, same tiles as 13_yolo_their_settings.py, but keeps boxes down to conf 0.01.
#   Writes results/tuning/yolo/<date>/<size>/<tile>.csv (x, y, class, conf). Finished sizes are skipped.
#===================================================
import os, sys, glob, time
import numpy as np
import cv2
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
SIZES = ["448", "512", "640", "736", "928", "1152", "1376", "gsd"]
THEIR_GSD, GSD_PER_M = 0.23, 0.0211
model = YOLO(YOLO_WEIGHTS)
for date in ("8.22.25", "8.25.25"):
    folder = os.path.join(RESULTS, "test_set", date)
    alt = {l.split(",")[0].zfill(2): float(l.split(",")[8]) for l in open(os.path.join(folder, "tiles.csv")).readlines()[1:]}
    tiles = sorted(glob.glob(os.path.join(folder, "tile_*.png")))
    for size in SIZES:
        out = os.path.join(RESULTS, "tuning", "yolo", date, size); os.makedirs(out, exist_ok=True)
        if len(glob.glob(os.path.join(out, "*.csv"))) == len(tiles):
            continue
        t0 = time.time()
        for t in tiles:
            img = cv2.imread(t); s = 1.0
            if size == "gsd":
                s = GSD_PER_M * alt[os.path.basename(t)[5:7]] / THEIR_GSD
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            sz = max(img.shape[:2]) if size == "gsd" else int(size)
            r = model.predict(img, imgsz=int(np.ceil(sz / 32) * 32), conf=0.01, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy() / s; c = r.boxes.conf.cpu().numpy()
            with open(os.path.join(out, os.path.basename(t)[:-4] + ".csv"), "w") as fh:
                fh.write("x,y,class,conf\n")
                for (x1, y1, x2, y2), q in zip(b, c):
                    fh.write("%.1f,%.1f,white,%.3f\n" % ((x1 + x2) / 2, (y1 + y2) / 2, q))
        print(date, size, "done in %.0f s" % (time.time() - t0), flush=True)
