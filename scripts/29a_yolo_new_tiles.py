#!/usr/bin/env python3
#===================================================
# 29a_yolo_new_tiles.py  (YOLO on the NEW validation tiles, for 29b_score_frozen.py)
#
#   RUN:  .venv/bin/python scripts/29a_yolo_new_tiles.py
#   Same weights and the same way of running as 25b_yolo_low_conf.py, sizes 512 and 1376 only
#   (the two sizes in FROZEN_SETTINGS.txt). Keeps boxes down to conf 0.01; 29b applies the frozen cut-offs.
#   Writes results/test_set/new_<date>/yolo_<size>/<tile>.csv (x, y, class, conf)
#===================================================
import os, sys, glob, time
import numpy as np
import cv2
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

model = YOLO(YOLO_WEIGHTS)
for date in ("8.19.25", "8.22.25", "8.25.25"):
    folder = os.path.join(RESULTS, "test_set", "new_" + date)
    tiles = sorted(glob.glob(os.path.join(folder, "tile_*.png")))
    for size in (512, 1376):
        out = os.path.join(folder, "yolo_%d" % size); os.makedirs(out, exist_ok=True)
        t0 = time.time()
        for t in tiles:
            r = model.predict(cv2.imread(t), imgsz=size, conf=0.01, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
            with open(os.path.join(out, os.path.basename(t)[:-4] + ".csv"), "w") as fh:
                fh.write("x,y,class,conf\n")
                for (x1, y1, x2, y2), q in zip(b, c):
                    fh.write("%.1f,%.1f,white,%.3f\n" % ((x1 + x2) / 2, (y1 + y2) / 2, q))
        print("new_" + date, size, "done in %.0f s" % (time.time() - t0), flush=True)
