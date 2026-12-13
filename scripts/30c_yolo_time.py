#!/usr/bin/env python3
#===================================================
# 30c_yolo_time.py  (YOLO time per day on ONE core, the same fair conditions as our classifiers)
#
#   RUN:  .venv/bin/python scripts/30c_yolo_time.py
#   Times every new tile at 512 and 1376. A full 8192 x 6144 image = 143 tile-size windows
#   (the same count used for the earlier runtime figures: 66 s at 512, 448 s at 1376).
#   Writes results/test_set/new_<date>/yolo_time.csv  (size, tiles, s_per_tile, s_per_full_image)
#===================================================
import os, sys, glob, time
import cv2
import torch
torch.set_num_threads(1)
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
WINDOWS = 143
model = YOLO(YOLO_WEIGHTS)
model.predict(cv2.imread(glob.glob(os.path.join(RESULTS, "test_set", "new_8.19.25", "tile_*.png"))[0]), imgsz=512, verbose=False)   # warm-up
for date in ("8.19.25", "8.22.25", "8.25.25"):
    folder = os.path.join(RESULTS, "test_set", "new_" + date)
    tiles = [cv2.imread(t) for t in sorted(glob.glob(os.path.join(folder, "tile_*.png")))]
    with open(os.path.join(folder, "yolo_time.csv"), "w") as fh:
        fh.write("size,tiles,s_per_tile,s_per_full_image\n")
        for size in (512, 1376):
            t0 = time.perf_counter()
            for img in tiles:
                model.predict(img, imgsz=size, conf=0.01, verbose=False)
            s = (time.perf_counter() - t0) / len(tiles)
            fh.write("%d,%d,%.3f,%.1f\n" % (size, len(tiles), s, s * WINDOWS))
            print(date, size, "%.3f s per tile, %.0f s per full image" % (s, s * WINDOWS), flush=True)
