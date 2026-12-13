#!/usr/bin/env python3
#===================================================
# 07b_run_yolo_on_tiles.py  (Algorithm 2: Adhikari/Petti et al. 2025 YOLOv8m on the test tiles)
#
#   RUN:  .venv/bin/python scripts/07b_run_yolo_on_tiles.py 8.25.25
#
#   Their model has ONE class ("flower") and was trained on white (unpollinated)
#   flowers, so every detection is stored as "white". conf >= 0.25 is kept; the
#   evaluation applies their 0.5 cut-off (and also reports 0.25).
#   Writes results/test_set/<date>/pred_yolo/<tile>.csv  (x, y, class, conf)
#===================================================
import os, sys, glob
import cv2
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
folder = os.path.join(RESULTS, "test_set", date)
out = os.path.join(folder, "pred_yolo"); os.makedirs(out, exist_ok=True)
model = YOLO(YOLO_WEIGHTS)
for t in sorted(glob.glob(os.path.join(folder, "tile_*.png"))):
    r = model.predict(cv2.imread(t), imgsz=YOLO_IMGSZ, conf=YOLO_LOW_CONF, verbose=False)[0]
    b = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
    with open(os.path.join(out, os.path.basename(t)[:-4] + ".csv"), "w") as fh:
        fh.write("x,y,class,conf\n")
        for (x1, y1, x2, y2), s in zip(b, c):
            fh.write("%.1f,%.1f,white,%.3f\n" % ((x1 + x2) / 2, (y1 + y2) / 2, s))
    print(os.path.basename(t), int((c >= YOLO_MIN_CONF).sum()), "flowers (conf>=0.5)")
print("Saved to", out)
