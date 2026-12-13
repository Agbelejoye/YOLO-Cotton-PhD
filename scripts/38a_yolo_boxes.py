#!/usr/bin/env python3
#===================================================
# 38a_yolo_boxes.py  (YOLO boxes on WHOLE images, for 38_methods_visual.py)
#
#   RUN:  .venv/bin/python scripts/38a_yolo_boxes.py day_08-19 S1038807.JPG
#         (any day folder in Cotton-Flowers.PY/IMAGES/by_day and one or more of its images)
#   Same way of running as 23b_yolo_visual.py: 900 x 600 windows with 100 px overlap, size 512,
#   conf >= 0.10, repeats merged (NMS 0.5). Skips an image whose boxes are already saved.
#   Writes results/yolo_visual/<day>/yolo_<image>.csv  (x1,y1,x2,y2,conf; full-image pixels)
#===================================================
import os, sys, time
import numpy as np
import cv2
import torch, torchvision
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
IMAGE_DIR = os.path.join(OLD_PROJECT, "IMAGES/by_day")
TW, TH, STEP_X, STEP_Y = 900, 600, 800, 500
day, images = sys.argv[1], sys.argv[2:]
OUT = os.path.join(RESULTS, "yolo_visual", day); os.makedirs(OUT, exist_ok=True)
model = YOLO(YOLO_WEIGHTS)

for fn in images:
    path = os.path.join(OUT, "yolo_%s.csv" % os.path.splitext(fn)[0])
    if os.path.exists(path):
        print(fn, "already done:", path); continue
    t0 = time.perf_counter()
    bgr = cv2.imread(os.path.join(IMAGE_DIR, day, fn)); H, W = bgr.shape[:2]; B, C = [], []
    for y0 in list(range(0, H - TH, STEP_Y)) + [H - TH]:
        for x0 in list(range(0, W - TW, STEP_X)) + [W - TW]:
            r = model.predict(bgr[y0:y0 + TH, x0:x0 + TW], imgsz=BEST_YOLO_IMGSZ, conf=BEST_YOLO_CONF, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy()
            if len(b):
                b[:, [0, 2]] += x0; b[:, [1, 3]] += y0; B.append(b); C.append(r.boxes.conf.cpu().numpy())
    if B:
        B = np.concatenate(B); C = np.concatenate(C)
        k = torchvision.ops.nms(torch.tensor(B), torch.tensor(C), 0.5).numpy(); B, C = B[k], C[k]
    else:
        B, C = np.zeros((0, 4)), np.zeros(0)
    with open(path, "w") as fh:
        fh.write("x1,y1,x2,y2,conf\n")
        for (x1, y1, x2, y2), c in zip(B, C):
            fh.write("%.1f,%.1f,%.1f,%.1f,%.3f\n" % (x1, y1, x2, y2, c))
    print("%s: %d boxes (conf >= %.2f) in %.0f s -> %s" % (fn, len(B), BEST_YOLO_CONF, time.perf_counter() - t0, path))
