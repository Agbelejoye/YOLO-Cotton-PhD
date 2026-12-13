#!/usr/bin/env python3
#===================================================
# 03_yolo_baseline.py  (Baseline 1: the Adhikari/Petti et al. 2025 YOLOv8m detector on OUR images)
#
#   RUN:  cd /Users/mac/Documents/Cotton-PhD-Work && .venv/bin/python scripts/03_yolo_baseline.py
#
#   1. Each 8192 x 6144 showcase image is cut into 1024 px tiles (128 px overlap),
#      because their model was trained on plot crops of ~430-1150 px.
#   2. Their YOLOv8m model finds flowers in every tile (imgsz 640, as in their code).
#   3. Boxes found twice in the tile overlaps are merged (non-max suppression).
#   4. Counts are compared, inside the SAME 2 validation windows per image, with
#      the manual counts and with our pipeline.
#   Writes into results/yolo_baseline/ :
#      detections_<image>.csv   every box (x1,y1,x2,y2,conf) in full-image pixels
#      window_<image>_<k>.png   the window with YOLO boxes (cyan = conf >= 0.5, grey = 0.25-0.5)
#      summary.csv              counts per image
#===================================================
import os, sys, time
import numpy as np
import cv2
import torch, torchvision
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

OUT = os.path.join(RESULTS, "yolo_baseline")
os.makedirs(OUT, exist_ok=True)

#--- vegetation + densest-window search: same rule as validation_table.py ---
def vegetation(DATA, veg_exg):
    R = DATA[..., 0]; G = DATA[..., 1]; B = DATA[..., 2]
    return ((G >= R) & (G > B) & ((2*G - R - B) > veg_exg)).astype(np.float32)

def densest_windows(DATA, n):
    cover = cv2.boxFilter(vegetation(DATA[::8, ::8], VEG_EXG), -1, (ZOOM_W // 8, ZOOM_H // 8))
    m = np.zeros_like(cover); m[ZOOM_H//16:-ZOOM_H//16, ZOOM_W//16:-ZOOM_W//16] = 1; cover = cover * m
    H, W = DATA.shape[:2]; wins = []
    for k in range(n):
        cy, cx = np.unravel_index(np.argmax(cover), cover.shape)
        y0 = min(max(cy*8 - ZOOM_H//2, 0), H - ZOOM_H); x0 = min(max(cx*8 - ZOOM_W//2, 0), W - ZOOM_W)
        cover[max(0, cy - ZOOM_H//8):cy + ZOOM_H//8, max(0, cx - ZOOM_W//8):cx + ZOOM_W//8] = 0
        wins.append((y0, x0))
    return wins

#--- run the model on overlapping tiles, return boxes in full-image pixels ---
def detect_tiled(model, img):
    H, W = img.shape[:2]; step = TILE - TILE_OVERLAP
    boxes, confs = [], []
    for y0 in range(0, max(H - TILE_OVERLAP, 1), step):
        for x0 in range(0, max(W - TILE_OVERLAP, 1), step):
            y1, x1 = min(y0 + TILE, H), min(x0 + TILE, W)
            r = model.predict(img[y0:y1, x0:x1], imgsz=YOLO_IMGSZ, conf=YOLO_LOW_CONF, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy()
            if len(b):
                b[:, [0, 2]] += x0; b[:, [1, 3]] += y0
                boxes.append(b); confs.append(r.boxes.conf.cpu().numpy())
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    boxes = np.concatenate(boxes); confs = np.concatenate(confs)
    keep = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(confs), 0.5).numpy()   # merge tile-overlap duplicates
    return boxes[keep], confs[keep]

model = YOLO(YOLO_WEIGHTS)
print("Model classes:", model.names)
rows = []
for day, files in SHOWCASE.items():
    for f in files:
        name = f[:-4]; t0 = time.time()
        bgr = cv2.imread(os.path.join(OLD_PROJECT, "IMAGES/by_day", day, f))   # local copy of the drive image
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, confs = detect_tiled(model, bgr)        # ultralytics expects BGR arrays like cv2.imread gives
        np.savetxt(os.path.join(OUT, "detections_%s.csv" % name), np.column_stack([boxes, confs]),
                   delimiter=",", header="x1,y1,x2,y2,conf", comments="", fmt="%.1f,%.1f,%.1f,%.1f,%.3f")
        cx = (boxes[:, 0] + boxes[:, 2]) / 2; cy = (boxes[:, 1] + boxes[:, 3]) / 2
        n_hi, n_lo = int((confs >= YOLO_MIN_CONF).sum()), len(confs)

        # the 2 validation windows: count boxes whose centre is inside
        win_hi = win_lo = 0
        for k, (y0, x0) in enumerate(densest_windows(img.astype(np.int32), WINDOWS_PER_IMAGE)):
            inside = (cx >= x0) & (cx < x0 + ZOOM_W) & (cy >= y0) & (cy < y0 + ZOOM_H)
            win_hi += int((inside & (confs >= YOLO_MIN_CONF)).sum()); win_lo += int(inside.sum())
            crop = img[y0:y0+ZOOM_H, x0:x0+ZOOM_W].copy()
            for (a, b, c, d), s, ins in zip(boxes, confs, inside):
                if ins:
                    col = (0, 255, 255) if s >= YOLO_MIN_CONF else (160, 160, 160)
                    cv2.rectangle(crop, (int(a - x0), int(b - y0)), (int(c - x0), int(d - y0)), col, 2)
            cv2.imwrite(os.path.join(OUT, "window_%s_%d.png" % (name, k+1)), crop[..., ::-1])

        rp, rw = MANUAL_REAL[name]; op, ow = OURS_FOUND[name]
        rows.append((day, name, n_hi, n_lo, win_hi, win_lo, rw, rp, ow, op))
        print("%s %s: whole image %d boxes (conf>=0.5), %d (>=0.25) | windows: YOLO %d / %d, manual white %d pink %d, ours white %d pink %d | %.0f s"
              % (day, name, n_hi, n_lo, win_hi, win_lo, rw, rp, ow, op, time.time() - t0))

with open(os.path.join(OUT, "summary.csv"), "w") as fh:
    fh.write("day,image,yolo_whole_conf50,yolo_whole_conf25,yolo_windows_conf50,yolo_windows_conf25,"
             "manual_white,manual_pink,ours_white,ours_pink\n")
    for r in rows:
        fh.write(",".join(str(v) for v in r) + "\n")
print("Saved to", OUT)
