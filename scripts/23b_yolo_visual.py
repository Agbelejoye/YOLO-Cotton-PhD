#!/usr/bin/env python3
#===================================================
# 23b_yolo_visual.py  (See the published YOLO on OUR images, shown the same way as our algorithm)
#
#   RUN:  bash run_yolo_visual.sh                  the 6 showcase images, windows open, ENTER = next image
#         bash run_yolo_visual.sh day_08-25        every local image of that day
#         bash run_yolo_visual.sh noshow           only save the pictures, no windows
#
#   Each 8192 x 6144 image is cut into 900 x 600 windows (100 px overlap: the size YOLO was validated on),
#   YOLO runs at BEST_YOLO_IMGSZ / BEST_YOLO_CONF (PARS.py), and repeats in the overlaps are merged.
#   Same 5 crops as validate_new_images.py. Saved in results/yolo_visual/<day>/ :
#     yolo_<image>_<crop>.png     Cropped - ringed | Final output (flowers on black), yellow ring = flower
#     compare_<image>_<crop>.png  Ours | YOLO on the same crop:
#                                 green = both found it, yellow = only ours (white),
#                                 magenta = only ours (pink: YOLO has no pink class), cyan = only YOLO
#     yolo_<image>.csv            every box: x1,y1,x2,y2,conf (full-image pixels)
#     summary.csv                 counts per image
#===================================================
import os, sys, time
import numpy as np
import cv2
import torch, torchvision
from matplotlib import pyplot as plt
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "yolo_visual"); IMAGE_DIR = os.path.join(OLD_PROJECT, "IMAGES/by_day")
SHOW = "noshow" not in sys.argv
days = [a for a in sys.argv[1:] if a.startswith("day_")]
LIST = {d: sorted(f for f in os.listdir(os.path.join(IMAGE_DIR, d)) if f.endswith(".JPG")) for d in days} if days else SHOWCASE
TW, TH, STEP_X, STEP_Y = 900, 600, 800, 500
VET_H, VET_W = 1500, 3000               # crop size used by validate_new_images.py
AGREE = 30                              # px: same flower if closer than this (same as the scoring)
model = YOLO(YOLO_WEIGHTS)

def detect(bgr):
    H, W = bgr.shape[:2]; B, C = [], []
    for y0 in list(range(0, H - TH, STEP_Y)) + [H - TH]:
        for x0 in list(range(0, W - TW, STEP_X)) + [W - TW]:
            r = model.predict(bgr[y0:y0+TH, x0:x0+TW], imgsz=BEST_YOLO_IMGSZ, conf=BEST_YOLO_CONF, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy()
            if len(b):
                b[:, [0, 2]] += x0; b[:, [1, 3]] += y0; B.append(b); C.append(r.boxes.conf.cpu().numpy())
    if not B:
        return np.zeros((0, 4)), np.zeros(0)
    B = np.concatenate(B); C = np.concatenate(C)
    k = torchvision.ops.nms(torch.tensor(B), torch.tensor(C), 0.5).numpy()
    return B[k], C[k]

def centres(B):
    return np.column_stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2]) if len(B) else np.zeros((0, 2))

def two_panels(crop, B, title, path):
    """same look as our algorithm: Cropped - ringed | Final output on black"""
    ringed = crop.copy(); final = np.zeros_like(crop); n = 0
    for x1, y1, x2, y2 in B.astype(int):
        final[max(y1, 0):y2, max(x1, 0):x2] = crop[max(y1, 0):y2, max(x1, 0):x2]
    for x1, y1, x2, y2 in B.astype(int):
        r = max(10, max(x2 - x1, y2 - y1)//2 + 8); n += 1
        for im in (ringed, final):
            cv2.circle(im, ((x1 + x2)//2, (y1 + y2)//2), r, (255, 230, 0), max(2, crop.shape[1]//500))
    fig = plt.figure(figsize=(16, 7))
    for j, (t, d) in enumerate([("Cropped Image - ringed", ringed), ("Final Output - YOLOv8m  (Flowers- %d, no pink class)" % n, final)], start=1):
        ax = fig.add_subplot(1, 2, j); ax.imshow(d); ax.set_title(t)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=95)
    return n

def compare(crop, ours, ycen, title, path):
    """Ours | YOLO on the same crop, rings coloured by who found the flower"""
    a = crop.copy(); b = crop.copy(); t = max(2, crop.shape[1]//500); used = set(); nb = no_w = no_p = 0
    for x, y, c, r in ours:
        d = np.hypot(ycen[:, 0] - x, ycen[:, 1] - y) if len(ycen) else np.array([])
        i = int(d.argmin()) if len(d) else -1
        both = i >= 0 and d[i] <= AGREE and i not in used
        if both:
            used.add(i); nb += 1; col = (0, 230, 0); cv2.circle(b, (int(ycen[i, 0]), int(ycen[i, 1])), int(r), col, t)
        elif c == "pink":
            no_p += 1; col = (255, 0, 255)
        else:
            no_w += 1; col = (255, 230, 0)
        cv2.circle(a, (int(x), int(y)), int(r), col, t)
    ny = 0
    for i, (x, y) in enumerate(ycen):
        if i not in used:
            ny += 1; cv2.circle(b, (int(x), int(y)), 20, (0, 230, 255), t)
    fig = plt.figure(figsize=(16, 7))
    for j, (ti, d) in enumerate([("Ours: both %d, only ours white %d, only ours pink %d" % (nb, no_w, no_p), a), ("YOLO: both %d, only YOLO %d" % (nb, ny), b)], start=1):
        ax = fig.add_subplot(1, 2, j); ax.imshow(d); ax.set_title(ti)
    fig.suptitle(title + "   (green both, yellow only ours white, magenta only ours pink, cyan only YOLO)"); fig.tight_layout(); fig.savefig(path, dpi=95)
    return nb, no_w, no_p, ny

rows = ["day,image,yolo_flowers,yolo_conf_ge_0.25,ours_white,ours_pink,both,only_ours_white,only_ours_pink,only_yolo,seconds"]
for day, files in LIST.items():
    out = os.path.join(OUT, day); os.makedirs(out, exist_ok=True)
    for fn in files:
        name = fn[:-4]; t0 = time.time(); bgr = cv2.imread(os.path.join(IMAGE_DIR, day, fn)); img = bgr[..., ::-1].copy(); H, W = img.shape[:2]
        p = os.path.join(out, "yolo_%s.csv" % name)
        if os.path.exists(p):
            d = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2); B, C = (d[:, :4], d[:, 4]) if d.size else (np.zeros((0, 4)), np.zeros(0))
        else:
            B, C = detect(bgr); np.savetxt(p, np.column_stack([B, C]), delimiter=",", header="x1,y1,x2,y2,conf", comments="", fmt="%.1f,%.1f,%.1f,%.1f,%.3f")
        q = os.path.join(out, "ours_%s.csv" % name)
        ours = [(float(a), float(b), c, int(r)) for a, b, c, r in (l.strip().split(",") for l in open(q).readlines()[1:] if l.strip())] if os.path.exists(q) else []
        cen = centres(B); tot = [0, 0, 0, 0]
        for label, y0, x0 in [("Top-Left", 0, 0), ("Top-Right", 0, W - VET_W), ("Center", (H - VET_H)//2, (W - VET_W)//2), ("Bottom-Left", H - VET_H, 0), ("Bottom-Right", H - VET_H, W - VET_W)]:
            crop = img[y0:y0+VET_H, x0:x0+VET_W]
            inside = (cen[:, 0] >= x0) & (cen[:, 0] < x0 + VET_W) & (cen[:, 1] >= y0) & (cen[:, 1] < y0 + VET_H) if len(cen) else np.zeros(0, bool)
            bb = B[inside] - np.array([x0, y0, x0, y0]) if len(cen) else B
            two_panels(crop, bb, "%s   %s   %s" % (day, fn, label), os.path.join(out, "yolo_%s_%s.png" % (name, label)))
            oo = [(x - x0, y - y0, c, r) for x, y, c, r in ours if x0 <= x < x0 + VET_W and y0 <= y < y0 + VET_H]
            compare(crop, oo, centres(bb), "%s   %s   %s" % (day, fn, label), os.path.join(out, "compare_%s_%s.png" % (name, label)))
        #--- whole-image agreement ---
        used = set(); both = ow = op = 0
        for x, y, c, r in ours:
            d = np.hypot(cen[:, 0] - x, cen[:, 1] - y) if len(cen) else np.array([]); i = int(d.argmin()) if len(d) else -1
            if i >= 0 and d[i] <= AGREE and i not in used:
                used.add(i); both += 1
            elif c == "pink":
                op += 1
            else:
                ow += 1
        print("%-16s YOLO %4d (%4d with conf>=0.25) | ours white %4d pink %4d | both %4d, only ours white %4d, only ours pink %4d, only YOLO %4d | %.0f s"
              % (fn, len(B), int((C >= 0.25).sum()), sum(o[2] == "white" for o in ours), sum(o[2] == "pink" for o in ours), both, ow, op, len(B) - len(used), time.time() - t0), flush=True)
        rows.append("%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%.0f" % (day, fn, len(B), int((C >= 0.25).sum()), sum(o[2] == "white" for o in ours), sum(o[2] == "pink" for o in ours), both, ow, op, len(B) - len(used), time.time() - t0))
        if SHOW:
            plt.show(block=False); plt.pause(0.5)
            input("   >> YOLO vs ours for %s  --  press ENTER for the next image... " % fn)
        plt.close("all")
open(os.path.join(OUT, "summary.csv"), "w").write("\n".join(rows) + "\n")
print("Pictures saved in", OUT, "(one sub-folder per day)")
