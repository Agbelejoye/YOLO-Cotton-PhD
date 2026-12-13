#!/usr/bin/env python3
#===================================================
# 13_yolo_their_settings.py  (Is YOLO judged fairly?  Run it at the image size THEIR code uses)
#
#   RUN:  .venv/bin/python scripts/13_yolo_their_settings.py 8.22.25 8.25.25
#            (first date = TUNING day, second = TEST day: settings are never chosen on the test day)
#
#   Correction: 07b used imgsz 640 (the function default). Their pipeline overrides it:
#     count_plots/parameters.yml  inference_size [1377, 484]  ->  nodes.py predict(imgsz=max(...)) = 1377
#     yolov8_train/main.py        trained with imgsz 720
#   Their GSD is 0.23-0.27 cm/px; ours is ~0.021 x altitude = 0.20-0.22 cm/px, so a 900 px tile
#   at native size (imgsz ~928) has flowers at THEIR pixel size. imgsz 640 shrank them by 0.7.
#   BUT their model was TRAINED at imgsz 720. IF the training crops were also ~1377 px long (NOT
#   checked yet: needs the Dryad dataset), flowers were shrunk ~0.52x in training, which would
#   explain why small sizes work best at a low cut-off. This is a possible reason, not a proven one.
#   Tried:  imgsz 448 and 512 (~their TRAINING pixel size), 640, 736, 928 (native), 1152,
#           1376 (their inference size),
#           "gsd" = resize each tile so its GSD equals theirs (0.23 cm/px, from the tile's altitude),
#           and test-time augmentation (flips + scales) at the best size.
#   Confidence cut-off chosen on the tuning day from 0.10-0.60.
#   Writes results/test_set/<date>/pred_yolo_<size>/<tile>.csv  (x, y, class, conf)
#===================================================
import os, sys, glob
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
TUNE, TEST = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("8.22.25", "8.25.25")
SIZES = ["448", "512", "640", "736", "928", "1152", "1376", "gsd"]
CONFS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
THEIR_GSD = 0.23                     # cm/px (M100 sessions)
GSD_PER_M = 0.0211                   # cm/px per metre of altitude (Skydio X10: 20 mm equivalent, 8192 px)
model = YOLO(YOLO_WEIGHTS)

def run(date, size, augment=False):
    folder = os.path.join(RESULTS, "test_set", date)
    out = os.path.join(folder, "pred_yolo_" + size + ("_tta" if augment else "")); os.makedirs(out, exist_ok=True)
    if len(glob.glob(os.path.join(out, "*.csv"))) == len(glob.glob(os.path.join(folder, "tile_*.png"))):
        return out                                   # already done (delete the folder to redo it)
    alt = {l.split(",")[0].zfill(2): float(l.split(",")[8]) for l in open(os.path.join(folder, "tiles.csv")).readlines()[1:]}
    for t in sorted(glob.glob(os.path.join(folder, "tile_*.png"))):
        img = cv2.imread(t); s = 1.0
        if size == "gsd":                            # make our flowers the same pixel size as theirs
            s = GSD_PER_M * alt[os.path.basename(t)[5:7]] / THEIR_GSD
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        sz = max(img.shape[:2]) if size == "gsd" else int(size)
        r = model.predict(img, imgsz=int(np.ceil(sz / 32) * 32), conf=0.10, augment=augment, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy() / s; c = r.boxes.conf.cpu().numpy()
        with open(os.path.join(out, os.path.basename(t)[:-4] + ".csv"), "w") as fh:
            fh.write("x,y,class,conf\n")
            for (x1, y1, x2, y2), q in zip(b, c):
                fh.write("%.1f,%.1f,white,%.3f\n" % ((x1 + x2) / 2, (y1 + y2) / 2, q))
    return out

def score(date, sub, conf, cls="white"):
    folder = os.path.join(RESULTS, "test_set", date); nr = npd = nh = 0
    for lab in sorted(glob.glob(os.path.join(folder, "labels", "*.csv"))):
        g = [(float(a), float(b)) for a, b, c in (l.strip().split(",") for l in open(lab).readlines()[1:] if l.strip()) if cls == "any" or c == cls]
        p = [(float(r[0]), float(r[1])) for r in (l.strip().split(",") for l in open(os.path.join(folder, sub, os.path.basename(lab))).readlines()[1:] if l.strip()) if float(r[3]) >= conf]
        nr += len(g); npd += len(p)
        if g and p:
            D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); r, c = linear_sum_assignment(D); nh += int((D[r, c] <= 30).sum())
    R = nh / max(nr, 1); P = nh / max(npd, 1)
    return R, P, (2 * P * R / (P + R) if P + R else 0)

print("%-10s %-6s | %-28s | %-28s" % ("imgsz", "conf", "TUNING " + TUNE + " white R/P/F1", "TEST " + TEST + " white R/P/F1"))
best = None
for size in SIZES:
    for d in (TUNE, TEST):
        run(d, size)
    for conf in (0.25, 0.50):                         # the two cut-offs used before, for reference
        a = score(TUNE, "pred_yolo_" + size, conf); b = score(TEST, "pred_yolo_" + size, conf)
        print("%-10s %-6.2f | R %3.0f%% P %3.0f%% F1 %.2f        | R %3.0f%% P %3.0f%% F1 %.2f" % (size, conf, 100*a[0], 100*a[1], a[2], 100*b[0], 100*b[1], b[2]))
    for conf in CONFS:
        f = score(TUNE, "pred_yolo_" + size, conf)[2]
        if best is None or f > best[0]:
            best = (f, size, conf)
f, size, conf = best
print("\nChosen on the TUNING day only: imgsz %s, conf %.2f (tuning white F1 %.2f)" % (size, conf, f))
for d in (TUNE, TEST):
    sub = run(d, size, augment=True)
for name, sub in (("corrected settings, chosen", "pred_yolo_" + size), ("same + test-time augmentation", "pred_yolo_" + size + "_tta")):
    for d in (TUNE, TEST):
        r = score(d, sub, conf); a = score(d, sub, conf, "any")
        print("%-30s %s  white R %3.0f%% P %3.0f%% F1 %.2f | all flowers F1 %.2f" % (name, d, 100*r[0], 100*r[1], r[2], a[2]))
open(os.path.join(RESULTS, "test_set", "yolo_chosen.txt"), "w").write("pred_yolo_%s %.2f\n" % (size, conf))
print("Saved; the chosen setting is in results/test_set/yolo_chosen.txt")
