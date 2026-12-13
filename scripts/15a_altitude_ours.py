#!/usr/bin/env python3
#===================================================
# 15a_altitude_ours.py  (Does our pipeline still work if the drone flies HIGHER?)
#
#   RUN with the OLD project's python:   python3 scripts/15a_altitude_ours.py 8.25.25
#   then:                                .venv/bin/python scripts/15b_altitude_yolo_and_score.py 8.25.25
#
#   Each test tile is shrunk by SCALE (0.8 = flying 1.25x higher, 0.67 = 1.5x, 0.5 = 2x;
#   INTER_AREA averages pixels like a coarser camera footprint). This is a SIMULATION:
#   real higher flights also add haze and blur, so it is the best case for every method.
#   Two versions of our pipeline:
#     fixed = today's limits in PIXELS (MIN_FLOWER_AREA 30, WHITE_MIN 60, opening 3 px, ...)
#     gsd   = the same limits in CENTIMETRES: every area limit x SCALE^2, every distance x SCALE
#             (in practice SCALE = 0.23 / GSD of the image, GSD = 0.0211 cm/px x altitude in m)
#   Predictions are mapped back to the original tile pixels, so the same marks are used.
#   Writes results/test_set/<date>/pred_alt<scale>_ours_fixed/ and pred_alt<scale>_ours_gsd/
#===================================================
import os, sys, glob
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
SCALES = [1.0, 0.8, 0.67, 0.5]
day = [k for k, v in DATES.items() if v == date][0]
folder = os.path.join(RESULTS, "test_set", date)
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, logistic_regression_multiclass, class_map, flower_prob_map, class_color_means
from filters import clean_mask, is_pink_blob
from util_cotton_flowers import calibration_for
import warnings; warnings.filterwarnings("ignore")

first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
extra, _ = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
X, y = load_training_classes(TRAIN_CSV, extra); model = logistic_regression_multiclass(X, y); MEANS = class_color_means(TRAIN_CSV, extra)

def odd(v):
    return max(1, int(round(v)) | 1)

for s in SCALES:
    for mode in ("fixed", "gsd"):
        if s == 1.0 and mode == "gsd":
            continue
        k = 1.0 if mode == "fixed" else s
        out = os.path.join(folder, "pred_alt%.2f_ours_%s" % (s, mode)); os.makedirs(out, exist_ok=True)
        for t in sorted(glob.glob(os.path.join(folder, "tile_*.png"))):
            img = cv2.imread(t)
            if s != 1.0:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            DATA = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.int32)
            CM = class_map(DATA, model)
            FL = ((CM == 3) | (CM == 4)) & (flower_prob_map(DATA, model) >= CONF_THRESH)
            fm = clean_mask(FL, odd(OPEN_KSIZE * k) if k < 1 else OPEN_KSIZE, max(1, int(MIN_FLOWER_AREA * k * k)), PCA_THRESH, ASPECT_THRESH,
                            data=DATA, means=MEANS, pink_dist=PINK_DIST, white_min=max(1, int(WHITE_MIN * k * k)), white_bright=WHITE_BRIGHT,
                            white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND,
                            green_dilate=max(1, int(GREEN_DILATE * k)), green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND,
                            fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG, small_pink_area=max(1, int(SMALL_PINK_AREA * k * k)),
                            brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN)
            num, lab, stats, cen = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
            with open(os.path.join(out, os.path.basename(t)[:-4] + ".csv"), "w") as fh:
                fh.write("x,y,class\n")
                for i in range(1, num):
                    x, yy, w, h = stats[i, :4]
                    pk = is_pink_blob(DATA[yy:yy+h, x:x+w][lab[yy:yy+h, x:x+w] == i], MEANS)
                    fh.write("%.1f,%.1f,%s\n" % (cen[i][0] / s, cen[i][1] / s, "pink" if pk else "white"))
        print("scale %.2f %-5s done" % (s, mode))
print("Now run: .venv/bin/python scripts/15b_altitude_yolo_and_score.py", date)
