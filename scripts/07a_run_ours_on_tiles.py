#!/usr/bin/env python3
#===================================================
# 07a_run_ours_on_tiles.py  (Algorithm 1: OUR interpretable pipeline on the test tiles)
#
#   RUN with the OLD project's python (it uses that code):
#        python3 scripts/07a_run_ours_on_tiles.py 8.25.25
#
#   Same model and cleanup as Cotton_Flowers.py (one model per day = base points +
#   that day's calibration points). Every final blob = one flower, labelled pink or white.
#   Writes results/test_set/<date>/pred_ours/<tile>.csv  (x, y, class)
#===================================================
import os, sys, glob
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
day = [k for k, v in DATES.items() if v == date][0]
folder = os.path.join(RESULTS, "test_set", date)
out = os.path.join(folder, "pred_ours"); os.makedirs(out, exist_ok=True)
os.chdir(OLD_PROJECT)    # the old code reads its CSVs with relative paths
sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, logistic_regression_multiclass, class_map, flower_prob_map, class_color_means, white_patch_model
from filters import clean_mask, add_missed_white, is_pink_blob
from util_cotton_flowers import calibration_for

#--- one model for the day (exactly as in the old pipeline) ---
first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
extra, note = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
print(day, "->", note)
X, cls = load_training_classes(TRAIN_CSV, extra)
model = logistic_regression_multiclass(X, cls)
MEANS = class_color_means(TRAIN_CSV, extra)
PATCH = white_patch_model(WHITE_PATCH.get(day)) if USE_WHITE_PATCH else None

for t in sorted(glob.glob(os.path.join(folder, "tile_*.png"))):
    DATA = cv2.cvtColor(cv2.imread(t), cv2.COLOR_BGR2RGB).astype(np.int32)
    CLASSMAP = class_map(DATA, model); FPROB = flower_prob_map(DATA, model)
    FLOWER = ((CLASSMAP == 3) | (CLASSMAP == 4)) & (FPROB >= CONF_THRESH)
    st = clean_mask(FLOWER, OPEN_KSIZE, MIN_FLOWER_AREA, PCA_THRESH, ASPECT_THRESH,
                    data=DATA, means=MEANS, pink_dist=PINK_DIST, white_min=WHITE_MIN, white_bright=WHITE_BRIGHT,
                    white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND,
                    green_dilate=GREEN_DILATE, green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND,
                    fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG, small_pink_area=SMALL_PINK_AREA,
                    brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN, return_stages=True)
    fm = st["6_fp"]
    if PATCH is not None:
        fm, _ = add_missed_white(fm, DATA, CLASSMAP, FPROB, PATCH, WHITE_PATCH_MERGE, GREEN_DILATE, GREEN_MIN_INT, VEG_EXG)
    num, lab, stats, cen = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
    with open(os.path.join(out, os.path.basename(t)[:-4] + ".csv"), "w") as fh:
        fh.write("x,y,class\n")
        for i in range(1, num):
            x, y, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
            pk = is_pink_blob(DATA[y:y+h, x:x+w][lab[y:y+h, x:x+w] == i], MEANS)
            fh.write("%.1f,%.1f,%s\n" % (cen[i][0], cen[i][1], "pink" if pk else "white"))
    print(os.path.basename(t), num - 1, "flowers")
print("Saved to", out)
