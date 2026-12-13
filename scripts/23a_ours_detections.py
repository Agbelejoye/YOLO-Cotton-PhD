#!/usr/bin/env python3
#===================================================
# 23a_ours_detections.py  (Our flowers on whole images, saved for the YOLO comparison pictures)
#
#   RUN:  bash run_yolo_visual.sh      (runs 23a, then 23b)
#
#   Same day model and cleanup as validate_new_images.py. Writes
#   results/yolo_visual/<day>/ours_<image>.csv  (x, y, class, r) in full-image pixels.
#   Images: the 6 showcase images, or every image of the days named, e.g. day_08-25
#===================================================
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "yolo_visual")
days = [a for a in sys.argv[1:] if a.startswith("day_")]
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, logistic_regression_multiclass, class_map, flower_prob_map, class_color_means, white_patch_model
from filters import clean_mask, add_missed_white, is_pink_blob
from util_cotton_flowers import calibration_for
LIST = {d: sorted(f for f in os.listdir(os.path.join(IMAGE_DIR, d)) if f.endswith(".JPG")) for d in days} if days else dict(__import__("PARS").SHOWCASE)
for day, files in LIST.items():
    first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
    extra, note = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
    X, cls = load_training_classes(TRAIN_CSV, extra); model = logistic_regression_multiclass(X, cls); MEANS = class_color_means(TRAIN_CSV, extra)
    PATCH = white_patch_model(WHITE_PATCH.get(day)) if USE_WHITE_PATCH else None
    out = os.path.join(OUT, day); os.makedirs(out, exist_ok=True)
    for fn in files:
        p = os.path.join(out, "ours_%s.csv" % fn[:-4])
        if os.path.exists(p):
            continue
        DATA = cv2.cvtColor(cv2.imread(os.path.join(IMAGE_DIR, day, fn)), cv2.COLOR_BGR2RGB).astype(np.int32)
        CM = class_map(DATA, model); FP = flower_prob_map(DATA, model); FL = ((CM == 3) | (CM == 4)) & (FP >= CONF_THRESH)
        fm = clean_mask(FL, OPEN_KSIZE, MIN_FLOWER_AREA, PCA_THRESH, ASPECT_THRESH, data=DATA, means=MEANS, pink_dist=PINK_DIST, white_min=WHITE_MIN,
                        white_bright=WHITE_BRIGHT, white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND, green_dilate=GREEN_DILATE,
                        green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND, fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG,
                        small_pink_area=SMALL_PINK_AREA, brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN)
        if PATCH is not None:
            fm, _ = add_missed_white(fm, DATA, CM, FP, PATCH, WHITE_PATCH_MERGE, GREEN_DILATE, GREEN_MIN_INT, VEG_EXG)
        n, L, S, C = cv2.connectedComponentsWithStats(fm.astype(np.uint8), 8); nw = np_ = 0
        with open(p, "w") as fh:
            fh.write("x,y,class,r\n")
            for i in range(1, n):
                x, y, w, h = S[i, :4]; pk = is_pink_blob(DATA[y:y+h, x:x+w][L[y:y+h, x:x+w] == i], MEANS); nw += not pk; np_ += pk
                fh.write("%.1f,%.1f,%s,%d\n" % (C[i][0], C[i][1], "pink" if pk else "white", max(10, max(w, h)//2 + 8)))
        print("ours  %-16s white %4d  pink %4d" % (fn, nw, np_), flush=True)
