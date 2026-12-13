#!/usr/bin/env python3
#===================================================
# 19a_dryad_ours.py  (External test, step 1: OUR pipeline on the authors' own annotated images)
#
#   RUN:  .venv/bin/python scripts/19b_dryad_yolo_and_score.py size     (measures our flower size first)
#         /usr/bin/python3 scripts/19a_dryad_ours.py
#         .venv/bin/python scripts/19b_dryad_yolo_and_score.py
#
#   Their sessions are the Dryad test + validation sets, never used for our training points.
#   Base training points only: we have no calibration points for their fields, on purpose.
#     fixed = our limits in pixels, unchanged
#     scale = limits rescaled by (their median flower box / our median flower box), as in 15a
#   Writes results/dryad/<session>/pred_ours_<fixed|scale>/<image>.csv  (x, y, class)
#===================================================
import os, sys, glob
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "dryad")
OURS_PX = float(open(os.path.join(OUT, "flower_size.txt")).read().split()[0])
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, logistic_regression_multiclass, class_map, flower_prob_map, class_color_means
from filters import clean_mask, is_pink_blob
import warnings; warnings.filterwarnings("ignore")
X, y = load_training_classes(TRAIN_CSV, None); model = logistic_regression_multiclass(X, y); MEANS = class_color_means(TRAIN_CSV, None)

def labelled(session):
    """images that have a label file (an empty label file = checked, no flowers)"""
    for l in sorted(glob.glob(os.path.join(DRYAD, session, "labels", "*.txt"))):
        im = os.path.join(DRYAD, session, "images", os.path.basename(l)[:-4] + ".JPG")
        if os.path.exists(im):
            yield im, l

for session in DRYAD_TEST + DRYAD_VAL:
    side = []
    for im, l in labelled(session):
        H, W = cv2.imread(im).shape[:2]
        side += [np.sqrt(float(r.split()[3]) * W * float(r.split()[4]) * H) for r in open(l) if r.strip()]
    k0 = float(np.median(side)) / OURS_PX
    for mode, k in (("fixed", 1.0), ("scale", k0)):
        out = os.path.join(OUT, session, "pred_ours_" + mode); os.makedirs(out, exist_ok=True)
        for im, l in labelled(session):
            if os.path.exists(os.path.join(out, os.path.basename(l)[:-4] + ".csv")):
                continue                                  # already done (so a stopped run can resume)
            DATA = cv2.cvtColor(cv2.imread(im), cv2.COLOR_BGR2RGB).astype(np.int32)
            CM = class_map(DATA, model)
            FL = ((CM == 3) | (CM == 4)) & (flower_prob_map(DATA, model) >= CONF_THRESH)
            fm = clean_mask(FL, OPEN_KSIZE, max(1, int(MIN_FLOWER_AREA * k * k)), PCA_THRESH, ASPECT_THRESH,
                            data=DATA, means=MEANS, pink_dist=PINK_DIST, white_min=max(1, int(WHITE_MIN * k * k)), white_bright=WHITE_BRIGHT,
                            white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND,
                            green_dilate=max(1, int(GREEN_DILATE * k)), green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND,
                            fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG, small_pink_area=max(1, int(SMALL_PINK_AREA * k * k)),
                            brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN)
            num, lab, stats, cen = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
            with open(os.path.join(out, os.path.basename(l)[:-4] + ".csv"), "w") as fh:
                fh.write("x,y,class\n")
                for i in range(1, num):
                    x, yy, w, h = stats[i, :4]
                    pk = is_pink_blob(DATA[yy:yy+h, x:x+w][lab[yy:yy+h, x:x+w] == i], MEANS)
                    fh.write("%.1f,%.1f,%s\n" % (cen[i][0], cen[i][1], "pink" if pk else "white"))
        print(session, mode, "k = %.2f done" % k, flush=True)
print("Now run: .venv/bin/python scripts/19b_dryad_yolo_and_score.py")
