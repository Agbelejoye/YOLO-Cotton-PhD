#!/usr/bin/env python3
#===================================================
# 11_stage_ablation.py  (Validation: is EVERY cleanup stage really needed?)
#
#   RUN with the OLD project's python:   python3 scripts/11_stage_ablation.py 8.25.25
#
#   Same classifier (logistic regression, current 0.6 rule), same tiles. Two views:
#   A. "after stage k": flowers counted straight after each stage (classifier, plant area,
#      opening, size+colour, shape, final) -> shows how each stage trades recall for precision.
#   B. "leave one out": the full pipeline with ONE stage switched off at a time -> if switching a
#      stage off does not hurt precision/recall, that stage is not earning its place.
#   Writes results/test_set/<date>/pred_stage_*/ and pred_without_*/  (scored by 08_evaluate.py)
#===================================================
import os, sys, glob
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
day = [k for k, v in DATES.items() if v == date][0]
folder = os.path.join(RESULTS, "test_set", date)
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, logistic_regression_multiclass, class_map, flower_prob_map, class_color_means
from filters import clean_mask, is_pink_blob
from util_cotton_flowers import calibration_for
import warnings; warnings.filterwarnings("ignore")

first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
extra, note = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
X, y = load_training_classes(TRAIN_CSV, extra); model = logistic_regression_multiclass(X, y); MEANS = class_color_means(TRAIN_CSV, extra)

FULL = dict(ksize=OPEN_KSIZE, min_area=MIN_FLOWER_AREA, pca=PCA_THRESH, aspect=ASPECT_THRESH, means=MEANS,
            green_dilate=GREEN_DILATE, fp_w=FP_WHITE_SURROUND, fp_p=FP_PINK_SURROUND, brown=BROWN_HUE)
VARIANTS = {"without_plant_area": dict(green_dilate=0),
            "without_opening":    dict(ksize=1),
            "without_size_colour": dict(min_area=0, means=None),
            "without_shape":      dict(pca=0, aspect=0),
            "without_final":      dict(fp_w=0.0, fp_p=0.0, brown=0)}

def run(DATA, FLOWER, p):
    return clean_mask(FLOWER, p["ksize"], p["min_area"], p["pca"], p["aspect"], data=DATA, means=p["means"],
                      pink_dist=PINK_DIST, white_min=WHITE_MIN, white_bright=WHITE_BRIGHT, white_surround=WHITE_SURROUND,
                      light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND, green_dilate=p["green_dilate"],
                      green_min_int=GREEN_MIN_INT, fp_white_surround=p["fp_w"], fp_pink_surround=p["fp_p"],
                      veg_exg=VEG_EXG, small_pink_area=SMALL_PINK_AREA, brown_hue=p["brown"],
                      pink_px_min=PINK_PX_MIN, return_stages=True)

def write(name, tile, mask, DATA):
    out = os.path.join(folder, "pred_" + name); os.makedirs(out, exist_ok=True)
    num, lab, stats, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    with open(os.path.join(out, os.path.basename(tile)[:-4] + ".csv"), "w") as fh:
        fh.write("x,y,class\n")
        for i in range(1, num):
            x, yy, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
            pk = is_pink_blob(DATA[yy:yy+h, x:x+w][lab[yy:yy+h, x:x+w] == i], MEANS)
            fh.write("%.1f,%.1f,%s\n" % (cen[i][0], cen[i][1], "pink" if pk else "white"))
    return num - 1

for t in sorted(glob.glob(os.path.join(folder, "tile_*.png"))):
    DATA = cv2.cvtColor(cv2.imread(t), cv2.COLOR_BGR2RGB).astype(np.int32)
    CM = class_map(DATA, model); FP = flower_prob_map(DATA, model)
    FLOWER = ((CM == 3) | (CM == 4)) & (FP >= CONF_THRESH)
    st = run(DATA, FLOWER, FULL)
    counts = [write("stage0_classifier", t, FLOWER, DATA)]
    for k, s in [("stage1_plant_area", "1_raw"), ("stage2_opening", "3_opened"), ("stage3_size_colour", "4_conncomp"),
                 ("stage4_shape", "5_shape"), ("stage5_final", "6_fp")]:
        counts.append(write(k, t, st[s], DATA))
    for v, change in VARIANTS.items():
        p = dict(FULL); p.update(change)
        counts.append(write(v, t, run(DATA, FLOWER, p)["6_fp"], DATA))
    print(os.path.basename(t), "pieces after each stage:", counts[:6], "| leave-one-out:", counts[6:])
print("Saved; score them with: .venv/bin/python scripts/08_evaluate.py", date)
