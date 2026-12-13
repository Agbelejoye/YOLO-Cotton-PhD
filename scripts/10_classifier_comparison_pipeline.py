#!/usr/bin/env python3
#===================================================
# 10_classifier_comparison_pipeline.py  (Experiment 2: change ONLY the classifier inside the full pipeline)
#
#   RUN with the OLD project's python:   python3 scripts/10_classifier_comparison_pipeline.py 8.25.25
#
#   Same training pixels, same 6 features, same scaler, same test tiles, same cleanup
#   (plant area, opening, size+colour rule, PCA shape, final check) as Cotton_Flowers.py.
#   Only the classifier changes. Prediction rule (advisor: do not force 0.6 on every model):
#     LR-0.6   = our current rule: class pink/white AND P(pink)+P(white) >= 0.6
#     others   = each classifier's own standard rule: predicted class is pink or white
#     (LR-plain = logistic regression with that same standard rule, to see what 0.6 adds)
#   Writes results/test_set/<date>/pred_<classifier>/<tile>.csv  (scored by 08_evaluate.py
#   once the tiles are marked) and results/classifiers/pipeline_<date>.csv (counts + time).
#===================================================
import os, sys, glob, time
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
day = [k for k, v in DATES.items() if v == date][0]
folder = os.path.join(RESULTS, "test_set", date)
OUT = os.path.join(RESULTS, "classifiers"); os.makedirs(OUT, exist_ok=True)
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, class_color_means, make_features
from filters import clean_mask, is_pink_blob
from util_cotton_flowers import calibration_for
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import warnings; warnings.filterwarnings("ignore")

CLFS = [("LR-0.6",        LogisticRegression(max_iter=1000), True),
        ("LR-plain",      LogisticRegression(max_iter=1000), False),
        ("SVC-Linear",    SVC(kernel="linear", C=0.5), False),
        ("SVC-RBF",       SVC(gamma=2, C=1), False),
        ("Random-Forest", RandomForestClassifier(max_depth=5, n_estimators=50, max_features=1, random_state=0), False),
        ("MLPClassifier", MLPClassifier(hidden_layer_sizes=[100], activation="logistic", alpha=0.5, max_iter=1000, random_state=0), False),
        ("KNeighbors-5",  KNeighborsClassifier(5), False),
        ("Naive-Bayes",   GaussianNB(), False),
        # the SAME 0.6 rule given to every classifier that outputs probabilities (fairness check)
        ("MLP-0.6",       MLPClassifier(hidden_layer_sizes=[100], activation="logistic", alpha=0.5, max_iter=1000, random_state=0), True),
        ("RF-0.6",        RandomForestClassifier(max_depth=5, n_estimators=50, max_features=1, random_state=0), True),
        ("KNN-0.6",       KNeighborsClassifier(5), True),
        ("NB-0.6",        GaussianNB(), True),
        ("SVC-Linear-0.6", SVC(kernel="linear", C=0.5, probability=True, random_state=0), True)]
ONLY = sys.argv[2:]                       # optional: run only these names, e.g. MLP-0.6 RF-0.6
if ONLY:
    CLFS = [c for c in CLFS if c[0] in ONLY]

first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
extra, note = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
X, y = load_training_classes(TRAIN_CSV, extra); MEANS = class_color_means(TRAIN_CSV, extra)
tiles = sorted(glob.glob(os.path.join(folder, "tile_*.png")))
print(date, "|", note, "|", len(tiles), "tiles")

def classify(model, DATA, gate):
    F = make_features(DATA[..., 0], DATA[..., 1], DATA[..., 2]).reshape(-1, 6).astype(float)
    cls = model.predict(F)
    flower = np.isin(cls, [3, 4])
    if gate:                                                   # our current extra rule
        P = model.predict_proba(F); flower &= (P[:, 3] + P[:, 4]) >= CONF_THRESH
    return flower.reshape(DATA.shape[:2])

rows = []
for name, clf, gate in CLFS:
    model = make_pipeline(StandardScaler(), clf); t0 = time.time(); model.fit(X.astype(float), y); ttrain = time.time() - t0
    out = os.path.join(folder, "pred_" + name); os.makedirs(out, exist_ok=True)
    tcls = tall = 0.0; nw = npk = 0
    for t in tiles:
        DATA = cv2.cvtColor(cv2.imread(t), cv2.COLOR_BGR2RGB).astype(np.int32)
        t1 = time.time(); FLOWER = classify(model, DATA, gate); tcls += time.time() - t1
        st = clean_mask(FLOWER, OPEN_KSIZE, MIN_FLOWER_AREA, PCA_THRESH, ASPECT_THRESH,
                        data=DATA, means=MEANS, pink_dist=PINK_DIST, white_min=WHITE_MIN, white_bright=WHITE_BRIGHT,
                        white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND,
                        green_dilate=GREEN_DILATE, green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND,
                        fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG, small_pink_area=SMALL_PINK_AREA,
                        brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN, return_stages=True)
        fm = st["6_fp"]; tall += time.time() - t1
        num, lab, stats, cen = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
        with open(os.path.join(out, os.path.basename(t)[:-4] + ".csv"), "w") as fh:
            fh.write("x,y,class\n")
            for i in range(1, num):
                x, yy, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
                pk = is_pink_blob(DATA[yy:yy+h, x:x+w][lab[yy:yy+h, x:x+w] == i], MEANS)
                npk += pk; nw += not pk
                fh.write("%.1f,%.1f,%s\n" % (cen[i][0], cen[i][1], "pink" if pk else "white"))
    mpx = len(tiles) * 0.54
    rows.append((name, nw, npk, ttrain, tcls / mpx, tall / len(tiles)))
    print("%-14s white %3d pink %3d | train %.3f s | classify %.2f s/Mpx (full image ~%.0f s) | whole pipeline %.2f s/tile"
          % (name, nw, npk, ttrain, tcls / mpx, 50.3 * tcls / mpx, tall / len(tiles)))
with open(os.path.join(OUT, "pipeline_%s%s.csv" % (date, "_" + "_".join(ONLY) if ONLY else "")), "w") as fh:
    fh.write("classifier,white_found,pink_found,train_s,classify_s_per_Mpx,pipeline_s_per_tile\n")
    for r in rows:
        fh.write("%s,%d,%d,%.4f,%.3f,%.3f\n" % r)
print("Saved predictions for 08_evaluate.py and", os.path.join(OUT, "pipeline_%s.csv" % date))
