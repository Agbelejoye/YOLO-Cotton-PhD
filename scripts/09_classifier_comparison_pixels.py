#!/usr/bin/env python3
#===================================================
# 09_classifier_comparison_pixels.py  (Experiment 1: which CLASSIFIER, on the labelled pixels?)
#
#   RUN with the OLD project's python:   python3 scripts/09_classifier_comparison_pixels.py
#
#   Same classifiers and settings as the course example sklearn_classifiers.py (lecture notes, Sec. 1.4):
#     - the SAME 10 classifiers with the SAME settings as his list,
#     - multi_run: rtrain = 0.7, run = 50 random stratified splits (random_state = 0..49),
#     - record Acc.(mean, std) and E-time.
#   Changed ONLY what our problem needs, identically for every classifier:
#     - data  = our 361 GIMP pixels, features [R,G,B,R-G,R-B,G-B] (25 Aug model = base points only)
#     - every classifier gets the same StandardScaler in front (our pipeline already does this)
#     - besides accuracy we record what matters for flowers: pink recall, white recall,
#       flower recall (pink+white found as any flower), flower precision, false flower pixels,
#       training time, and prediction time per million pixels (a full image = 50 Mpx).
#   Writes results/classifiers/pixel_comparison.csv
#===================================================
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "classifiers"); os.makedirs(OUT, exist_ok=True)
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import TRAIN_CSV
from logistic_regression import load_training_classes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
import warnings; warnings.filterwarnings("ignore")

#--- the 10 classifiers (same settings as sklearn_classifiers.py) ---
classifiers = [
    LogisticRegression(max_iter=1000),
    KNeighborsClassifier(5),
    SVC(kernel="linear", C=0.5),
    SVC(gamma=2, C=1),
    RandomForestClassifier(max_depth=5, n_estimators=50, max_features=1),
    MLPClassifier(hidden_layer_sizes=[100], activation="logistic", alpha=0.5, max_iter=1000),
    AdaBoostClassifier(),
    GaussianNB(),
    QuadraticDiscriminantAnalysis(),
    GaussianProcessClassifier(),
]
names = ["Logistic-Regr", "KNeighbors-5", "SVC-Linear", "SVC-RBF", "Random-Forest",
         "MLPClassifier", "AdaBoost", "Naive-Bayes", "QDA", "Gaussian-Proc"]
rtrain, run = 0.7, 50
PINK, WHITE = 3, 4

X, y = load_training_classes(TRAIN_CSV, None)
X = X.astype(float)
print("DATA: N, d, nclass =", X.shape[0], X.shape[1], len(set(y)), "| per class:", np.bincount(y))

#--- one million realistic pixels (from a 25 Aug test tile) to time prediction ---
import cv2, glob
tile = cv2.imread(sorted(glob.glob(os.path.join(RESULTS, "test_set", "8.25.25", "tile_*.png")))[0])[..., ::-1].astype(float)
px = tile.reshape(-1, 3); px = px[np.random.default_rng(0).integers(0, len(px), 1_000_000)]
Xpx = np.column_stack([px, px[:, 0] - px[:, 1], px[:, 0] - px[:, 2], px[:, 1] - px[:, 2]])

RUNS = {}
def multi_run(clf):
    acc, rp, rw, rf, pf, fp, ttrain = [], [], [], [], [], [], []
    for it in range(run):
        Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=rtrain, random_state=it, stratify=y)
        model = make_pipeline(StandardScaler(), clf)
        t0 = time.time(); model.fit(Xtr, ytr); ttrain.append(time.time() - t0)
        yp = model.predict(Xte)
        acc.append(np.mean(yp == yte))
        rp.append(np.mean(yp[yte == PINK] == PINK)); rw.append(np.mean(yp[yte == WHITE] == WHITE))
        true_f = np.isin(yte, [PINK, WHITE]); pred_f = np.isin(yp, [PINK, WHITE])
        rf.append(np.mean(pred_f[true_f]))                                   # flower pixels kept as flower
        pf.append(np.sum(pred_f & true_f) / max(np.sum(pred_f), 1))           # predicted flower that is flower
        fp.append(np.sum(pred_f & ~true_f))                                  # soil/leaf/shadow called flower
    model = make_pipeline(StandardScaler(), clf).fit(X, y)                   # final model on all points
    t0 = time.time(); model.predict(Xpx); tpred = time.time() - t0
    RUNS[clf.__class__.__name__ + str(len(RUNS))] = (np.array(acc), np.array(rf))   # per-split values, for the paired test
    return [100*np.mean(acc), 100*np.std(acc), 100*np.mean(rp), 100*np.mean(rw), 100*np.mean(rf),
            100*np.mean(pf), np.mean(fp), np.mean(ttrain), tpred]

print("====== Comparison: Scikit-learn Classifiers (rtrain=%.1f, run=%d) ======" % (rtrain, run))
print("%-14s %-15s %7s %7s %7s %7s %7s %8s %9s %10s" % ("classifier", "Acc(mean,std)", "Pink-R", "White-R",
      "Flow-R", "Flow-P", "FP/run", "train-s", "pred s/Mpx", "full img s"))
rows = []
for name, clf in zip(names, classifiers):
    r = multi_run(clf)
    rows.append([name] + r)
    print("%-14s (%5.2f,%4.2f)%%  %6.1f%% %6.1f%% %6.1f%% %6.1f%% %7.2f %8.4f %9.3f %10.1f"
          % (name, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[8] * 50.3))
with open(os.path.join(OUT, "pixel_comparison.csv"), "w") as fh:
    fh.write("classifier,acc_mean,acc_std,pink_recall,white_recall,flower_recall,flower_precision,"
             "false_flower_pixels_per_run,train_time_s,predict_s_per_Mpx,predict_s_full_image\n")
    for r in rows:
        fh.write("%s,%.2f,%.2f,%.1f,%.1f,%.1f,%.1f,%.2f,%.4f,%.3f,%.1f\n" % tuple(r[:10] + [r[9] * 50.3]))
#--- is any classifier REALLY different from logistic regression? paired Wilcoxon test on the
#    same 50 splits (each split is used by every classifier, so the differences are paired) ---
from scipy.stats import wilcoxon
keys = list(RUNS); base_acc, base_rf = RUNS[keys[0]]
print("-" * 100); print("Paired test vs Logistic-Regr over the same %d splits (p < 0.05 = a real difference):" % run)
for name, k in zip(names[1:], keys[1:]):
    a, f = RUNS[k]
    pa = wilcoxon(a, base_acc).pvalue if np.any(a != base_acc) else 1.0
    pf_ = wilcoxon(f, base_rf).pvalue if np.any(f != base_rf) else 1.0
    print("  %-14s accuracy diff %+5.2f%% (p=%.3f)   flower-recall diff %+5.2f%% (p=%.3f)"
          % (name, 100*np.mean(a - base_acc), pa, 100*np.mean(f - base_rf), pf_))
best = max(rows, key=lambda r: r[1])
print("-" * 100); print("Best accuracy: %s (%.2f%%)" % (best[0], best[1]))
print("Saved", os.path.join(OUT, "pixel_comparison.csv"))
