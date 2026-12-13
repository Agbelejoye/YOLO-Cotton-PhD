#!/usr/bin/env python3
#===================================================
# 16_training_points_check.py  (Do the training points agree with each other?)
#
#   RUN with the OLD project's python:   python3 scripts/16_training_points_check.py
#
#   Checks on training_points.csv (+ the 22 Aug calibration points):
#   1. points per class, and exact duplicates
#   2. SUSPECT points: a point whose own class disagrees with what a model trained WITHOUT it
#      says (leave-one-out logistic regression, P(own class) < 0.2) -> probably mislabelled or
#      a mixed pixel (half petal, half leaf)  -> look at it again in GIMP
#   3. how far each class's colour is from the others (overlap pink/white/soil)
#   4. how different the 22 Aug calibration points are from the base points (day shift)
#   Writes results/training_check/suspect_points.csv
#===================================================
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "training_check"); os.makedirs(OUT, exist_ok=True)
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import TRAIN_CSV
from logistic_regression import make_features
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import warnings; warnings.filterwarnings("ignore")
NAMES = ["soil", "leaves", "shadow", "pink", "white"]

d = np.loadtxt(TRAIN_CSV, delimiter=",", skiprows=1).astype(int)
RGB, y = d[:, :3], d[:, 3]
F = make_features(RGB[:, 0], RGB[:, 1], RGB[:, 2]).reshape(-1, 6).astype(float)
print("1. points per class:", {NAMES[k]: int((y == k).sum()) for k in range(5)})
u, cnt = np.unique(d, axis=0, return_counts=True)
print("   exact duplicate rows:", int((cnt > 1).sum()))

sus = []
for i in range(len(y)):
    keep = np.arange(len(y)) != i
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(F[keep], y[keep])
    p = m.predict_proba(F[i:i+1])[0]
    if p[y[i]] < 0.2:
        sus.append((i + 2, RGB[i], NAMES[y[i]], NAMES[int(p.argmax())], p[y[i]]))
print("\n2. SUSPECT points (leave-one-out: P(own class) < 0.2): %d of %d" % (len(sus), len(y)))
for row, rgb, own, said, pr in sus:
    print("   csv line %3d  RGB %-15s labelled %-6s but looks like %-6s (P own = %.2f)" % (row, rgb, own, said, pr))
with open(os.path.join(OUT, "suspect_points.csv"), "w") as fh:
    fh.write("csv_line,R,G,B,label,looks_like,p_own\n")
    for row, rgb, own, said, pr in sus:
        fh.write("%d,%d,%d,%d,%s,%s,%.3f\n" % (row, rgb[0], rgb[1], rgb[2], own, said, pr))

print("\n3. class colour (mean RGB +- sd) and distance between class means:")
M = np.array([RGB[y == k].mean(0) for k in range(5)])
for k in range(5):
    print("   %-6s mean %-18s sd %s" % (NAMES[k], np.round(M[k]).astype(int), np.round(RGB[y == k].std(0)).astype(int)))
for a, b in ((3, 4), (4, 0), (3, 2), (3, 0)):
    print("   %s-%s distance %.0f" % (NAMES[a], NAMES[b], np.linalg.norm(M[a] - M[b])))

cal = os.path.join(OLD_PROJECT, "calibration", "extra_day_08-22.csv")
if os.path.exists(cal):
    c = np.loadtxt(cal, delimiter=",", skiprows=1).astype(int)
    print("\n4. 22 Aug calibration points vs base points (mean RGB shift per class):")
    for k in range(5):
        if (c[:, 3] == k).any():
            print("   %-6s n=%-3d shift %s" % (NAMES[k], int((c[:, 3] == k).sum()), np.round(c[c[:, 3] == k, :3].mean(0) - M[k]).astype(int)))
print("\nSaved", os.path.join(OUT, "suspect_points.csv"))
