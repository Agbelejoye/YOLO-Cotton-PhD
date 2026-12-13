#!/usr/bin/env python3
#===================================================
# 18_paired_test.py  (Is method B REALLY better than method A? paired bootstrap over tiles)
#
#   RUN:  .venv/bin/python scripts/18_paired_test.py pred_ours pred_hybrid 8.25.25 8.22.25
#
#   The same tiles are resampled for both methods (2000 times), so the difference in F1
#   (all flowers) is paired. If the 95% interval of the difference is above 0, B is better.
#===================================================
import os, sys, glob
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
A, B = sys.argv[1], sys.argv[2]; dates = sys.argv[3:] or ["8.25.25", "8.22.25"]
rng = np.random.default_rng(2026)

def rows(p):
    return [l.strip().split(",") for l in open(p).readlines()[1:] if l.strip()] if os.path.exists(p) else []

def counts(folder, sub, n):
    g = [(float(r[0]), float(r[1])) for r in rows(os.path.join(folder, "labels", n))]
    p = [(float(r[0]), float(r[1])) for r in rows(os.path.join(folder, sub, n))]
    h = 0
    if g and p:
        D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); r, c = linear_sum_assignment(D); h = int((D[r, c] <= 30).sum())
    return len(g), len(p), h

T = []
for d in dates:
    f = os.path.join(RESULTS, "test_set", d)
    for lab in sorted(glob.glob(os.path.join(f, "labels", "*.csv"))):
        n = os.path.basename(lab); T.append((counts(f, A, n), counts(f, B, n)))
T = np.array(T, float)                          # tiles x method x (real, pred, hit)

def f1(x):
    R = x[2] / x[0]; P = x[2] / max(x[1], 1); return 2 * P * R / (P + R) if P + R else 0
diff = [f1(T[i, 1].sum(0)) - f1(T[i, 0].sum(0)) for i in (rng.integers(0, len(T), len(T)) for _ in range(2000))]
lo, hi = np.percentile(diff, [2.5, 97.5])
print("%s: F1 %s %.3f -> %s %.3f | difference %+.3f, 95%% interval [%+.3f, %+.3f] (%d tiles) -> %s"
      % (",".join(dates), A, f1(T[:, 0].sum(0)), B, f1(T[:, 1].sum(0)), f1(T[:, 1].sum(0)) - f1(T[:, 0].sum(0)), lo, hi, len(T),
         "B REALLY better" if lo > 0 else ("A really better" if hi < 0 else "no proven difference")))
