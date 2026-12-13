#!/usr/bin/env python3
#===================================================
# 22_dryad_final_scores.py  (All methods on the authors' own labels, scored the same way)
#
#   RUN:  .venv/bin/python scripts/22_dryad_final_scores.py      (after 19b and 21)
#
#   - Their labels mark WHITE flowers only, so ours is scored on its WHITE detections.
#   - A hit = within 1.2 x the session's median flower box, one-to-one. Also checked at 0.8 and 2.0.
#   - YOLO: their exact settings, and the size + cut-off chosen on their VALIDATION sessions only.
#   - Patches of one photo are not independent, so the 95% intervals resample whole PHOTOS
#     (there are only ~10 per session: the intervals will be wide, and that is the honest answer).
#   - The 2 calibration photos of each session are left out for every method.
#   - Counting: mean absolute error per patch and correlation with the true count.
#   Writes results/dryad/final_scores.csv and inspect/our_pink_detections.jpg
#===================================================
import os, sys, glob, re, itertools
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
OUT = os.path.join(RESULTS, "dryad"); SESS = DRYAD_TEST + DRYAD_VAL
SIZES = [512, 720, 1152, 1376]; CONFS = [0.10, 0.15, 0.25, 0.35, 0.50, 0.60]
rng = np.random.default_rng(2026)
CAL = {}
for l in open(os.path.join(OUT, "calib_parents.txt")):
    a, b = l.split(); CAL.setdefault(a, []).append(b)

def parent(n):
    return re.sub(r"^p\d+_", "", n)

def rows(p):
    return [l.strip().split(",") for l in open(p).readlines()[1:] if l.strip()]

GT, RAD = {}, {}
for s in SESS:
    GT[s] = {}; side = []
    for l in sorted(glob.glob(os.path.join(DRYAD, s, "labels", "*.txt"))):
        n = os.path.basename(l)[:-4]; im = os.path.join(DRYAD, s, "images", n + ".JPG")
        if not os.path.exists(im):
            continue
        H, W = cv2.imread(im).shape[:2]; b = [(float(r.split()[1])*W, float(r.split()[2])*H) for r in open(l) if r.strip()]
        side += [np.sqrt(float(r.split()[3])*W*float(r.split()[4])*H) for r in open(l) if r.strip()]
        if parent(n) not in CAL[s]:
            GT[s][n] = b
    RAD[s] = float(np.median(side))

def yolo(z, c):
    return lambda s, n: [(float(r[0]), float(r[1])) for r in rows(os.path.join(OUT, s, "pred_yolo_%d" % z, n + ".csv")) if float(r[3]) >= c]

def ours(level):
    return lambda s, n: [(float(r[0]), float(r[1])) for r in rows(os.path.join(OUT, s, "pred_" + level, n + ".csv")) if r[2] == "white"]

def hybrid(a, y):
    def f(s, n):
        out = a(s, n); m = 15 * RAD[s] * 1.2 / 30
        for x, q in y(s, n):
            if all(np.hypot(x - u, q - v) > m for u, v in out):
                out.append((x, q))
        return out
    return f

def table(ss, pred, rf=1.2):
    """rows: photo id, real, predicted, hits"""
    R = []
    for s in ss:
        for n, g in GT[s].items():
            p = pred(s, n); h = 0
            if g and p:
                D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); a, c = linear_sum_assignment(D); h = int((D[a, c] <= rf * RAD[s]).sum())
            R.append((s + parent(n), len(g), len(p), h))
    return R

def prf(R):
    n = sum(r[1] for r in R); p = sum(r[2] for r in R); h = sum(r[3] for r in R); a = h / max(n, 1); b = h / max(p, 1)
    return a, b, (2*a*b/(a+b) if a+b else 0)

def boot(R, S=None):
    ph = sorted(set(r[0] for r in R)); by = {k: [r for r in R if r[0] == k] for k in ph}; by2 = {k: [r for r in S if r[0] == k] for k in ph} if S else None; v = []
    for _ in range(1000):
        pick = [ph[i] for i in rng.integers(0, len(ph), len(ph))]
        F = prf([r for k in pick for r in by[k]])[2]
        v.append(F if S is None else prf([r for k in pick for r in by2[k]])[2] - F)
    return np.percentile(v, [2.5, 97.5])

best = max(itertools.product(SIZES, CONFS), key=lambda q: prf(table(DRYAD_VAL, yolo(*q)))[2])
Y = yolo(*best); print("YOLO chosen on their validation sessions: imgsz %d, conf %.2f" % best)
METHODS = [("YOLO their exact settings (1376, 0.50)", yolo(1376, .50)), ("YOLO native size (1152, 0.50)", yolo(1152, .50)),
           ("YOLO training size (720, 0.25)", yolo(720, .25)), ("YOLO chosen on validation", Y),
           ("Ours L0 as-is (no help)", ours("L0")), ("Ours L1 colour gain (no marking)", ours("L1")),
           ("Ours L2 calibrated on 2 photos", ours("L2")), ("Ours L3 retrained on their training data", ours("L3")),
           ("Hybrid L3 + YOLO chosen size conf .25", hybrid(ours("L3"), yolo(best[0], .25)))]
lines = ["group,method,patches,real,predicted,hits,recall,precision,F1,F1_lo,F1_hi,MAE,count_r,F1_r0.8,F1_r2.0"]
for group, ss in (("TEST 2018 (held out)", DRYAD_TEST), ("VAL 2016", ["2016-08-26"]), ("VAL active_5 (2021)", ["active_5"])):
    print("\n%s: %d patches, %d flowers" % (group, sum(len(GT[s]) for s in ss), sum(len(v) for s in ss for v in GT[s].values())))
    print("  %-44s %4s %4s %5s %-13s %5s %5s | F1 at radius 0.8x / 2x" % ("method", "R", "P", "F1", "95% (photos)", "MAE", "r"))
    for name, f in METHODS:
        T = table(ss, f); r, p, F = prf(T); lo, hi = boot(T); e = np.array([(t[1], t[2]) for t in T], float); mae = np.abs(e[:, 0]-e[:, 1]).mean()
        cc = np.corrcoef(e.T)[0, 1] if e[:, 1].std() > 0 else np.nan; f8 = prf(table(ss, f, .8))[2]; f2 = prf(table(ss, f, 2.))[2]
        print("  %-44s %3.0f%% %3.0f%% %5.2f [%.2f-%.2f]   %5.2f %5.2f | %.2f / %.2f" % (name, 100*r, 100*p, F, lo, hi, mae, cc, f8, f2))
        lines.append("%s,%s,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f" % (group, name, len(T), e[:, 0].sum(), e[:, 1].sum(), sum(t[3] for t in T), r, p, F, lo, hi, mae, cc, f8, f2))
open(os.path.join(OUT, "final_scores.csv"), "w").write("\n".join(lines) + "\n")

print("\nPaired (same photos resampled): difference in F1, method - YOLO chosen on validation")
for group, ss in (("TEST 2018", DRYAD_TEST), ("VAL 2016", ["2016-08-26"]), ("VAL active_5", ["active_5"])):
    A = table(ss, Y)
    for name, f in METHODS[4:]:
        B = table(ss, f); lo, hi = boot(A, B)
        print("  %-13s %-44s %+.3f [%+.3f, %+.3f]" % (group, name, prf(B)[2]-prf(A)[2], lo, hi))

#--- our PINK detections: their labels cannot judge these, so look at them by eye ---
cr = []
for s in SESS:
    for n in GT[s]:
        for r in rows(os.path.join(OUT, s, "pred_L0", n + ".csv")):
            if r[2] == "pink":
                cr.append((s, n, float(r[0]), float(r[1])))
print("\nOur L0 pink detections on their images:", len(cr), {s: sum(c[0] == s for c in cr) for s in SESS})
if cr:
    pick = [cr[i] for i in rng.choice(len(cr), min(48, len(cr)), replace=False)]; T = []
    for s, n, x, y in pick:
        I = cv2.imread(os.path.join(DRYAD, s, "images", n + ".JPG")); H, W = I.shape[:2]; a, b = max(0, int(x)-32), max(0, int(y)-32)
        T.append(cv2.resize(I[b:min(H, b+64), a:min(W, a+64)], (120, 120), interpolation=cv2.INTER_NEAREST))
    while len(T) % 12:
        T.append(np.zeros((120, 120, 3), np.uint8))
    cv2.imwrite(os.path.join(OUT, "inspect", "our_pink_detections.jpg"), np.vstack([np.hstack(T[i:i+12]) for i in range(0, len(T), 12)]))
print("Saved", os.path.join(OUT, "final_scores.csv"))
