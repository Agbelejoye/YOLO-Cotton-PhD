#!/usr/bin/env python3
#===================================================
# 04_same_flower_two_images.py  (Is it one flower or two? Matching detections across overlapping images)
#
#   RUN:  .venv/bin/python scripts/04_same_flower_two_images.py S1040917.JPG S1041097.JPG day_08-25
#
#   Why image matching and not the Pix4D model: the Pix4D projects on the drive were
#   solved without ground control; their camera heights are ~2x the drone's own
#   altitude log, and 8.25.25 is split into 2 blocks. So we match the two photos
#   DIRECTLY instead:
#   1. SIFT key points are found in both images (at 1/4 size) and matched; RANSAC
#      finds the homography H that maps image A onto image B (canopy ~ a flat sheet
#      seen from 9-10 m; leftover parallax is a few cm).
#   2. Every YOLO flower of A (03_yolo_baseline.py, conf >= 0.5) is moved into B with H.
#   3. A flower of A and a flower of B closer than MATCH_PX = the same flower
#      (one-to-one, Hungarian matching). Only the area seen by BOTH images is used.
#   4. From n_A, n_B and the matches m:
#        naive total     n_A + n_B          (what adding the two images would say)
#        unique flowers  n_A + n_B - m      (each flower once)
#        Lincoln-Petersen  N = n_A * n_B / m   (capture-recapture: also estimates the
#        flowers NEITHER detection found);  detection rate  p_A = m / n_B,  p_B = m / n_A
#   Writes results/same_flower/<A>_<B>.csv and .png
#===================================================
import os, sys
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

A, B = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("S1040917.JPG", "S1041097.JPG")
day = sys.argv[3] if len(sys.argv) > 3 else "day_08-25"
SCALE = 4             # images are matched at 1/4 size (2048 x 1536) for speed
MATCH_PX = 70         # full-size pixels: ~13-15 cm on the ground (a flower is ~4-7 cm)
EDGE = 150            # ignore flowers within 150 px of B's border (half-visible there)
out = os.path.join(RESULTS, "same_flower"); os.makedirs(out, exist_ok=True)

def load(img):
    return cv2.imread(os.path.join(OLD_PROJECT, "IMAGES/by_day", day, img))

def flowers(img):
    d = np.loadtxt(os.path.join(RESULTS, "yolo_baseline", "detections_%s.csv" % img[:-4]), delimiter=",", skiprows=1, ndmin=2)
    d = d[d[:, 4] >= YOLO_MIN_CONF]
    return np.column_stack([(d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2])

imA, imB = load(A), load(B)
gA = cv2.cvtColor(cv2.resize(imA, None, fx=1/SCALE, fy=1/SCALE), cv2.COLOR_BGR2GRAY)
gB = cv2.cvtColor(cv2.resize(imB, None, fx=1/SCALE, fy=1/SCALE), cv2.COLOR_BGR2GRAY)
sift = cv2.SIFT_create(8000)
kA, dA = sift.detectAndCompute(gA, None); kB, dB = sift.detectAndCompute(gB, None)
good = [m for m, n in cv2.BFMatcher().knnMatch(dA, dB, k=2) if m.distance < 0.75 * n.distance]   # Lowe ratio test
pA = np.float32([kA[m.queryIdx].pt for m in good]) * SCALE
pB = np.float32([kB[m.trainIdx].pt for m in good]) * SCALE
H, inl = cv2.findHomography(pA, pB, cv2.RANSAC, 12.0)
print("SIFT matches %d, RANSAC inliers %d" % (len(good), int(inl.sum())))
MIN_INLIERS = 100     # fewer = the two images share too little ground for a trustworthy mapping
if H is None or int(inl.sum()) < MIN_INLIERS:
    print("Too few consistent key points (< %d): these two images do not overlap enough to match flowers. Stopping." % MIN_INLIERS)
    sys.exit(0)

fA, fB = flowers(A), flowers(B)
h, w = imB.shape[:2]
fA_in_B = cv2.perspectiveTransform(fA.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
Hinv = np.linalg.inv(H)
fB_in_A = cv2.perspectiveTransform(fB.reshape(-1, 1, 2).astype(np.float64), Hinv).reshape(-1, 2)
inside = lambda p, W, Hh: (p[:, 0] > EDGE) & (p[:, 0] < W - EDGE) & (p[:, 1] > EDGE) & (p[:, 1] < Hh - EDGE)
keepA = inside(fA_in_B, w, h) & inside(fA, w, h)          # A flowers that B also sees well
keepB = inside(fB_in_A, w, h) & inside(fB, w, h)          # B flowers that A also sees well
a, b = fA_in_B[keepA], fB[keepB]

D = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2) if len(a) and len(b) else np.zeros((0, 0))
r, c = linear_sum_assignment(D) if D.size else ([], [])
pairs = [(i, j, D[i, j]) for i, j in zip(r, c) if D[i, j] <= MATCH_PX]
nA, nB, m = len(a), len(b), len(pairs)
N_lp = nA * nB / m if m else float("nan")
print("In the shared area: image A %s %d flowers | image B %s %d flowers | same flower in both: %d" % (A, nA, B, nB, m))
print("Naive sum %d -> unique flowers %d  (%.0f%% of the naive sum was double counting)" % (nA + nB, nA + nB - m, 100.0 * m / max(nA + nB, 1)))
print("Lincoln-Petersen estimate of all (white) flowers there: %.1f | detection rate A %.0f%%, B %.0f%%" % (N_lp, 100.0 * m / max(nB, 1), 100.0 * m / max(nA, 1)))
if pairs:
    print("matched flowers lie %.0f px apart (median) after mapping" % np.median([p[2] for p in pairs]))

with open(os.path.join(out, "%s_%s.csv" % (A[:-4], B[:-4])), "w") as fh:
    fh.write("n_A,n_B,matched,naive_sum,unique,lincoln_petersen,p_A,p_B,match_px,sift_inliers\n")
    fh.write("%d,%d,%d,%d,%d,%.1f,%.3f,%.3f,%d,%d\n" % (nA, nB, m, nA + nB, nA + nB - m, N_lp, m / max(nB, 1), m / max(nA, 1), MATCH_PX, int(inl.sum())))

#--- picture: image B (1/4 size), A's flowers moved into B (blue rings), B's flowers (orange dots) ---
vis = cv2.resize(imB, None, fx=1/SCALE, fy=1/SCALE)
for p in a:
    cv2.circle(vis, tuple(int(v / SCALE) for v in p), 9, (255, 120, 0), 2)
for p in b:
    cv2.circle(vis, tuple(int(v / SCALE) for v in p), 4, (0, 140, 255), -1)
for i, j, _ in pairs:
    cv2.line(vis, tuple(int(v / SCALE) for v in a[i]), tuple(int(v / SCALE) for v in b[j]), (0, 255, 0), 2)
cv2.putText(vis, "blue ring = %s flower moved into this image, orange dot = %s flower, green = same flower (%d)" % (A[:-4], B[:-4], m),
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.imwrite(os.path.join(out, "%s_%s.png" % (A[:-4], B[:-4])), vis)
print("Saved to", out)
