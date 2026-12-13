#!/usr/bin/env python3
#===================================================
# 31_loss_audit.py  (WHERE are real flowers lost, and WHAT are the false detections? all 90 marked tiles)
#
#   RUN:  /usr/bin/python3 scripts/31_loss_audit.py
#   1. Checks that flex_common.pipe with the default rules gives EXACTLY the saved outputs of the
#      current pipeline (old tiles: pred_LR-0.6; new tiles: recomputed as in 07a).
#   2. For every real flower ours misses, finds the FIRST stage where it disappears (within 10 px of the mark):
#        not flower colour (classifier) -> confidence gate -> plant-area ROI -> opening -> size -> colour rule
#        -> shape -> final soil check -> survives but merged/away from the mark -> found but wrong colour
#   3. Every false detection: wrong colour of a real flower / second piece of a real flower / not a flower,
#      with its mean colour; and whether YOLO (512, conf >= 0.25) recovers each missed white.
#   Writes results/audit/loss_by_stage.csv, false_detections.csv, missed_flowers.csv
#===================================================
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *

OUT = os.path.join(RESULTS, "audit"); os.makedirs(OUT, exist_ok=True)
R_IN = 10
def has(mask, x, y, r=R_IN):
    H, W = mask.shape; x0, x1, y0, y1 = max(0, int(x) - r), min(W, int(x) + r + 1), max(0, int(y) - r), min(H, int(y) + r + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return bool(mask[y0:y1, x0:x1][(xx - x) ** 2 + (yy - y) ** 2 <= r * r].any())

def match(g, p):                               # one-to-one within 30 px; returns dict gt index -> pred index
    if not g or not p:
        return {}
    D = np.linalg.norm(np.array([q[:2] for q in g])[:, None] - np.array([q[:2] for q in p])[None], axis=2)
    r, c = linear_sum_assignment(D)
    return {int(i): int(j) for i, j in zip(r, c) if D[i, j] <= MATCH_PX}

LOSS, MISS, FALSE = {}, [], []
check_bad = 0
for date, folder, kind in ALL_SETS:
    D = load_set(date, folder); P5 = colour_P5(lr_model(D), D["U"])
    yolo_dir = os.path.join(TUNING, "yolo", date, "512") if kind == "old" else os.path.join(RESULTS, "test_set", folder, "yolo_512")
    for t in D["T"]:
        pred, st = pipe(t, P5, D["MEANS"], DEFAULT, D["PATCH"], stages=True)
        if kind == "old":                       # exactness check against the saved pipeline output
            saved = [(float(r[0]), float(r[1]), r[2]) for r in rows(os.path.join(RESULTS, "test_set", date, "pred_LR-0.6", t["name"] + ".csv"))]
            same = len(saved) == len(pred) and all(abs(a[0] - b[0]) < 0.2 and abs(a[1] - b[1]) < 0.2 and a[2] == b[2] for a, b in zip(sorted(saved), sorted(pred)))
            check_bad += not same
        Y = [(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(yolo_dir, t["name"] + ".csv")) if float(r[3]) >= 0.25]
        C, FP_ = st["CLASSMAP"], st["FPROB"]
        g = t["gt"]
        used = set()
        for cls in ("white", "pink"):
            gi = [i for i, q in enumerate(g) if q[2] == cls]; pi = [j for j, q in enumerate(pred) if q[2] == cls]
            m = match([g[i] for i in gi], [pred[j] for j in pi])
            other = [q for q in pred if q[2] != cls]
            for k, i in enumerate(gi):
                x, y, _ = g[i]
                if k in m:
                    stage = "found"; used.add(pi[m[k]])
                else:
                    cid = 4 if cls == "white" else 3
                    if not has((C == 3) | (C == 4), x, y):          stage = "a classifier: not flower colour"
                    elif not has(((C == 3) | (C == 4)) & (FP_ >= 0.6), x, y): stage = "b confidence gate (0.6)"
                    elif not has(st["1_raw"], x, y):                  stage = "c plant-area ROI"
                    elif not has(st["3_opened"], x, y):               stage = "d opening"
                    elif not has(st["4_conncomp"], x, y):
                        n_, lab_, sts_, _ = cv2.connectedComponentsWithStats(st["3_opened"].astype(np.uint8), connectivity=8)
                        ids = set(lab_[max(0, int(y) - R_IN):int(y) + R_IN + 1, max(0, int(x) - R_IN):int(x) + R_IN + 1].ravel()) - {0}
                        big = max(sts_[j, 4] for j in ids) if ids else 0
                        stage = "e size (< %d px)" % MIN_FLOWER_AREA if big < MIN_FLOWER_AREA else "f colour rule"
                    elif not has(st["5_shape"], x, y):                stage = "g shape"
                    elif not has(st["6_fp"], x, y) and not has(st["final"], x, y): stage = "h final soil check"
                    elif any(np.hypot(x - a, y - b) <= MATCH_PX for a, b, _ in other): stage = "j found, wrong colour"
                    else:                                             stage = "i merged / centre too far"
                yolo = cls == "white" and any(np.hypot(x - a, y - b) <= 15 for a, b, _ in Y)
                LOSS.setdefault((kind, date, cls, stage), [0, 0]); LOSS[kind, date, cls, stage][0] += 1; LOSS[kind, date, cls, stage][1] += yolo
                if stage != "found":
                    MISS.append([kind, date, t["name"], cls, "%.0f" % x, "%.0f" % y, stage, int(yolo)])
        for j, q in enumerate(pred):
            if j in used:
                continue
            near_other = any(np.hypot(q[0] - a, q[1] - b) <= MATCH_PX for a, b, c in g if c != q[2])
            near_same = any(np.hypot(q[0] - a, q[1] - b) <= MATCH_PX for a, b, c in g if c == q[2])
            why = "wrong colour of a real flower" if near_other else ("second piece of a real flower" if near_same else "not a flower")
            px = t["DATA"][max(0, int(q[1]) - 3):int(q[1]) + 4, max(0, int(q[0]) - 3):int(q[0]) + 4].reshape(-1, 3).mean(0)
            FALSE.append([kind, date, t["name"], q[2], "%.0f" % q[0], "%.0f" % q[1], why] + ["%.0f" % v for v in px])
    print(folder, "done", flush=True)

print("exactness check: %d old tiles differ from the saved pipeline output" % check_bad)
with open(os.path.join(OUT, "loss_by_stage.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["tiles", "date", "class", "stage", "flowers", "of_them_YOLO_finds"])
    for k in sorted(LOSS):
        w.writerow(list(k) + LOSS[k])
with open(os.path.join(OUT, "missed_flowers.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["tiles", "date", "tile", "class", "x", "y", "stage", "YOLO_finds"]); w.writerows(MISS)
with open(os.path.join(OUT, "false_detections.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["tiles", "date", "tile", "said", "x", "y", "what", "R", "G", "B"]); w.writerows(FALSE)
print("Saved in", OUT)
