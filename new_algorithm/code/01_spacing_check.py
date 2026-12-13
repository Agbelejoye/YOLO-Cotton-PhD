# 01_spacing_check.py  -  how close do real flowers sit, and could YOLO's NMS be removing real flowers?
# Reads the marked tiles (same sets as scripts/46) and the YOLO2 predictions (results/yolo2/colab).
# Writes new_algorithm/results/spacing_check.txt
import os, sys, csv
import numpy as np
sys.path.insert(0, "/Users/mac/Documents/Cotton-PhD-Work/scripts")
from flex_common import *

C = os.path.join(RESULTS, "yolo2", "colab")
def load_preds(f):
    P = {}
    for r in csv.DictReader(open(f)):
        P.setdefault(r["image"][:-4], []).append((float(r["x"]), float(r["y"]), r["class"], float(r["conf"])))
    return P
TEST = load_preds(os.path.join(C, "test_preds.csv")); OOF = load_preds(os.path.join(C, "oof_preds_chosen.csv"))
SETS = [("8.25.25", "new_8.25.25", "test"), ("8.22.25", "new_8.22.25", "test"), ("8.19.25", "new_8.19.25", "test"),
        ("8.25.25", "8.25.25", "old"), ("8.22.25", "8.22.25", "old")]
s, t_, d_ = 26.0, 0.5, None
d_merge = s * (1 - t_) / (1 + t_)                       # two 26 px boxes merge under NMS(IoU 0.5) when closer than this
nn, n_flowers, n_tiles, lost_any, lost_nms = [], 0, 0, 0, 0
for date, folder, kind in SETS:
    D = load_set(date, folder)
    for t in D["T"]:
        g = np.array([[p[0], p[1]] for p in t["gt"]], float).reshape(-1, 2)
        n_tiles += 1; n_flowers += len(g)
        for i in range(len(g)):
            d = np.hypot(*(g - g[i]).T); d[i] = 1e9
            if len(g) > 1: nn.append(d.min())
        key = ("%s_%s" % (folder, t["name"])) if kind == "test" else ("old%s_%s" % (date, t["name"]))
        P = np.array([[a, b] for a, b, c, q in (TEST if kind == "test" else OOF).get(key, [])], float).reshape(-1, 2)
        for i in range(len(g)):                          # real flower with NO prediction (any conf >= 0.05) within 10 px
            if len(P) == 0 or np.hypot(*(P - g[i]).T).min() > 10:
                lost_any += 1
                d = np.hypot(*(g - g[i]).T); d[i] = 1e9
                if len(g) > 1 and d.min() < 2 * d_merge: lost_nms += 1   # ...and another real flower very close by
nn = np.array(nn)
out = []
out.append("tiles %d, marked flowers %d, flowers with a neighbour in the tile %d" % (n_tiles, n_flowers, len(nn)))
out.append("NMS merge distance for 26 px boxes at IoU 0.5: %.1f px" % d_merge)
for r in [5, 8.7, 10, 15, 20, 26, 30]:
    out.append("nearest real neighbour < %4.1f px: %3d flowers (%.1f%%)" % (r, (nn < r).sum(), 100 * (nn < r).mean()))
out.append("median nearest-neighbour distance %.1f px; 10th percentile %.1f px" % (np.median(nn), np.percentile(nn, 10)))
out.append("real flowers with no YOLO2 box at all (conf>=0.05, within 10 px): %d" % lost_any)
out.append("  of these, with another real flower closer than %.1f px: %d" % (2 * d_merge, lost_nms))
open("/Users/mac/Documents/Cotton-PhD-Work/new_algorithm/results/spacing_check.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
