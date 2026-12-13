#!/usr/bin/env python3
#===================================================
# 34_dryad_transfer.py  (does QDA-for-pink, or the new rules, TRANSFER to another dataset?)
#
#   RUN:  /usr/bin/python3 scripts/34_dryad_transfer.py
#   The authors' own annotated images (Dryad), never used for any of our choices. Base training points
#   only, our limits unchanged (= "Ours as-is" in 19a/22). Their labels mark WHITE flowers only, so:
#     white F1      = white detections vs their boxes (match radius as in 19b)
#     pinks / image = pink detections per image (by eye, 19-24: mostly red-clay soil -> lower is better)
#   Methods: LR current | LR + QDA pink (PINK_FROZEN) | new rules (RULES_FROZEN, CHOSEN) | QDA alone
#   Writes results/dryad/transfer.csv
#===================================================
import os, sys, csv, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *

GROUPS = [("TEST 2018", DRYAD_TEST), ("VAL 2016", ["2016-08-26"]), ("VAL active_5", ["active_5"])]
X, y = load_training_classes(TRAIN_CSV, None); X = X.astype(float); MEANS = class_color_means(TRAIN_CSV, None)
Dm = dict(X=X, y=y)
rules = [json.loads(l.split(": ", 1)[1]) for l in open(os.path.join(RESULTS, "test_set", "RULES_FROZEN.txt")) if l.startswith("CHOSEN")][0]
pinkq = [json.loads(l) for l in open(os.path.join(RESULTS, "test_set", "PINK_FROZEN.txt")) if l.startswith("{")][0]
M = {"LR": lr_model(Dm), "LRq": lrq_model(Dm), "QDA": make_clf("QDA", FROZEN["QDA"][0]).fit(X, y)}
NEW = dict(DEFAULT); NEW.update({k: v for k, v in rules.items() if k in DEFAULT}); NEW["patch"] = False
CUR = dict(DEFAULT); CUR["patch"] = False

def gt_boxes(s):
    G = {}
    for l in sorted(glob.glob(os.path.join(DRYAD, s, "labels", "*.txt"))):
        im = os.path.join(DRYAD, s, "images", os.path.basename(l)[:-4] + ".JPG")
        if os.path.exists(im):
            G[im] = l
    return G

res = {}
for gname, ss in GROUPS:
    for s in ss:
        for im, l in gt_boxes(s).items():
            BGR = cv2.imread(im); H, W = BGR.shape[:2]
            DATA = cv2.cvtColor(BGR, cv2.COLOR_BGR2RGB).astype(np.int32)
            keys = (DATA[..., 0] << 16) | (DATA[..., 1] << 8) | DATA[..., 2]
            U, inv = np.unique(keys.ravel(), return_inverse=True)
            t = dict(DATA=DATA, idx=inv.reshape(H, W).astype(np.int32))
            b = [r.split() for r in open(l) if r.strip()]
            g = [(float(r[1]) * W, float(r[2]) * H) for r in b]
            rad = 1.2 * np.median([np.sqrt(float(r[3]) * W * float(r[4]) * H) for r in b]) if b else 30
            P = {k: colour_P5(m, U) for k, m in M.items()}
            cur = pipe(t, P["LR"], MEANS, CUR)
            # QDA pink exactly as in 30b: QDA with the PINK_FROZEN rule -> its pink detections
            Pp, Pw = P["QDA"][:, 3], P["QDA"][:, 4]
            qa = run_tile(t, Pp, Pw, pinkq["rule"], DEFAULT_CLEAN, MEANS)
            qpink = [d for d in qa if d[2] == "pink"]
            qall = run_tile(t, Pp, Pw, FROZEN["QDA"][1], DEFAULT_CLEAN, MEANS)
            new = pipe(t, P[rules["clf"]], MEANS, NEW)
            meth = {"LR current": cur, "LR + QDA pink": pink_combo(cur, qpink, pinkq["how"]), "New rules (chosen)": new, "QDA alone": qall}
            for m, p in meth.items():
                pw = [d[:2] for d in p if d[2] == "white"]; h = 0
                if g and pw:
                    Dd = np.linalg.norm(np.array(g)[:, None] - np.array(pw)[None], axis=2); a, c = linear_sum_assignment(Dd); h = int((Dd[a, c] <= rad).sum())
                r = res.setdefault((gname, m), np.zeros(5)); r += [len(g), len(pw), h, sum(d[2] == "pink" for d in p), 1]
        print(s, "done", flush=True)
with open(os.path.join(RESULTS, "dryad", "transfer.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["group", "method", "images", "real_white", "pred_white", "hits", "white_recall", "white_precision", "white_F1", "pink_detections", "pinks_per_image"])
    for (gname, m), (n, p, h, pk, k) in res.items():
        F = 2 * h / max(n + p, 1)
        w.writerow([gname, m, int(k), int(n), int(p), int(h), "%.3f" % (h / max(n, 1)), "%.3f" % (h / max(p, 1)), "%.3f" % F, int(pk), "%.2f" % (pk / k)])
        print("%-13s %-20s white F1 %.3f (R %.2f P %.2f) | pinks per image %.2f" % (gname, m, F, h / max(n, 1), h / max(p, 1), pk / k))
print("Saved", os.path.join(RESULTS, "dryad", "transfer.csv"))
