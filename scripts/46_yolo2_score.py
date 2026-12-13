#!/usr/bin/env python3
#===================================================
# 46_yolo2_score.py  (scores the 2-class YOLO trained on Colab (45) on the 50 TEST tiles, here on the Mac,
#                     with the same tiles, marks and one-to-one 30 px matching as every other method)
#
#   RUN:  /usr/bin/python3 scripts/46_yolo2_score.py
#   Needs results/yolo2/colab/: YOLO2_FROZEN.json, test_preds.csv, oof_preds_chosen.csv (copied from Drive cotton_yolo2/results)
#
#   Methods (the way to combine with LR is CHOSEN on the old tiles, with YOLO2's out-of-fold predictions, before the test is scored):
#     YOLO2 alone                       : whites conf >= cut_white, pinks conf >= cut_pink (both frozen on Colab)
#     LR (pink gate 0.8) + YOLO2 whites : like RECOMMENDED, the new YOLO's whites instead of the old YOLO boxes
#     YOLO2 whites + LR pinks           : whites only from YOLO2, pinks only from LR (pink gate 0.8)
#     YOLO2 + extra LR pinks            : everything of YOLO2, plus LR pinks more than 15 px from any YOLO2 flower
#     LR (pink gate 0.8) + YOLO2 all    : everything of LR, plus YOLO2 whites and pinks more than 15 px from LR
#   Reference: RECOMMENDED (LR pink gate 0.8 + YOLO-512 whites conf 0.25), recomputed here on the same tiles.
#   Writes results/yolo2/yolo2_scores.csv, yolo2_per_tile.csv, YOLO2_COMBO_FROZEN.txt
#===================================================
import os, sys, csv, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *

R2 = os.environ.get("YOLO2_OUT", os.path.join(RESULTS, "yolo2")); C = os.environ.get("YOLO2_COLAB", os.path.join(RESULTS, "yolo2", "colab"))
FZ = json.load(open(os.path.join(C, "YOLO2_FROZEN.json"))); CW, CP = FZ["cut_white"], FZ["cut_pink"]
P08 = dict(DEFAULT); P08["Tp"] = 0.8
def load_preds(f):
    P = {}
    for r in csv.DictReader(open(f)):
        P.setdefault(r["image"][:-4], []).append((float(r["x"]), float(r["y"]), r["class"], float(r["conf"])))
    return P
TEST = load_preds(os.path.join(C, "test_preds.csv")); OOF = load_preds(os.path.join(C, "oof_preds_chosen.csv"))
far = lambda d, L, M=15: all(np.hypot(d[0] - a, d[1] - b) > M for a, b, *_ in L)

def methods(p08, y512, y2):
    Y = [(a, b, c) for a, b, c, q in y2 if q >= (CW if c == "white" else CP)]
    Yw = [d for d in Y if d[2] == "white"]; Lp = [d for d in p08 if d[2] == "pink"]
    return {
        "RECOMMENDED: LR (pink gate 0.8) + YOLO-512 whites": merged(p08, y512, 0.25, 15),
        "YOLO2 alone (white + pink)": Y,
        "LR (pink gate 0.8) + YOLO2 whites": p08 + [d for d in Yw if far(d, p08)],
        "YOLO2 whites + LR pinks": Yw + [d for d in Lp if far(d, Yw)],
        "YOLO2 + extra LR pinks": Y + [d for d in Lp if far(d, Y)],
        "LR (pink gate 0.8) + YOLO2 all": p08 + [d for d in Y if far(d, p08)],
    }

SETS = [("8.25.25", "new_8.25.25", "test"), ("8.22.25", "new_8.22.25", "test"), ("8.19.25", "new_8.19.25", "test"),
        ("8.25.25", "8.25.25", "old"), ("8.22.25", "8.22.25", "old")]
PRED, GT, TAG = {}, [], []
for date, folder, kind in SETS:
    D = load_set(date, folder); T = D["T"]
    ydir = os.path.join(RESULTS, "test_set", folder, "yolo_512") if kind == "test" else os.path.join(TUNING, "yolo", date, "512")
    P5 = colour_P5(lr_model(D), D["U"])
    for t in T:
        p08 = pipe(t, P5, D["MEANS"], P08, D["PATCH"])
        y512 = [(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(ydir, t["name"] + ".csv"))]
        key = ("%s_%s" % (folder, t["name"])) if kind == "test" else ("old%s_%s" % (date, t["name"]))
        y2 = (TEST if kind == "test" else OOF).get(key, [])
        for m, P in methods(p08, y512, y2).items():
            PRED.setdefault(m, []).append(P)
        GT.append(t["gt"]); TAG.append((kind, date, t["name"]))
    print(kind, folder, len(T), "tiles", flush=True)
N = len(GT); CL = ("any", "white", "pink")
SC = {m: np.array([[cnt(GT[i], P[i], c) for c in CL] for i in range(N)], float) for m, P in PRED.items()}
REC = "RECOMMENDED: LR (pink gate 0.8) + YOLO-512 whites"
F = lambda a: 2 * a[:, 2].sum() / max(a[:, 0].sum() + a[:, 1].sum(), 1e-9)

# --- choose the combination on the OLD tiles (YOLO2 out-of-fold), same score as on Colab: mean of white and pink F1 over the two days
old = lambda d: np.array([i for i in range(N) if TAG[i][0] == "old" and TAG[i][1] == d])
cand = [m for m in SC if m != REC]
sc_old = {m: np.mean([F(SC[m][old(d), 1]) for d in ("8.22.25", "8.25.25")] + [F(SC[m][old(d), 2]) for d in ("8.22.25", "8.25.25")]) for m in cand}
CHOSEN = max(cand, key=lambda m: sc_old[m])
with open(os.path.join(R2, "YOLO2_COMBO_FROZEN.txt"), "w") as fh:
    fh.write("Chosen on the OLD tiles (YOLO2 out-of-fold predictions) before scoring the test tiles.\n")
    for m in cand: fh.write("%-40s old-tile score %.3f\n" % (m, sc_old[m]))
    fh.write("CHOSEN: %s\n" % CHOSEN)
print(open(os.path.join(R2, "YOLO2_COMBO_FROZEN.txt")).read())

GROUPS = [("test", "25 Aug", ("8.25.25",)), ("test", "22 Aug", ("8.22.25",)), ("test", "19 Aug", ("8.19.25",)),
          ("test", "22 + 25 Aug", ("8.22.25", "8.25.25")), ("test", "All 3 days", ("8.19.25", "8.22.25", "8.25.25")),
          ("old (out-of-fold)", "22 + 25 Aug", ("8.22.25", "8.25.25"))]
rng = np.random.default_rng(2026)
with open(os.path.join(R2, "yolo2_scores.csv"), "w") as fh:
    w = csv.writer(fh)
    w.writerow("tiles,group,method,chosen,class,tiles_n,real,counted,correct,false,missed,precision,recall,F1,F1_lo,F1_hi,F1_minus_REC,diff_lo,diff_hi,MAE,over_tiles".split(","))
    for kind, g, days in GROUPS:
        k = "test" if kind == "test" else "old"
        idx = np.array([i for i in range(N) if TAG[i][0] == k and TAG[i][1] in days]); B = idx[rng.integers(0, len(idx), (2000, len(idx)))]
        for m in SC:
            for j, c in enumerate(CL):
                a = SC[m][idx, j]; r = SC[REC][idx, j]
                fb = [F(SC[m][b, j]) for b in B]; db = [F(SC[m][b, j]) - F(SC[REC][b, j]) for b in B]
                re, co, ok = a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum()
                w.writerow([kind, g, m, "yes" if m == CHOSEN else "", c, len(idx), int(re), int(co), int(ok), int(co - ok), int(re - ok),
                            "%.3f" % (ok / co if co else 0), "%.3f" % (ok / re if re else 0), "%.3f" % F(a), "%.3f" % np.percentile(fb, 2.5), "%.3f" % np.percentile(fb, 97.5),
                            "%+.3f" % (F(a) - F(r)), "%+.3f" % np.percentile(db, 2.5), "%+.3f" % np.percentile(db, 97.5),
                            "%.2f" % np.abs(a[:, 1] - a[:, 0]).mean(), int((a[:, 1] > a[:, 0]).sum())])
with open(os.path.join(R2, "yolo2_per_tile.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["tiles", "date", "tile", "method", "class", "real", "counted", "correct"])
    for m in SC:
        for i in range(N):
            for j, c in enumerate(CL):
                w.writerow(list(TAG[i]) + [m, c] + [int(v) for v in SC[m][i, j]])
# check: RECOMMENDED recomputed here must equal the report's numbers
ref = [r for r in csv.DictReader(open(os.path.join(RESULTS, "report", "count_error.csv")))
       if r["tiles"] == "test" and r["method"] == "RECOMMENDED: pink gate 0.8 + YOLO 0.25"]
mine = {(r["group"], r["class"]): r["F1"] for r in csv.DictReader(open(os.path.join(R2, "yolo2_scores.csv"))) if r["tiles"] == "test" and r["method"] == REC}
print("RECOMMENDED check vs report: %d / %d F1 identical" % (sum(mine.get((r["group"], r["class"])) == r["F1"] for r in ref), len(ref)))
for r in csv.DictReader(open(os.path.join(R2, "yolo2_scores.csv"))):
    if r["tiles"] == "test" and r["group"] == "All 3 days":
        print("%-45s %-5s real %3s counted %3s correct %3s false %3s missed %3s  F1 %s [%s,%s]  vs REC %s [%s,%s]"
              % (r["method"], r["class"], r["real"], r["counted"], r["correct"], r["false"], r["missed"], r["F1"], r["F1_lo"], r["F1_hi"], r["F1_minus_REC"], r["diff_lo"], r["diff_hi"]))
