#!/usr/bin/env python3
#===================================================
# 32_rule_search.py  (fix the leaks found by 31_loss_audit.py: choose new rules on the OLD 40 tiles ONLY)
#
#   RUN:  /usr/bin/python3 scripts/32_rule_search.py
#   Only fast, explainable changes (no new slow model):
#     classifier : LR (current) or LRq (logistic regression with squared colour terms = curved boundaries)
#     Tp         : pink confidence gate 0.6 (current) 0.7 0.8 0.9
#     Tw         : white confidence gate 0.5 0.6 (current)
#     small_pink : the small-pink rescue on (8, current) / off (0)
#     pink_maxp  : NEW - drop a pink blob whose most-pink pixel has P(pink) below 0.9 / 0.95 (0 = off, current)
#     min_area   : 20 / 30 (current)        white_min: 40 / 60 (current)
#     YOLO conf  : 0.15 0.20 0.25 (current) 0.30, within 15 px (the hybrid)
#   Choice rule ("uniformly better"): on BOTH old days, for BOTH white and pink, F1 must not be lower than
#   the current hybrid; among those, the best all-flower F1. Frozen in results/test_set/RULES_FROZEN.txt
#   before 33 scores the new tiles. Writes results/tuning/rules/search.csv
#===================================================
import os, sys, csv, json, pickle, itertools
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *

OLD = ALL_SETS[:2]
OUT = os.path.join(TUNING, "rules"); os.makedirs(OUT, exist_ok=True)
GRID = [dict(zip(("clf", "Tp", "Tw", "small_pink_area", "pink_maxp", "min_area", "white_min"), v))
        for v in itertools.product(["LR", "LRq"], [0.6, 0.7, 0.8, 0.9], [0.5, 0.6], [8, 0], [0.0, 0.9, 0.95], [20, 30], [40, 60])]
CONFS = [0.15, 0.20, 0.25, 0.30]
W = {}

def init():
    for date, folder, _ in OLD:
        D = load_set(date, folder)
        W[folder] = (D, {"LR": colour_P5(lr_model(D), D["U"]), "LRq": colour_P5(lrq_model(D), D["U"])})

def task(k):
    g = GRID[k]; prm = dict(DEFAULT); prm.update({a: b for a, b in g.items() if a != "clf"})
    return k, [pipe(t, W[f][1][g["clf"]], W[f][0]["MEANS"], prm, W[f][0]["PATCH"]) for _, f, _ in OLD for t in W[f][0]["T"]]

if __name__ == "__main__":
    f = os.path.join(OUT, "preds.pkl")
    if os.path.exists(f):
        PRED = pickle.load(open(f, "rb"))
    else:
        PRED = {}
        with mp.get_context("spawn").Pool(6, initializer=init) as pool:
            for i, (k, p) in enumerate(pool.imap_unordered(task, range(len(GRID)), chunksize=4)):
                PRED[k] = p
                if (i + 1) % 48 == 0:
                    print("settings done %d/%d" % (i + 1, len(GRID)), flush=True)
        pickle.dump(PRED, open(f, "wb"))
    GT, DAYC, Y = [], [], []
    for date, folder, _ in OLD:
        for t in load_day(date, folder)["T"]:
            GT.append(t["gt"]); DAYC.append(date)
            Y.append([(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(TUNING, "yolo", date, "512", t["name"] + ".csv"))])
    DAYC = np.array(DAYC); N = len(GT)
    def cells(P):                                   # F1 for (all, day x class)
        a = np.array([[cnt(GT[i], P[i], c) for c in ("any", "white", "pink")] for i in range(N)], float)
        f = lambda s: 2 * s[2] / max(s[0] + s[1], 1e-9)
        return [f(a[:, 0].sum(0))] + [f(a[DAYC == d, j].sum(0)) for d in ("8.22.25", "8.25.25") for j in (1, 2)]
    k0 = [k for k, g in enumerate(GRID) if g["clf"] == "LR" and all(g[a] == DEFAULT[a] for a in g if a != "clf")][0]
    REF = cells([merged(PRED[k0][i], Y[i], 0.25, 15) for i in range(N)])
    print("current hybrid on old tiles: all %.3f | 22 Aug white %.3f pink %.3f | 25 Aug white %.3f pink %.3f" % tuple(REF))
    res = []
    for k, g in enumerate(GRID):
        for C in CONFS:
            s = cells([merged(PRED[k][i], Y[i], C, 15) for i in range(N)])
            gain = [a - b for a, b in zip(s[1:], REF[1:])]
            res.append(dict(g, C=C, F1=s, minGain=min(gain)))
    ok = [r for r in res if r["minGain"] >= -1e-9]
    ok.sort(key=lambda r: (round(r["F1"][0], 4), r["minGain"]), reverse=True)
    with open(os.path.join(OUT, "search.csv"), "w") as fh:
        w = csv.writer(fh, delimiter=";"); w.writerow(list(GRID[0]) + ["C", "F1_all", "F1_22_white", "F1_22_pink", "F1_25_white", "F1_25_pink", "min_gain", "uniform"])
        for r in sorted(res, key=lambda r: r["F1"][0], reverse=True):
            w.writerow([r[a] for a in GRID[0]] + [r["C"]] + ["%.3f" % x for x in r["F1"]] + ["%+.3f" % r["minGain"], int(r["minGain"] >= -1e-9)])
    print("%d of %d settings are uniformly at least as good as the current hybrid on the old tiles" % (len(ok), len(res)))
    for r in ok[:12]:
        print("  %-3s Tp %.1f Tw %.1f smallpink %d maxp %.2f min_area %d white_min %d C %.2f | all %.3f | 22w %.3f 22p %.3f 25w %.3f 25p %.3f | min gain %+.3f" % (
            r["clf"], r["Tp"], r["Tw"], r["small_pink_area"], r["pink_maxp"], r["min_area"], r["white_min"], r["C"], *r["F1"], r["minGain"]))
    best = ok[0]; LRbest = [r for r in ok if r["clf"] == "LR"][0]
    with open(os.path.join(RESULTS, "test_set", "RULES_FROZEN.txt"), "w") as fh:
        fh.write("Frozen by 32_rule_search.py on the OLD 40 tiles only, BEFORE 33 scores the new tiles.\n")
        fh.write("Rule: no old day / class may be worse than the current hybrid; then best all-flower F1.\n")
        for name, r in (("CHOSEN", best), ("BEST WITH PLAIN LR", LRbest)):
            fh.write("%s: %s\n" % (name, json.dumps({a: r[a] for a in list(GRID[0]) + ["C"]})))
            fh.write("   old-tile F1 all %.3f | 22 Aug white %.3f pink %.3f | 25 Aug white %.3f pink %.3f\n" % tuple(r["F1"]))
        fh.write("current hybrid old-tile F1 all %.3f | 22 Aug white %.3f pink %.3f | 25 Aug white %.3f pink %.3f\n" % tuple(REF))
    print(open(os.path.join(RESULTS, "test_set", "RULES_FROZEN.txt")).read())
