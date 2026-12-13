#!/usr/bin/env python3
#===================================================
# 30a_pink_choose.py  (PINK: choose, on the OLD 40 tiles only, which classifier should decide the pink flowers)
#
#   RUN:  /usr/bin/python3 scripts/30a_pink_choose.py
#   White flowers stay as in the hybrid (ours + YOLO 512). For pink, each other classifier (its frozen
#   settings) is tried with every decision rule (35) and three ways of combining (tune_common.pink_combo):
#       replace / agree / union
#   Choice = best PINK F1 on the old 40 tiles (22 + 25 Aug); ties -> best all-flower F1.
#   The choice is frozen in results/test_set/PINK_FROZEN.txt BEFORE 30b scores the new tiles.
#   Also writes results/tuning/pink/old_choice.csv (every candidate's old-tile score)
#===================================================
import os, sys, csv, json, pickle
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_common import *

OLD = ("8.22.25", "8.25.25")
NAMES = ["MLP", "RF", "SVM-LinearFast", "NB", "QDA", "AdaBoost", "LR"]
RULES = [dict(Tsum=x) for x in T_SUM] + [dict(Tw=a, Tp=b) for a in T_W for b in T_P]
OUT = os.path.join(TUNING, "pink")

def task(a):
    n, date = a
    f = os.path.join(OUT, "%s_%s.pkl" % (n, date))
    if not os.path.exists(f):
        D = load_day(date)
        model = make_clf(n, FROZEN[n][0]).fit(D["X"], D["y"])
        Pp, Pw = colour_probs(model, D["U"])
        res = {json.dumps(r): [[d for d in run_tile(t, Pp, Pw, r, DEFAULT_CLEAN, D["MEANS"]) if d[2] == "pink"] for t in D["T"]] for r in RULES}
        pickle.dump(res, open(f, "wb"))
    return a

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with mp.get_context("spawn").Pool(6) as pool:
        for a in pool.imap_unordered(task, [(n, d) for n in NAMES for d in OLD]):
            print("pink detections ready:", *a, flush=True)
    #--- the hybrid on the old tiles (same files as 26b) ---
    GT, HYB = [], []
    for d in OLD:
        for t in load_day(d)["T"]:
            ours = [(float(r[0]), float(r[1]), r[2]) for r in rows(os.path.join(RESULTS, "test_set", d, "pred_LR-0.6", t["name"] + ".csv"))]
            Y = [(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(TUNING, "yolo", d, "512", t["name"] + ".csv"))]
            GT.append(t["gt"]); HYB.append(merged(ours, Y, 0.25, 15))
    def score(P):
        a = np.array([[cnt(GT[i], P[i], c) for c in ("any", "white", "pink")] for i in range(len(GT))], float).sum(0)
        return [2 * s[2] / max(s[0] + s[1], 1e-9) for s in a]
    base = score(HYB)
    print("hybrid on old tiles: all %.3f white %.3f pink %.3f" % tuple(base))
    cand = []
    for n in NAMES:
        R = {}
        for d in OLD:
            for k, v in pickle.load(open(os.path.join(OUT, "%s_%s.pkl" % (n, d)), "rb")).items():
                R.setdefault(k, []).extend(v)
        for k in R:
            for how in ("replace", "agree", "union"):
                s = score([pink_combo(HYB[i], R[k][i], how) for i in range(len(GT))])
                cand.append([n, k, how] + s)
    cand.sort(key=lambda c: (round(c[5], 3), c[3]), reverse=True)
    with open(os.path.join(OUT, "old_choice.csv"), "w") as fh:
        w = csv.writer(fh, delimiter=";"); w.writerow(["classifier", "rule", "how", "F1_all", "F1_white", "F1_pink"])
        w.writerow(["(hybrid, no change)", "", ""] + ["%.3f" % x for x in base])
        for c in cand:
            w.writerow(c[:3] + ["%.3f" % x for x in c[3:]])
    best = cand[0]
    with open(os.path.join(RESULTS, "test_set", "PINK_FROZEN.txt"), "w") as fh:
        fh.write("Frozen by 30a_pink_choose.py on the OLD 40 tiles only, BEFORE scoring the new tiles.\n")
        fh.write("White: hybrid (ours + YOLO 512, conf >= 0.25, 15 px). Pink: %s with %s settings, rule %s, combined by '%s'.\n" % (best[0], json.dumps(FROZEN[best[0]][0]), best[1], best[2]))
        fh.write("Old-tile F1: all %.3f, white %.3f, pink %.3f (hybrid alone: %.3f, %.3f, %.3f)\n" % tuple(best[3:] + base))
        fh.write(json.dumps(dict(clf=best[0], rule=json.loads(best[1]), how=best[2])) + "\n")
    print("CHOSEN:", best[0], best[1], best[2], "old F1 all %.3f white %.3f pink %.3f" % tuple(best[3:]))
    print("best per classifier (old tiles):")
    seen = set()
    for c in cand:
        if c[0] not in seen:
            seen.add(c[0]); print("  %-15s %-28s %-8s all %.3f white %.3f pink %.3f" % tuple(c))
