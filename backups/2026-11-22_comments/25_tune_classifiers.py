#!/usr/bin/env python3
#===================================================
# 25_tune_classifiers.py  (wk14: tune EVERY classifier fairly on one day's marked tiles)
#
#   RUN:  /usr/bin/python3 scripts/25_tune_classifiers.py 8.22.25
#         /usr/bin/python3 scripts/25_tune_classifiers.py 8.25.25
#   Each classifier gets its own settings and thresholds; nothing else changes.
#     Stage 1: all of its settings x P(pink)+P(white) >= T   (standard cleanup)
#     Stage 2: its best 3 settings x white and pink thresholds set separately (standard cleanup)
#     Stage 3: its best rule x the SAME cleanup-limit grid for everyone
#   Every result goes in results/tuning/<date>/ ; finished pieces are skipped, so it can be stopped and restarted.
#===================================================
import os, sys, json, time, csv, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_common import *

COLS = ["stage", "clf", "hp", "Tsum", "Tw", "Tp", "ksize", "min_area", "white_min", "n_any", "pred_any", "hit_any",
        "n_white", "pred_white", "hit_white", "n_pink", "pred_pink", "hit_pink"]
DAY = None
def init(date):
    global DAY
    DAY = load_day(date)

def task(a):
    stage, name, h, combos, path = a
    if os.path.exists(path):
        return path
    model = make_clf(name, h); model.fit(DAY["X"], DAY["y"])
    Pp, Pw = colour_probs(model, DAY["U"])
    out = []
    for rule, cl in combos:
        tot = {c: np.zeros(3, int) for c in ("any", "white", "pink")}
        for t in DAY["T"]:
            p = run_tile(t, Pp, Pw, rule, cl, DAY["MEANS"])
            for c in tot:
                tot[c] += cnt(t["gt"], p, c)
        out.append([stage, name, json.dumps(h), rule.get("Tsum", ""), rule.get("Tw", ""), rule.get("Tp", ""), cl["ksize"], cl["min_area"], cl["white_min"]]
                   + [int(v) for c in ("any", "white", "pink") for v in tot[c]])
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        w = csv.writer(fh, delimiter=";"); w.writerows(out)
    os.rename(tmp, path)
    return path

def load_rows(folder, stage):
    R = []
    for f in sorted(glob.glob(os.path.join(folder, "s%d_*.txt" % stage))):
        for r in csv.reader(open(f), delimiter=";"):
            R.append(dict(zip(COLS, r)))
    return R

def f1(r):
    return 2 * int(r["hit_any"]) / max(int(r["n_any"]) + int(r["pred_any"]), 1)

def run_stage(pool, tasks, label):
    t0 = time.time(); n = 0
    for _ in pool.imap_unordered(task, tasks):
        n += 1
        if n % 10 == 0 or n == len(tasks):
            print("  %s %d/%d (%.0f s)" % (label, n, len(tasks), time.time() - t0), flush=True)

if __name__ == "__main__":
    date = sys.argv[1]; ONLY = sys.argv[3:] ; WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    folder = os.path.join(TUNING, date); os.makedirs(folder, exist_ok=True)
    names = ONLY or KEPT
    pool = mp.get_context("spawn").Pool(WORKERS, initializer=init, initargs=(date,))
    #--- stage 1 ---
    S1 = [dict(Tsum=x) for x in T_SUM]
    tasks = [(1, n, h, [(r, DEFAULT_CLEAN) for r in S1], os.path.join(folder, "s1_%s_%02d.txt" % (n, i))) for n in names for i, h in enumerate(GRIDS[n])]
    run_stage(pool, tasks, "stage 1")
    R1 = load_rows(folder, 1)
    #--- stage 2: top 3 settings of each classifier, white and pink thresholds separately ---
    S2 = [dict(Tw=a, Tp=b) for a in T_W for b in T_P]
    tasks = []
    for n in names:
        best = {}
        for r in R1:
            if r["clf"] == n:
                best[r["hp"]] = max(best.get(r["hp"], 0), f1(r))
        for i, hp in enumerate(sorted(best, key=best.get, reverse=True)[:3]):
            tasks.append((2, n, json.loads(hp), [(r, DEFAULT_CLEAN) for r in S2], os.path.join(folder, "s2_%s_%d.txt" % (n, i))))
    run_stage(pool, tasks, "stage 2")
    R2 = R1 + load_rows(folder, 2)
    #--- stage 3: the same cleanup grid for everyone, around each classifier's best rule ---
    tasks = []
    for n in names:
        b = max((r for r in R2 if r["clf"] == n), key=f1)
        if b["Tsum"]:
            rules = [dict(Tsum=round(float(b["Tsum"]) + d, 2)) for d in (-0.1, 0, 0.1)]
        else:
            rules = [dict(Tw=round(float(b["Tw"]) + d, 2), Tp=float(b["Tp"])) for d in (-0.1, 0, 0.1)]
        tasks.append((3, n, json.loads(b["hp"]), [(r, c) for r in rules for c in CLEAN_GRID], os.path.join(folder, "s3_%s.txt" % n)))
    run_stage(pool, tasks, "stage 3")
    pool.close(); pool.join()
    #--- all results in one file ---
    A = R2 + load_rows(folder, 3)
    with open(os.path.join(folder, "grid.csv"), "w") as fh:
        w = csv.writer(fh, delimiter=";"); w.writerow(COLS)
        for r in A:
            w.writerow([r[c] for c in COLS])
    print(date, "best on this tuning day (all-flower F1):")
    for n in names:
        b = max((r for r in A if r["clf"] == n), key=f1)
        print("  %-15s F1 %.3f  stage %s  %s  Tsum=%s Tw=%s Tp=%s  open=%s area=%s white=%s" % (n, f1(b), b["stage"], b["hp"], b["Tsum"], b["Tw"], b["Tp"], b["ksize"], b["min_area"], b["white_min"]))
    print("Saved", os.path.join(folder, "grid.csv"))
