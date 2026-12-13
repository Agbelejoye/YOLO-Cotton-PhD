#!/usr/bin/env python3
#===================================================
# 26b_tile_cv.py  (wk14: are the results stable? tune on 32 tiles of BOTH days, score on the 8 left out)
#
#   RUN (after 25 on both days and 25b):  /usr/bin/python3 scripts/26b_tile_cv.py
#   26 tunes on one day (20 tiles) and tests on the other, which is the hardest check. Here each
#   classifier and YOLO are tuned on mixed tiles: 5 folds, repeated 20 times, each tile always scored with
#   settings chosen without it. Standard cleanup for all. Writes results/tuning/cv_scores.csv, cv_settings.csv, cv_paired.csv
#===================================================
import os, sys, json, csv, pickle, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_common import *

DAYS = ("8.22.25", "8.25.25"); OUT = os.path.join(TUNING, "cv"); MIN_P = 0.70
Y_SIZES = ["448", "512", "640", "736", "928", "1152", "1376", "gsd"]
Y_CONFS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
Cs, Ms = [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.60, 0.70], [15, 25, 35]
CL = ("any", "white", "pink")
D = {}
def init():
    for d in DAYS:
        D[d] = load_day(d)

def task(a):
    name, hp, rules, path = a
    if os.path.exists(path):
        return
    res = {}
    for d in DAYS:
        m = make_clf(name, hp); m.fit(D[d]["X"], D[d]["y"])
        Pp, Pw = colour_probs(m, D[d]["U"])
        for t in D[d]["T"]:
            for r in rules:
                res[json.dumps(r), d, t["name"]] = run_tile(t, Pp, Pw, r, DEFAULT_CLEAN, D[d]["MEANS"])
    pickle.dump(dict(name=name, hp=hp, rules=rules, res=res), open(path + ".tmp", "wb")); os.rename(path + ".tmp", path)

def f1_arr(s):            # s[..., 0..2] = real, predicted, hits
    return 2 * s[..., 2] / np.maximum(s[..., 0] + s[..., 1], 1)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tasks = []
    short = {}
    for d in DAYS:
        for r in csv.DictReader(open(os.path.join(TUNING, d, "grid.csv")), delimiter=";"):
            if r["stage"] == "2":
                short.setdefault(r["clf"], set()).add(r["hp"])
    S1 = [dict(Tsum=x) for x in T_SUM]; S2 = [dict(Tw=a, Tp=b) for a in T_W for b in T_P]
    for n in KEPT:
        for i, h in enumerate(GRIDS[n]):
            tasks.append((n, h, S1 + (S2 if json.dumps(h) in short.get(n, ()) else []), os.path.join(OUT, "%s_%02d.pkl" % (n, i))))
    with mp.get_context("spawn").Pool(6, initializer=init) as pool:
        for i, _ in enumerate(pool.imap_unordered(task, tasks)):
            if (i + 1) % 10 == 0:
                print("predicted %d/%d" % (i + 1, len(tasks)), flush=True)
    #--- per-tile counts of every combination ---
    for d in DAYS:
        D[d] = load_day(d)
    TL = [(d, t["name"], t["gt"]) for d in DAYS for t in D[d]["T"]]; N = len(TL)
    day = np.array([d for d, _, _ in TL])
    COMBO = {n: [] for n in KEPT}; CNT = {n: [] for n in KEPT}; PRED = {n: [] for n in KEPT}
    for n in KEPT:
        for f in sorted(glob.glob(os.path.join(OUT, n + "_*.pkl"))):
            P = pickle.load(open(f, "rb"))
            for r in P["rules"]:
                pr = [P["res"][json.dumps(r), d, x] for d, x, _ in TL]
                COMBO[n].append((P["hp"], r)); PRED[n].append(pr)
                CNT[n].append([[cnt(TL[i][2], pr[i], c) for c in CL] for i in range(N)])
        CNT[n] = np.array(CNT[n])                     # combos x tiles x class x 3
        print(n, "combinations", len(COMBO[n]), flush=True)
    def yolo_raw(s):
        return [[(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(TUNING, "yolo", d, s, x + ".csv"))] for d, x, _ in TL]
    Y = {s: yolo_raw(s) for s in Y_SIZES}
    YC = []; YK = []
    for s in Y_SIZES:
        for c in Y_CONFS:
            YK.append((s, c))
            YC.append([[cnt(TL[i][2], [(a, b, "white") for a, b, q in Y[s][i] if q >= c], k) for k in CL] for i in range(N)])
    YC = np.array(YC)
    def choose(C, tr, aim):                           # C = combos x tiles x class x 3
        s = C[:, tr].sum(1)
        if aim == "F1":
            return int(np.argmax(f1_arr(s[:, 0]) + 1e-6 * s[:, 0, 2] / np.maximum(s[:, 0, 1], 1)))
        if aim == "WhiteF1":
            return int(np.argmax(f1_arr(s[:, 1]) + 1e-6 * f1_arr(s[:, 0])))
        p = s[:, 0, 2] / np.maximum(s[:, 0, 1], 1); rc = s[:, 0, 2] / np.maximum(s[:, 0, 0], 1)
        return int(np.argmax(np.where(p >= MIN_P, rc + 1e-6 * p, -1 + 1e-3 * f1_arr(s[:, 0]))))
    def choose_y(tr, aim):
        s = YC[:, tr].sum(1)
        if aim == "RecallFirst":
            p = s[:, 1, 2] / np.maximum(s[:, 1, 1], 1); rc = s[:, 1, 2] / np.maximum(s[:, 1, 0], 1)
            return int(np.argmax(np.where(p >= MIN_P, rc + 1e-6 * p, -1 + 1e-3 * f1_arr(s[:, 1]))))
        return int(np.argmax(f1_arr(s[:, 1]) + 1e-6 * s[:, 1, 2] / np.maximum(s[:, 1, 1], 1)))
    def merged(base, boxes, C, M):
        out = list(base)
        for x, y, q in boxes:
            if q >= C and all(np.hypot(x - a, y - b) > M for a, b, _ in out):
                out.append((x, y, "white"))
        return out
    #--- nested choice: 5 folds, 20 repeats (combinations with YOLO: first 10 repeats) ---
    SCORE = {}; TALLY = {}
    def add(m, i, row):
        SCORE.setdefault(m, np.zeros((N, 3, 3)))[i] += row
    cache = {}
    def hyb_cnt(n, k, s, C, M, i):
        key = (n, k, s, C, M, i)
        if key not in cache:
            p = merged(PRED[n][k][i], [b for b in Y[s][i] if b[2] >= 0.05], C, M)
            cache[key] = [cnt(TL[i][2], p, c) for c in CL]
        return cache[key]
    REP = 20; REP_H = 10
    for rep in range(REP):
        rng = np.random.default_rng(rep)
        fold = np.zeros(N, int)
        for d in DAYS:
            ids = rng.permutation(np.where(day == d)[0]); fold[ids] = np.arange(len(ids)) % 5
        for k5 in range(5):
            tr = np.where(fold != k5)[0]; te = np.where(fold == k5)[0]
            for n in KEPT:
                for aim in ("F1", "RecallFirst", "WhiteF1"):
                    k = choose(CNT[n], tr, aim)
                    TALLY.setdefault((n, aim), {}); key = json.dumps(COMBO[n][k]); TALLY[n, aim][key] = TALLY[n, aim].get(key, 0) + 1
                    for i in te:
                        add("%s|%s" % (n, aim), i, CNT[n][k, i] / REP)
            for aim in ("WhiteF1", "RecallFirst"):
                k = choose_y(tr, aim); TALLY.setdefault(("YOLO", aim), {}); key = json.dumps(YK[k]); TALLY["YOLO", aim][key] = TALLY["YOLO", aim].get(key, 0) + 1
                for i in te:
                    add("YOLO|%s" % aim, i, YC[k, i] / REP)
            if rep < REP_H:
                s = YK[choose_y(tr, "WhiteF1")][0]
                for n in KEPT:
                    k = choose(CNT[n], tr, "F1")
                    best = max(((C, M) for C in Cs for M in Ms), key=lambda p: (f1_arr(np.sum([hyb_cnt(n, k, s, p[0], p[1], i)[0] for i in tr], axis=0)), p[0]))
                    TALLY.setdefault((n + "+YOLO", "F1"), {}); key = json.dumps([COMBO[n][k], s, best]); TALLY[n + "+YOLO", "F1"][key] = TALLY[n + "+YOLO", "F1"].get(key, 0) + 1
                    for i in te:
                        add("%s+YOLO|F1" % n, i, np.array(hyb_cnt(n, k, s, best[0], best[1], i), float) / REP_H)
        print("repeat", rep + 1, flush=True)
    #--- fixed references (no tuning inside the folds) ---
    def fixed(preds):
        return np.array([[cnt(TL[i][2], preds[i], c) for c in CL] for i in range(N)], float)
    ours = [[(float(r[0]), float(r[1]), r[2]) for r in rows(os.path.join(RESULTS, "test_set", d, "pred_LR-0.6", x + ".csv"))] for d, x, _ in TL]
    SCORE["LR untuned 0.6 (current)|fixed"] = fixed(ours)
    SCORE["YOLO their exact 1376/0.5|fixed"] = fixed([[(a, b, "white") for a, b, q in Y["1376"][i] if q >= 0.5] for i in range(N)])
    SCORE["YOLO 512/0.10 (Nov 1)|fixed"] = fixed([[(a, b, "white") for a, b, q in Y["512"][i] if q >= 0.10] for i in range(N)])
    SCORE["Hybrid current: LR 0.6 + YOLO 512 C.25 M15|fixed"] = fixed([merged(ours[i], Y["512"][i], 0.25, 15) for i in range(N)])
    rng = np.random.default_rng(0); B = rng.integers(0, N, (3000, N))
    def F(a):                                         # a = tiles x 3
        s = a.sum(0); return 2 * s[2] / max(s[0] + s[1], 1e-9)
    with open(os.path.join(TUNING, "cv_scores.csv"), "w") as fh:
        w = csv.writer(fh); w.writerow("method,class,real,predicted,TP,FP,FN,recall,precision,F1,F1_lo,F1_hi,count_error_per_tile,F1_22Aug,F1_25Aug".split(","))
        for m in SCORE:
            for j, c in enumerate(CL):
                a = SCORE[m][:, j]; s = a.sum(0); bt = [F(a[i]) for i in B[:1000]]
                w.writerow([m, c, "%.0f" % s[0], "%.1f" % s[1], "%.1f" % s[2], "%.1f" % (s[1] - s[2]), "%.1f" % (s[0] - s[2]), "%.3f" % (s[2] / max(s[0], 1)), "%.3f" % (s[2] / max(s[1], 1e-9)), "%.3f" % F(a),
                            "%.3f" % np.percentile(bt, 2.5), "%.3f" % np.percentile(bt, 97.5), "%.2f" % np.abs(a[:, 0] - a[:, 1]).mean(), "%.3f" % F(a[day == DAYS[0]]), "%.3f" % F(a[day == DAYS[1]])])
    with open(os.path.join(TUNING, "cv_paired.csv"), "w") as fh:
        w = csv.writer(fh); w.writerow("reference,method,class,diff,lo,hi".split(","))
        for ref in ("LR untuned 0.6 (current)|fixed", "Hybrid current: LR 0.6 + YOLO 512 C.25 M15|fixed", "YOLO|WhiteF1"):
            for m in SCORE:
                if m != ref:
                    for j, c in enumerate(CL[:2]):
                        A, Z = SCORE[ref][:, j], SCORE[m][:, j]
                        d = [F(Z[i]) - F(A[i]) for i in B[:2000]]
                        w.writerow([ref, m, c, "%+.3f" % (F(Z) - F(A)), "%+.3f" % np.percentile(d, 2.5), "%+.3f" % np.percentile(d, 97.5)])
    with open(os.path.join(TUNING, "cv_settings.csv"), "w") as fh:
        w = csv.writer(fh, delimiter=";"); w.writerow(["method", "aim", "times_chosen", "of", "setting"])
        for (m, aim), t in TALLY.items():
            tot = sum(t.values())
            for k in sorted(t, key=t.get, reverse=True)[:3]:
                w.writerow([m, aim, t[k], tot, k])
    print("Saved cv_scores.csv, cv_paired.csv, cv_settings.csv in", TUNING)
