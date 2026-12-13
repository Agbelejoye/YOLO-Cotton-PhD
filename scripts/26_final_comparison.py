#!/usr/bin/env python3
#===================================================
# 26_final_comparison.py  (every tuned classifier vs tuned YOLO vs combinations, on the same 40 tiles)
#
#   RUN (after 25 on both days and 25b):  /usr/bin/python3 scripts/26_final_comparison.py
#   Settings are chosen on one day and scored on the other, in both directions, so each of the
#   40 tiles is scored with settings that never saw it. Three aims are chosen separately:
#     F1          best all-flower F1
#     RecallFirst highest all-flower recall that keeps precision >= 70% (flowers first)
#     WhiteF1     best white F1 (the fair aim against YOLO, which has no pink class)
#   "std" keeps the standard cleanup limits; "flex" may use the shared cleanup grid too.
#   Writes results/tuning/final_scores.csv, chosen_settings.csv, paired.csv, pred/<method>/<date>/
#===================================================
import os, sys, json, csv, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_common import *

DAYS = ("8.22.25", "8.25.25"); OTHER = {"8.22.25": "8.25.25", "8.25.25": "8.22.25"}
MIN_P = 0.70
Y_SIZES = ["448", "512", "640", "736", "928", "1152", "1376", "gsd"]
Y_CONFS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
PRED = os.path.join(TUNING, "pred")
D = {}
def init():
    for d in DAYS:
        D[d] = load_day(d)

def predict(a):
    method, name, hp, rule, cl, date, folder = a
    if len(glob.glob(os.path.join(folder, "*.csv"))) == len(D[date]["T"]):
        return
    os.makedirs(folder, exist_ok=True)
    m = make_clf(name, hp); m.fit(D[date]["X"], D[date]["y"])
    Pp, Pw = colour_probs(m, D[date]["U"])
    for t in D[date]["T"]:
        p = run_tile(t, Pp, Pw, rule, cl, D[date]["MEANS"])
        with open(os.path.join(folder, t["name"] + ".csv"), "w") as fh:
            fh.write("x,y,class\n")
            for x, y, c in p:
                fh.write("%.1f,%.1f,%s\n" % (x, y, c))

def num(r, k): return int(r[k])
def F1(r, c="any"): return 2 * num(r, "hit_" + c) / max(num(r, "n_" + c) + num(r, "pred_" + c), 1)
def prec(r, c="any"): return num(r, "hit_" + c) / max(num(r, "pred_" + c), 1)
def rec(r, c="any"): return num(r, "hit_" + c) / max(num(r, "n_" + c), 1)

def choose(R, aim):
    if aim == "F1":
        return max(R, key=lambda r: (round(F1(r), 6), prec(r)))
    if aim == "WhiteF1":
        return max(R, key=lambda r: (round(F1(r, "white"), 6), round(F1(r), 6)))
    ok = [r for r in R if prec(r) >= MIN_P]                      # RecallFirst
    return max(ok, key=lambda r: (rec(r), prec(r))) if ok else max(R, key=F1)

def read_pred(path, conf=None):
    out = []
    for r in rows(path):
        if conf is None or float(r[3]) >= conf:
            out.append((float(r[0]), float(r[1]), r[2]))
    return out

def counts(pred):           # pred = {date: {tile: list}} -> {cls: array of (real,pred,hit) per tile, in fixed order}
    return {c: np.array([cnt(D[d]["gtd"][n], pred[d][n], c) for d in DAYS for n in D[d]["names"]]) for c in ("any", "white", "pink")}

def f1a(a):
    s = a.sum(0); return 2 * s[2] / (s[0] + s[1]) if s[0] + s[1] else 0.0

if __name__ == "__main__":
    os.makedirs(PRED, exist_ok=True)
    for d in DAYS:
        D[d] = load_day(d); D[d]["names"] = [t["name"] for t in D[d]["T"]]; D[d]["gtd"] = {t["name"]: t["gt"] for t in D[d]["T"]}
    G = {d: list(csv.DictReader(open(os.path.join(TUNING, d, "grid.csv")), delimiter=";")) for d in DAYS}
    names = sorted({r["clf"] for r in G[DAYS[0]]} & {r["clf"] for r in G[DAYS[1]]})
    chosen = []; tasks = []; METHODS = {}
    for test in DAYS:
        tune = OTHER[test]
        for n in names:
            R = [r for r in G[tune] if r["clf"] == n]
            for aim in ("F1", "RecallFirst", "WhiteF1"):
                for clean, sub in (("std", [r for r in R if r["stage"] != "3"]), ("flex", R)):
                    b = choose(sub, aim)
                    rule = dict(Tsum=float(b["Tsum"])) if b["Tsum"] else dict(Tw=float(b["Tw"]), Tp=float(b["Tp"]))
                    cl = dict(ksize=int(b["ksize"]), min_area=int(b["min_area"]), white_min=int(b["white_min"]))
                    m = "%s|%s|%s" % (n, aim, clean); METHODS[m] = n
                    chosen.append([m, "tune " + tune, "test " + test, b["hp"], b["Tsum"], b["Tw"], b["Tp"], b["ksize"], b["min_area"], b["white_min"],
                                   "%.3f" % F1(b), "%.3f" % rec(b), "%.3f" % prec(b), "%.3f" % F1(b, "white")])
                    for date in (test, tune):           # tune-day predictions are needed for the hybrid's own choice
                        tag = "test" if date == test else "tune"
                        tasks.append((m, n, json.loads(b["hp"]), rule, cl, date, os.path.join(PRED, m.replace("|", "_"), "%s_settingsFrom_%s" % (date, tune))))
    with mp.get_context("spawn").Pool(6, initializer=init) as pool:
        for i, _ in enumerate(pool.imap_unordered(predict, tasks)):
            if (i + 1) % 25 == 0:
                print("predicted %d/%d" % (i + 1, len(tasks)), flush=True)
    def load_m(m, date, tune):
        f = os.path.join(PRED, m.replace("|", "_"), "%s_settingsFrom_%s" % (date, tune))
        return {n: read_pred(os.path.join(f, n + ".csv")) for n in D[date]["names"]}
    #--- classifiers: each day scored with the other day's settings ---
    ALL = {}
    for m in METHODS:
        ALL[m] = {d: load_m(m, d, OTHER[d]) for d in DAYS}
    #--- untuned rows, kept for the record (default settings, before tuning) ---
    for label, sub in [("LR|untuned-0.6|std", "pred_LR-0.6"), ("LR|untuned-own|std", "pred_LR-plain"), ("SVM-Linear|untuned-0.6|std", "pred_SVC-Linear-0.6"), ("SVM-Linear|untuned-own|std", "pred_SVC-Linear"),
                       ("SVM-RBF|untuned-own|std", "pred_SVC-RBF"), ("MLP|untuned-0.6|std", "pred_MLP-0.6"), ("MLP|untuned-own|std", "pred_MLPClassifier"), ("RF|untuned-0.6|std", "pred_RF-0.6"),
                       ("RF|untuned-own|std", "pred_Random-Forest"), ("KNN|untuned-own|std", "pred_KNeighbors-5"), ("NB|untuned-0.6|std", "pred_NB-0.6"), ("NB|untuned-own|std", "pred_Naive-Bayes")]:
        ALL[label] = {d: {n: read_pred(os.path.join(RESULTS, "test_set", d, sub, n + ".csv")) for n in D[d]["names"]} for d in DAYS}
    #--- YOLO: same weights; size + confidence chosen on the other day ---
    def yolo(d, size, conf):
        return {n: read_pred(os.path.join(TUNING, "yolo", d, size, n + ".csv"), conf) for n in D[d]["names"]}
    YC = {}
    for d in DAYS:
        for s in Y_SIZES:
            base = {n: read_pred(os.path.join(TUNING, "yolo", d, s, n + ".csv"), None) for n in D[d]["names"]}
            raw = {n: [(float(r[0]), float(r[1]), r[2], float(r[3])) for r in rows(os.path.join(TUNING, "yolo", d, s, n + ".csv"))] for n in D[d]["names"]}
            for c in Y_CONFS:
                tot = {k: np.zeros(3, int) for k in ("any", "white")}
                for n in D[d]["names"]:
                    p = [(a, b, e) for a, b, e, q in raw[n] if q >= c]
                    for k in tot:
                        tot[k] += cnt(D[d]["gtd"][n], p, k)
                YC[d, s, c] = tot
    yolo_rows = []
    for test in DAYS:
        tune = OTHER[test]; K = [k for k in YC if k[0] == tune]
        wf = lambda k: rpf(YC[k]["white"])[2]
        best_f = max(K, key=lambda k: (round(wf(k), 6), rpf(YC[k]["white"])[1]))
        ok = [k for k in K if rpf(YC[k]["white"])[1] >= MIN_P]
        best_r = max(ok, key=lambda k: (rpf(YC[k]["white"])[0], rpf(YC[k]["white"])[1]))
        for aim, k in (("WhiteF1", best_f), ("RecallFirst", best_r)):
            ALL.setdefault("YOLO|%s|tuned" % aim, {})[test] = yolo(test, k[1], k[2])
            yolo_rows.append(["YOLO|%s|tuned" % aim, "tune " + tune, "test " + test, "size " + k[1], "conf %.2f" % k[2], "tune white F1 %.3f" % wf(k)])
        ALL.setdefault("YOLO|their-exact|1376-0.50", {})[test] = yolo(test, "1376", 0.5)
        YB = best_f
        #--- combinations: each classifier + tuned YOLO; C and M chosen on the other day for that classifier ---
        for n in names:
            for clean in ("std", "flex"):
                m = "%s|F1|%s" % (n, clean)
                base_t = load_m(m, tune, tune)
                base_s = load_m(m, test, tune)
                raw_t = {x: [(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(TUNING, "yolo", tune, YB[1], x + ".csv"))] for x in D[tune]["names"]}
                raw_s = {x: [(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(TUNING, "yolo", test, YB[1], x + ".csv"))] for x in D[test]["names"]}
                def merge(base, raw, C, M):
                    out = list(base)
                    for x, y, q in raw:
                        if q >= C and all(np.hypot(x - a, y - b) > M for a, b, _ in out):
                            out.append((x, y, "white"))
                    return out
                best = None
                for C in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.60, 0.70]:
                    for M in (15, 25, 35):
                        tot = np.zeros(3, int)
                        for x in D[tune]["names"]:
                            tot += cnt(D[tune]["gtd"][x], merge(base_t[x], raw_t[x], C, M), "any")
                        f = rpf(tot)[2]
                        if best is None or f > best[0] + 1e-9:
                            best = (f, C, M)
                hm = "%s+YOLO|F1|%s" % (n, clean)
                ALL.setdefault(hm, {})[test] = {x: merge(base_s[x], raw_s[x], best[1], best[2]) for x in D[test]["names"]}
                yolo_rows.append([hm, "tune " + tune, "test " + test, "YOLO size " + YB[1], "C %.2f M %d" % (best[1], best[2]), "tune all F1 %.3f" % best[0]])
    #--- scores ---
    idx = np.array([d for d in DAYS for _ in D[d]["names"]])
    CNT = {m: counts(ALL[m]) for m in ALL}
    rng = np.random.default_rng(0); B = rng.integers(0, len(idx), (5000, len(idx)))
    with open(os.path.join(TUNING, "final_scores.csv"), "w") as fh:
        w = csv.writer(fh)
        w.writerow("method,class,real,predicted,TP,FP,FN,recall,precision,F1,F1_lo,F1_hi,count_error_per_tile,F1_22Aug,F1_25Aug".split(","))
        for m in ALL:
            for c in ("any", "white", "pink"):
                a = CNT[m][c]; s = a.sum(0)
                boot = [f1a(a[i]) for i in B[:1000]]
                w.writerow([m, c, s[0], s[1], s[2], s[1] - s[2], s[0] - s[2], "%.3f" % (s[2] / max(s[0], 1)), "%.3f" % (s[2] / max(s[1], 1)), "%.3f" % f1a(a),
                            "%.3f" % np.percentile(boot, 2.5), "%.3f" % np.percentile(boot, 97.5), "%.2f" % np.abs(a[:, 0] - a[:, 1]).mean(),
                            "%.3f" % f1a(a[idx == DAYS[0]]), "%.3f" % f1a(a[idx == DAYS[1]])])
    with open(os.path.join(TUNING, "chosen_settings.csv"), "w") as fh:
        w = csv.writer(fh); w.writerow("method,tune,test,hp,Tsum,Tw,Tp,open,min_area,white_min,tuneF1,tuneR,tuneP,tuneWhiteF1".split(","))
        w.writerows(chosen); w.writerows(yolo_rows)
    #--- paired tests against the three reference methods ---
    def paired(a, b):
        d = np.array([f1a(b[i]) - f1a(a[i]) for i in B[:2000]])
        return f1a(b) - f1a(a), np.percentile(d, 2.5), np.percentile(d, 97.5)
    with open(os.path.join(TUNING, "paired.csv"), "w") as fh:
        w = csv.writer(fh); w.writerow("reference,method,class,diff,lo,hi".split(","))
        for ref in ("LR|untuned-0.6|std", "YOLO|WhiteF1|tuned"):
            for m in ALL:
                if m != ref:
                    for c in ("any", "white"):
                        w.writerow([ref, m, c] + ["%+.3f" % v for v in paired(CNT[ref][c], CNT[m][c])])
    print("Saved final_scores.csv, chosen_settings.csv, paired.csv in", TUNING)
