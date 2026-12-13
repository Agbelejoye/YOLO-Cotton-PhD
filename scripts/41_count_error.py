#!/usr/bin/env python3
#===================================================
# 41_count_error.py  (COUNT error for every method, the way the other journals report it,
#                     plus the Xu et al. 2018 method rebuilt in 40_xu2018.py)
#
#   RUN:  .venv/bin/python scripts/40_xu2018.py test      (Xu detections first)
#         /usr/bin/python3 scripts/41_count_error.py
#   Same methods, tiles, groups and bootstrap seed as 35_report_tables.py (+ the 35b variant = RECOMMENDED).
#   Added methods (decided before scoring the test tiles):
#     Xu 2018 published / adapted (white only, CNN prob >= 0.5, as in the paper)
#     Ours + Xu (adapted) whites   = like the hybrid, but Xu blooms instead of YOLO boxes (not within 15 px of ours)
#     Pink gate 0.8 + Xu (adapted) = like RECOMMENDED, Xu instead of YOLO
#   Per tile: real count vs counted. Reported per group and class (any / white / pink):
#     total real, total counted, total % error, MAE (mean |counted - real| per tile, with 95% bootstrap interval),
#     RMSE, bias (mean counted - real), R^2 (squared correlation of counted vs real, as Xu 2018 and DeepFlower report)
#     and the F1 of 35 so both measures sit side by side.
#     Xu 2018 tuned (42_xu_tune.py, chosen on the old tiles; its own CNN cut-off) + the same two combinations
#   Petti & Li 2022 (43_petti_wscount.py) gives a COUNT per tile only (no positions, no colour): scored on count
#     only, against all flowers and against white flowers -> count_error_petti.csv
#   Time: seconds per full 8192 x 6144 image, one core (30b for ours / YOLO; 40 time.csv for Xu).
#   Writes results/report/count_error.csv
#===================================================
import os, sys, csv, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *

OUT = os.path.join(RESULTS, "report"); XU = os.path.join(RESULTS, "xu2018")
CL = ("any", "white", "pink")
L = open(os.path.join(RESULTS, "test_set", "RULES_FROZEN.txt")).read().splitlines()
CH = json.loads([l for l in L if l.startswith("CHOSEN")][0].split(": ", 1)[1])
NEWP = dict(DEFAULT); NEWP.update({k: v for k, v in CH.items() if k in DEFAULT})
P08 = dict(DEFAULT); P08["Tp"] = 0.8
PINK = [json.loads(l) for l in open(os.path.join(RESULTS, "test_set", "PINK_FROZEN.txt")) if l.startswith("{")]
TT = {r["method"]: r for r in csv.DictReader(open(os.path.join(RESULTS, "test_set", "by_day_time.csv")))}
XT = {}
for r in csv.DictReader(open(os.path.join(XU, "time.csv"))):
    XT.setdefault(r["version"], {})[DATES[r["day"]]] = float(r["seconds"])
RULE = lambda r: "Tsum %.1f" % r["Tsum"] if "Tsum" in r else "Tw %.1f/Tp %.1f" % (r["Tw"], r["Tp"])
P30 = lambda p, b: "%s + %s pink (%s%s)" % (b, p["clf"], RULE(p["rule"]), "" if p is PINK[0] else ", secondary")
REC = "RECOMMENDED: pink gate 0.8 + YOLO 0.25"
def seconds(m, date):                         # one full image, one core
    ours, hyb = float(TT["Ours (current) LR 0.6"][date]), float(TT["Hybrid: ours + YOLO 512"][date])
    v = "tuned" if "tuned" in m else "published" if "published" in m else "adapted"
    if m.startswith("Xu 2018"):
        return XT[v][date]
    if "+ Xu" in m:
        return ours + XT[v][date]
    if m in ("NEW rules, ours only", "Ours (current) LR 0.6"):
        return ours
    if m in (REC, "NEW rules + YOLO (chosen)"):
        return hyb
    return float(TT[m][date])

SETS = [("8.25.25", "new_8.25.25", "test"), ("8.22.25", "new_8.22.25", "test"), ("8.19.25", "new_8.19.25", "test"),
        ("8.25.25", "8.25.25", "dev"), ("8.22.25", "8.22.25", "dev")]
PRED, GT, TAG = {}, [], []
XV = ["published", "adapted"] + (["tuned"] if os.path.exists(os.path.join(XU, "tuned")) else [])
XCUT = {"published": 0.5, "adapted": 0.5}
if "tuned" in XV:
    XCUT["tuned"] = json.loads([l for l in open(os.path.join(XU, "XU_FROZEN.txt")) if l.startswith("CHOSEN")][0].split(": ", 1)[1])["cut"]
for date, folder, kind in SETS:
    D = load_set(date, folder); T = D["T"]; n = len(T)
    GT += [t["gt"] for t in T]; TAG += [(kind, date)] * n
    ydir = (lambda s: os.path.join(RESULTS, "test_set", folder, "yolo_%d" % s)) if kind == "test" else (lambda s: os.path.join(TUNING, "yolo", date, str(s)))
    Y = {s: [[(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(ydir(s), t["name"] + ".csv"))] for t in T] for s in (512, 1376)}
    X = {v: [[(float(r[0]), float(r[1]), float(r[2])) for r in rows(os.path.join(XU, v, folder, t["name"] + ".csv"))] for t in T] for v in XV}
    def add(m, P):
        PRED.setdefault(m, []).extend(P)
    P5 = colour_P5(lr_model(D), D["U"])
    ours = [pipe(t, P5, D["MEANS"], DEFAULT, D["PATCH"]) for t in T]
    new = [pipe(t, P5, D["MEANS"], NEWP, D["PATCH"]) for t in T]
    p08 = [pipe(t, P5, D["MEANS"], P08, D["PATCH"]) for t in T]
    hyb = [merged(ours[i], Y[512][i], 0.25, 15) for i in range(n)]
    add("Ours (current) LR 0.6", ours); add("NEW rules, ours only", new)
    add("Hybrid: ours + YOLO 512", hyb); add("NEW rules + YOLO (chosen)", [merged(new[i], Y[512][i], CH["C"], 15) for i in range(n)])
    add(REC, [merged(p08[i], Y[512][i], 0.25, 15) for i in range(n)])
    add("YOLO 512/0.10", [[(a, b, "white") for a, b, q in y if q >= 0.10] for y in Y[512]])
    add("YOLO their exact 1376/0.5", [[(a, b, "white") for a, b, q in y if q >= 0.5] for y in Y[1376]])
    for v in XV:
        add("Xu 2018 %s (white only)" % v, [[(a, b, "white") for a, b, q in x if q >= XCUT[v]] for x in X[v]])
        if v != "published":
            add("Ours + Xu (%s) whites" % v, [merged(ours[i], X[v][i], XCUT[v], 15) for i in range(n)])
            add("Pink gate 0.8 + Xu (%s)" % v, [merged(p08[i], X[v][i], XCUT[v], 15) for i in range(n)])
    PP = {}
    for name, (h, rule) in FROZEN.items():
        Pp, Pw = colour_probs(make_clf(name, h).fit(D["X"], D["y"]), D["U"]); PP[name] = (Pp, Pw)
        if name != "LR":
            add(name + " tuned", [run_tile(t, Pp, Pw, rule, DEFAULT_CLEAN, D["MEANS"]) for t in T])
    for p in PINK:
        Pp, Pw = PP[p["clf"]]
        xp = [[d for d in run_tile(t, Pp, Pw, p["rule"], DEFAULT_CLEAN, D["MEANS"]) if d[2] == "pink"] for t in T]
        add(P30(p, "Hybrid"), [pink_combo(hyb[i], xp[i], p["how"]) for i in range(n)])
        if p is PINK[0]:
            add(P30(p, "Ours"), [pink_combo(ours[i], xp[i], p["how"]) for i in range(n)])
    print(kind, folder, n, "tiles done", flush=True)

N = len(GT)
SC = {m: np.array([[cnt(GT[i], P[i], c) for c in CL] for i in range(N)], float) for m, P in PRED.items()}   # tile x class x (real, counted, correct)
GROUPS = [("test", "25 Aug", ("8.25.25",)), ("test", "22 Aug", ("8.22.25",)), ("test", "22 + 25 Aug", ("8.22.25", "8.25.25")),
          ("test", "19 Aug", ("8.19.25",)), ("test", "All 3 days", ("8.19.25", "8.22.25", "8.25.25")),
          ("dev", "25 Aug", ("8.25.25",)), ("dev", "22 Aug", ("8.22.25",)), ("dev", "22 + 25 Aug", ("8.22.25", "8.25.25"))]
rng = np.random.default_rng(2026)
F = lambda a: 2 * a.sum(0)[2] / max(a.sum(0)[0] + a.sum(0)[1], 1e-9)
def r2(g, p):
    return float(np.corrcoef(g, p)[0, 1] ** 2) if g.std() > 0 and p.std() > 0 else float("nan")
with open(os.path.join(OUT, "count_error.csv"), "w") as fh:
    w = csv.writer(fh)
    w.writerow("tiles,group,method,class,tiles_n,real,counted,total_pct_error,MAE,MAE_lo,MAE_hi,RMSE,bias,R2,F1,s_per_full_image".split(","))
    for kind, g, days in GROUPS:
        idx = np.array([i for i in range(N) if TAG[i][0] == kind and TAG[i][1] in days]); B = idx[rng.integers(0, len(idx), (2000, len(idx)))]
        for m in SC:
            sec = np.mean([seconds(m, d) for d in days])
            for j, c in enumerate(CL):
                a = SC[m][:, j]; gt, pr = a[idx, 0], a[idx, 1]; e = pr - gt
                bt = [np.abs(a[b, 1] - a[b, 0]).mean() for b in B]
                w.writerow([kind, g, m, c, len(idx), int(gt.sum()), int(pr.sum()), "%+.1f" % (100 * e.sum() / max(gt.sum(), 1)),
                            "%.2f" % np.abs(e).mean(), "%.2f" % np.percentile(bt, 2.5), "%.2f" % np.percentile(bt, 97.5),
                            "%.2f" % np.sqrt((e ** 2).mean()), "%+.2f" % e.mean(), "%.3f" % r2(gt, pr), "%.3f" % F(a[idx]), "%.1f" % sec])
print("Saved count_error.csv in", OUT)
# per tile: real, counted, correct (correct can never exceed real; counted - correct = false finds)
with open(os.path.join(OUT, "count_per_tile.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["tiles", "date", "tile_no", "method", "class", "real", "counted", "correct"])
    for m in SC:
        for i in range(N):
            for j, c in enumerate(CL):
                w.writerow([TAG[i][0], TAG[i][1], i, m, c] + [int(v) for v in SC[m][i, j]])
print("Saved count_per_tile.csv")
# check: F1 here must equal 35's scores.csv for every method they share
old = {(r["tiles"], r["group"], r["method"], r["class"]): r["F1"] for r in csv.DictReader(open(os.path.join(OUT, "scores.csv")))}
new = {(r["tiles"], r["group"], r["method"], r["class"]): r["F1"] for r in csv.DictReader(open(os.path.join(OUT, "count_error.csv")))}
same = [k for k in old if k in new]
print("F1 check against 35_report_tables: %d / %d identical" % (sum(old[k] == new[k] for k in same), len(same)))

# Petti & Li 2022: count per tile only
PF = os.path.join(RESULTS, "petti", "counts.csv")
if os.path.exists(PF):
    R = list(csv.DictReader(open(PF))); kind_of = lambda s: "dev" if not s.startswith("new_") else "test"
    sec = np.median([float(r["seconds"]) for r in R]) * (8192 * 6144) / (900 * 600)          # tile time scaled to a full image
    with open(os.path.join(OUT, "count_error_petti.csv"), "w") as fh:
        w = csv.writer(fh); w.writerow("tiles,group,method,compared_with,tiles_n,real,counted,total_pct_error,MAE,MAE_lo,MAE_hi,RMSE,bias,R2,s_per_full_image".split(","))
        for kind, g, days in GROUPS:
            sel = [r for r in R if kind_of(r["set"]) == kind and r["set"].replace("new_", "") in days]
            for col, lab in (("real_any", "all flowers"), ("real_white", "white flowers")):
                gt = np.array([float(r[col]) for r in sel]); pr = np.array([float(r["counted"]) for r in sel]); e = pr - gt
                B = rng.integers(0, len(sel), (2000, len(sel))); bt = [np.abs(e[b]).mean() for b in B]
                w.writerow([kind, g, "Petti & Li 2022 WS-Count", lab, len(sel), int(gt.sum()), "%.1f" % pr.sum(), "%+.1f" % (100 * e.sum() / max(gt.sum(), 1)),
                            "%.2f" % np.abs(e).mean(), "%.2f" % np.percentile(bt, 2.5), "%.2f" % np.percentile(bt, 97.5), "%.2f" % np.sqrt((e ** 2).mean()),
                            "%+.2f" % e.mean(), "%.3f" % r2(gt, pr), "%.1f" % sec])
    print("Saved count_error_petti.csv")
