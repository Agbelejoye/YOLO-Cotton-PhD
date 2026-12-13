#!/usr/bin/env python3
#===================================================
# 35_report_tables.py  (one table set for the Word report: 25 Aug, 22 Aug, 22 + 25 Aug together,
#                       then 19 Aug and all three days; every method of 30b and 33, with time)
#
#   RUN:  /usr/bin/python3 scripts/35_report_tables.py
#   Nothing is chosen here. Settings come from FROZEN_SETTINGS / PINK_FROZEN / RULES_FROZEN.
#   Test tiles  = the 50 NEW tiles (never used for any choice).
#   Development = the OLD 40 tiles (22 and 25 Aug; used to choose the settings, so not a fair test).
#   Time = seconds per full 8192 x 6144 image, one core, from 30b (by_day_time.csv). The new rules run the
#          same program with a different threshold, so they take the time of the current program
#          (checked on real full images in 33: rules_time.csv). Groups of days = mean of the days.
#   Writes results/report/scores.csv and paired.csv
#===================================================
import os, sys, csv, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *

OUT = os.path.join(RESULTS, "report"); os.makedirs(OUT, exist_ok=True)
CL = ("any", "white", "pink")
L = open(os.path.join(RESULTS, "test_set", "RULES_FROZEN.txt")).read().splitlines()
CH = json.loads([l for l in L if l.startswith("CHOSEN")][0].split(": ", 1)[1])
NEWP = dict(DEFAULT); NEWP.update({k: v for k, v in CH.items() if k in DEFAULT})
PINK = [json.loads(l) for l in open(os.path.join(RESULTS, "test_set", "PINK_FROZEN.txt")) if l.startswith("{")]
TT = {r["method"]: r for r in csv.DictReader(open(os.path.join(RESULTS, "test_set", "by_day_time.csv")))}
RULE = lambda r: "Tsum %.1f" % r["Tsum"] if "Tsum" in r else "Tw %.1f/Tp %.1f" % (r["Tw"], r["Tp"])
P30 = lambda p, b: "%s + %s pink (%s%s)" % (b, p["clf"], RULE(p["rule"]), "" if p is PINK[0] else ", secondary")

# method name in this report -> method name in by_day_time.csv (for its time)
TIME_OF = {"Ours (current) LR 0.6": "Ours (current) LR 0.6", "NEW rules, ours only": "Ours (current) LR 0.6",
           "Hybrid: ours + YOLO 512": "Hybrid: ours + YOLO 512", "NEW rules + YOLO (chosen)": "Hybrid: ours + YOLO 512"}
SETS = [("8.25.25", "new_8.25.25", "test"), ("8.22.25", "new_8.22.25", "test"), ("8.19.25", "new_8.19.25", "test"),
        ("8.25.25", "8.25.25", "dev"), ("8.22.25", "8.22.25", "dev")]
PRED, GT, TAG = {}, [], []
for date, folder, kind in SETS:
    D = load_set(date, folder); T = D["T"]; n = len(T)
    GT += [t["gt"] for t in T]; TAG += [(kind, date)] * n
    ydir = (lambda s: os.path.join(RESULTS, "test_set", folder, "yolo_%d" % s)) if kind == "test" else (lambda s: os.path.join(TUNING, "yolo", date, str(s)))
    Y = {s: [[(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(ydir(s), t["name"] + ".csv"))] for t in T] for s in (512, 1376)}
    def add(m, P):
        PRED.setdefault(m, []).extend(P)
    P5 = colour_P5(lr_model(D), D["U"])
    ours = [pipe(t, P5, D["MEANS"], DEFAULT, D["PATCH"]) for t in T]
    new = [pipe(t, P5, D["MEANS"], NEWP, D["PATCH"]) for t in T]
    hyb = [merged(ours[i], Y[512][i], 0.25, 15) for i in range(n)]
    add("Ours (current) LR 0.6", ours); add("NEW rules, ours only", new)
    add("Hybrid: ours + YOLO 512", hyb); add("NEW rules + YOLO (chosen)", [merged(new[i], Y[512][i], CH["C"], 15) for i in range(n)])
    add("YOLO 512/0.10", [[(a, b, "white") for a, b, q in y if q >= 0.10] for y in Y[512]])
    add("YOLO their exact 1376/0.5", [[(a, b, "white") for a, b, q in y if q >= 0.5] for y in Y[1376]])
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
SC = {m: np.array([[cnt(GT[i], P[i], c) for c in CL] for i in range(N)], float) for m, P in PRED.items()}
w_ = lambda kind, days: np.array([i for i in range(N) if TAG[i][0] == kind and TAG[i][1] in days])
GROUPS = [("test", "25 Aug", ("8.25.25",)), ("test", "22 Aug", ("8.22.25",)), ("test", "22 + 25 Aug", ("8.22.25", "8.25.25")),
          ("test", "19 Aug", ("8.19.25",)), ("test", "All 3 days", ("8.19.25", "8.22.25", "8.25.25")),
          ("dev", "25 Aug", ("8.25.25",)), ("dev", "22 Aug", ("8.22.25",)), ("dev", "22 + 25 Aug", ("8.22.25", "8.25.25"))]
rng = np.random.default_rng(2026)
def F(a):
    s = a.sum(0); return 2 * s[2] / max(s[0] + s[1], 1e-9)
REF = "Hybrid: ours + YOLO 512"
with open(os.path.join(OUT, "scores.csv"), "w") as f1, open(os.path.join(OUT, "paired.csv"), "w") as f2:
    w1, w2 = csv.writer(f1), csv.writer(f2)
    w1.writerow("tiles,group,method,class,real,predicted,TP,FP,FN,recall,precision,F1,F1_lo,F1_hi,s_per_full_image".split(","))
    w2.writerow("tiles,group,method,class,diff_vs_current_hybrid,lo,hi".split(","))
    for kind, g, days in GROUPS:
        idx = w_(kind, days); B = idx[rng.integers(0, len(idx), (2000, len(idx)))]
        for m in SC:
            tm = TT[TIME_OF.get(m, m)]; sec = np.mean([float(tm[d]) for d in days])
            for j, c in enumerate(CL):
                a = SC[m][:, j]; s = a[idx].sum(0); bt = [F(a[b]) for b in B]
                w1.writerow([kind, g, m, c, int(s[0]), int(s[1]), int(s[2]), int(s[1] - s[2]), int(s[0] - s[2]),
                             "%.3f" % (s[2] / max(s[0], 1)), "%.3f" % (s[2] / max(s[1], 1)), "%.3f" % F(a[idx]),
                             "%.3f" % np.percentile(bt, 2.5), "%.3f" % np.percentile(bt, 97.5), "%.1f" % sec])
                if m != REF:
                    A = SC[REF][:, j]; d = [F(a[b]) - F(A[b]) for b in B]
                    w2.writerow([kind, g, m, c, "%+.3f" % (F(a[idx]) - F(A[idx])), "%+.3f" % np.percentile(d, 2.5), "%+.3f" % np.percentile(d, 97.5)])
print("Saved scores.csv and paired.csv in", OUT)
