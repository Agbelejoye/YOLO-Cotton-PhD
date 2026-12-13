#!/usr/bin/env python3
#===================================================
# 35b_variant_c025.py  (one extra row for the report: the NEW pink gate 0.8 with the OLD YOLO cut-off 0.25)
#
#   RUN:  /usr/bin/python3 scripts/35b_variant_c025.py      (after 35_report_tables.py)
#   NOT chosen in advance: it was one of the 26 settings that were uniform on the old tiles (search.csv,
#   all 0.810), and it is scored here because 35 showed that keeping YOLO at 0.25 keeps white unchanged.
#   Same groups, same bootstrap seed as 35. Time = the current hybrid (same program, other thresholds).
#   Writes results/report/variant_scores.csv and variant_paired.csv
#===================================================
import os, sys, csv, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *

OUT = os.path.join(RESULTS, "report"); CL = ("any", "white", "pink")
NAME = "Pink gate 0.8 + YOLO 0.25 (variant)"
P = dict(DEFAULT); P["Tp"] = 0.8
TT = {r["method"]: r for r in csv.DictReader(open(os.path.join(RESULTS, "test_set", "by_day_time.csv")))}["Hybrid: ours + YOLO 512"]
SETS = [("8.25.25", "new_8.25.25", "test"), ("8.22.25", "new_8.22.25", "test"), ("8.19.25", "new_8.19.25", "test"),
        ("8.25.25", "8.25.25", "dev"), ("8.22.25", "8.22.25", "dev")]
GT, TAG, REF, VAR = [], [], [], []
for date, folder, kind in SETS:
    D = load_set(date, folder); T = D["T"]
    ydir = os.path.join(RESULTS, "test_set", folder, "yolo_512") if kind == "test" else os.path.join(TUNING, "yolo", date, "512")
    Y = [[(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(ydir, t["name"] + ".csv"))] for t in T]
    P5 = colour_P5(lr_model(D), D["U"])
    for i, t in enumerate(T):
        GT.append(t["gt"]); TAG.append((kind, date))
        REF.append(merged(pipe(t, P5, D["MEANS"], DEFAULT, D["PATCH"]), Y[i], 0.25, 15))
        VAR.append(merged(pipe(t, P5, D["MEANS"], P, D["PATCH"]), Y[i], 0.25, 15))
    print(kind, folder, "done", flush=True)
N = len(GT)
SR = np.array([[cnt(GT[i], REF[i], c) for c in CL] for i in range(N)], float)
SV = np.array([[cnt(GT[i], VAR[i], c) for c in CL] for i in range(N)], float)
GROUPS = [("test", "25 Aug", ("8.25.25",)), ("test", "22 Aug", ("8.22.25",)), ("test", "22 + 25 Aug", ("8.22.25", "8.25.25")),
          ("test", "19 Aug", ("8.19.25",)), ("test", "All 3 days", ("8.19.25", "8.22.25", "8.25.25")),
          ("dev", "25 Aug", ("8.25.25",)), ("dev", "22 Aug", ("8.22.25",)), ("dev", "22 + 25 Aug", ("8.22.25", "8.25.25"))]
rng = np.random.default_rng(2026)
F = lambda a: 2 * a.sum(0)[2] / max(a.sum(0)[0] + a.sum(0)[1], 1e-9)
with open(os.path.join(OUT, "variant_scores.csv"), "w") as f1, open(os.path.join(OUT, "variant_paired.csv"), "w") as f2:
    w1, w2 = csv.writer(f1), csv.writer(f2)
    w1.writerow("tiles,group,method,class,real,predicted,TP,FP,FN,recall,precision,F1,F1_lo,F1_hi,s_per_full_image".split(","))
    w2.writerow("tiles,group,method,class,diff_vs_current_hybrid,lo,hi".split(","))
    for kind, g, days in GROUPS:
        idx = np.array([i for i in range(N) if TAG[i][0] == kind and TAG[i][1] in days]); B = idx[rng.integers(0, len(idx), (2000, len(idx)))]
        sec = np.mean([float(TT[d]) for d in days])
        for j, c in enumerate(CL):
            a, r = SV[:, j], SR[:, j]; s = a[idx].sum(0); bt = [F(a[b]) for b in B]; d = [F(a[b]) - F(r[b]) for b in B]
            w1.writerow([kind, g, NAME, c, int(s[0]), int(s[1]), int(s[2]), int(s[1] - s[2]), int(s[0] - s[2]), "%.3f" % (s[2] / max(s[0], 1)),
                         "%.3f" % (s[2] / max(s[1], 1)), "%.3f" % F(a[idx]), "%.3f" % np.percentile(bt, 2.5), "%.3f" % np.percentile(bt, 97.5), "%.1f" % sec])
            w2.writerow([kind, g, NAME, c, "%+.3f" % (F(a[idx]) - F(r[idx])), "%+.3f" % np.percentile(d, 2.5), "%+.3f" % np.percentile(d, 97.5)])
            print(kind, g, c, "F1 %.3f (current hybrid %.3f)" % (F(a[idx]), F(r[idx])))
print("Saved variant_scores.csv and variant_paired.csv in", OUT)
