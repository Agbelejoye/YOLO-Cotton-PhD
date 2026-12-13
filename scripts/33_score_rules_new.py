#!/usr/bin/env python3
#===================================================
# 33_score_rules_new.py  (the rules frozen by 32, scored ONCE on the 50 new tiles: per day + all days,
#                         and timed on REAL full images, one core)
#
#   RUN:  /usr/bin/python3 scripts/33_score_rules_new.py
#   Methods: current ours / current hybrid / new rules (ours only and + YOLO) / best plain-LR rules /
#            hybrid + QDA pink (30a) / RF, QDA, MLP tuned (for reference)
#   Time: one full 8192 x 6144 image per day from IMAGE_DIR, end to end on one core:
#         unique colours + probabilities once per colour + cleanup (+ YOLO from 30c).
#         "now" = the current program (every pixel classified, twice: class map + flower probability)
#   Writes results/test_set/rules_by_day.csv, rules_paired.csv, rules_time.csv
#===================================================
import os, sys, csv, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *
from logistic_regression import class_map, flower_prob_map

DAYS = ("8.19.25", "8.22.25", "8.25.25"); CL = ("any", "white", "pink")
L = open(os.path.join(RESULTS, "test_set", "RULES_FROZEN.txt")).read().splitlines()
CH = json.loads([l for l in L if l.startswith("CHOSEN")][0].split(": ", 1)[1])
LRB = json.loads([l for l in L if l.startswith("BEST WITH PLAIN LR")][0].split(": ", 1)[1])
PQ = [json.loads(l) for l in open(os.path.join(RESULTS, "test_set", "PINK_FROZEN.txt")) if l.startswith("{")][0]
def prm_of(r):
    p = dict(DEFAULT); p.update({k: v for k, v in r.items() if k in DEFAULT}); return p
def desc(r):
    return "%s Tp %.1f Tw %.1f small-pink %s maxP %.2f area %d whitemin %d, YOLO C %.2f" % (r["clf"], r["Tp"], r["Tw"], "on" if r["small_pink_area"] else "off", r["pink_maxp"], r["min_area"], r["white_min"], r["C"])
CUR_H, NEW_H, NEW_O, LRB_H = "Current hybrid", "NEW rules + YOLO (chosen)", "NEW rules, ours only", "Best plain-LR rules + YOLO"
PRED, GT, DAYC = {}, [], []
for date in DAYS:
    D = load_set(date, "new_" + date); folder = os.path.join(RESULTS, "test_set", "new_" + date)
    GT += [t["gt"] for t in D["T"]]; DAYC += [date] * len(D["T"])
    Y = [[(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(folder, "yolo_512", t["name"] + ".csv"))] for t in D["T"]]
    P = {"LR": colour_P5(lr_model(D), D["U"]), "LRq": colour_P5(lrq_model(D), D["U"])}
    add = lambda m, p: PRED.setdefault(m, []).extend(p)
    cur = [pipe(t, P["LR"], D["MEANS"], DEFAULT, D["PATCH"]) for t in D["T"]]
    new = [pipe(t, P[CH["clf"]], D["MEANS"], prm_of(CH), D["PATCH"]) for t in D["T"]]
    lrb = [pipe(t, P[LRB["clf"]], D["MEANS"], prm_of(LRB), D["PATCH"]) for t in D["T"]]
    add("Current ours", cur); add(CUR_H, [merged(cur[i], Y[i], 0.25, 15) for i in range(len(cur))])
    add(NEW_O, new); add(NEW_H, [merged(new[i], Y[i], CH["C"], 15) for i in range(len(new))])
    if LRB != CH:
        add(LRB_H, [merged(lrb[i], Y[i], LRB["C"], 15) for i in range(len(lrb))])
    q = make_clf("QDA", FROZEN["QDA"][0]).fit(D["X"], D["y"]); Qp = colour_P5(q, D["U"])
    qp = [[d for d in run_tile(t, Qp[:, 3], Qp[:, 4], PQ["rule"], DEFAULT_CLEAN, D["MEANS"]) if d[2] == "pink"] for t in D["T"]]
    add("Current hybrid + QDA pink (30a)", [pink_combo(merged(cur[i], Y[i], 0.25, 15), qp[i], PQ["how"]) for i in range(len(cur))])
    for n in ("RF", "QDA", "MLP"):
        Pn = colour_P5(make_clf(n, FROZEN[n][0]).fit(D["X"], D["y"]), D["U"])
        add(n + " tuned (alone)", [run_tile(t, Pn[:, 3], Pn[:, 4], FROZEN[n][1], DEFAULT_CLEAN, D["MEANS"]) for t in D["T"]])
    add("YOLO 512/0.10 (alone)", [[(a, b, "white") for a, b, c in y if c >= 0.10] for y in Y])
    print(date, "scored", flush=True)

N = len(GT); DAYC = np.array(DAYC)
SC = {m: np.array([[cnt(GT[i], p[i], c) for c in CL] for i in range(N)], float) for m, p in PRED.items()}
rng = np.random.default_rng(2026)
GROUPS = [(d, np.where(DAYC == d)[0]) for d in DAYS] + [("all days", np.arange(N))]
BOOT = {g: idx[rng.integers(0, len(idx), (2000, len(idx)))] for g, idx in GROUPS}
F = lambda a: 2 * a.sum(0)[2] / max(a.sum(0)[0] + a.sum(0)[1], 1e-9)
out = os.path.join(RESULTS, "test_set")
with open(os.path.join(out, "rules_by_day.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow("day,method,class,real,predicted,TP,FP,FN,recall,precision,F1,F1_lo,F1_hi".split(","))
    for g, idx in GROUPS:
        for m in SC:
            for j, c in enumerate(CL):
                a = SC[m][:, j]; s = a[idx].sum(0); bt = [F(a[b]) for b in BOOT[g]]
                w.writerow([g, m, c, int(s[0]), int(s[1]), int(s[2]), int(s[1] - s[2]), int(s[0] - s[2]), "%.3f" % (s[2] / max(s[0], 1)), "%.3f" % (s[2] / max(s[1], 1)),
                            "%.3f" % F(a[idx]), "%.3f" % np.percentile(bt, 2.5), "%.3f" % np.percentile(bt, 97.5)])
with open(os.path.join(out, "rules_paired.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow("day,reference,method,class,diff,lo,hi".split(","))
    for g, idx in GROUPS:
        for m in SC:
            if m != CUR_H:
                for j, c in enumerate(CL):
                    A, Z = SC[CUR_H][:, j], SC[m][:, j]; d = [F(Z[b]) - F(A[b]) for b in BOOT[g]]
                    w.writerow([g, CUR_H, m, c, "%+.3f" % (F(Z[idx]) - F(A[idx])), "%+.3f" % np.percentile(d, 2.5), "%+.3f" % np.percentile(d, 97.5)])

#--- time on REAL full images, one core ---
T = []
for date in DAYS:
    D = load_set(date, "new_" + date); day = D["day"]
    img = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
    DATA = cv2.cvtColor(cv2.imread(os.path.join(IMAGE_DIR, day, img)), cv2.COLOR_BGR2RGB).astype(np.int32)
    yt = {int(r["size"]): float(r["s_per_full_image"]) for r in csv.DictReader(open(os.path.join(RESULTS, "test_set", "new_" + date, "yolo_time.csv")))}
    m_lr = lr_model(D)
    t0 = time.perf_counter(); class_map(DATA, m_lr); flower_prob_map(DATA, m_lr); now_cls = time.perf_counter() - t0
    for name, r, mk in (("current rules", None, lr_model), ("NEW rules", CH, lrq_model if CH["clf"] == "LRq" else lr_model)):
        t0 = time.perf_counter()
        keys = (DATA[..., 0] << 16) | (DATA[..., 1] << 8) | DATA[..., 2]
        U, inv = np.unique(keys.ravel(), return_inverse=True)
        P5 = colour_P5(mk(D), U); t1 = time.perf_counter()
        pipe(dict(DATA=DATA, idx=inv.reshape(DATA.shape[:2])), P5, D["MEANS"], prm_of(r) if r else DEFAULT, D["PATCH"])
        t2 = time.perf_counter()
        T.append([date, img, name, "%.1f" % (t1 - t0), "%.1f" % (t2 - t1), "%.1f" % (t2 - t0), "%.1f" % (t2 - t0 + yt[512]), "%.1f" % now_cls, len(U)])
        print(date, name, "classify %.1f s, cleanup %.1f s, total %.1f s, + YOLO %.1f s | current program classify %.1f s" % (t1 - t0, t2 - t1, t2 - t0, t2 - t0 + yt[512], now_cls), flush=True)
with open(os.path.join(out, "rules_time.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["day", "image", "rules", "classify_s_colour_lookup", "cleanup_s", "total_s", "total_with_YOLO512_s", "current_program_classify_s", "distinct_colours"]); w.writerows(T)
print("CHOSEN:", desc(CH)); print("BEST PLAIN LR:", desc(LRB))
print("Saved rules_by_day.csv, rules_paired.csv, rules_time.csv in", out)
