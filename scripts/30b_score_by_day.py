#!/usr/bin/env python3
#===================================================
# 30b_score_by_day.py  (new tiles: every frozen method + the frozen PINK choice, per day and all days,
#                       with the time each method needs for one full image)
#
#   RUN:  .venv/bin/python scripts/29a_yolo_new_tiles.py      (YOLO boxes)
#         .venv/bin/python scripts/30c_yolo_time.py           (YOLO time, one core)
#         /usr/bin/python3 scripts/30a_pink_choose.py         (pink choice on the OLD tiles -> PINK_FROZEN.txt)
#         /usr/bin/python3 scripts/30b_score_by_day.py
#
#   Nothing is chosen here: settings = FROZEN_SETTINGS.txt and PINK_FROZEN.txt.
#   Time = one core, seconds per full 8192 x 6144 image (tile time x pixels; YOLO: 143 windows),
#          classify every pixel + cleanup (+ YOLO, + the pink classifier when a method uses them).
#   Writes results/test_set/by_day_scores.csv, by_day_paired.csv, by_day_time.csv
#===================================================
import os, sys, csv, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_common import *
from logistic_regression import logistic_regression_multiclass, class_map, flower_prob_map, white_patch_model
from filters import add_missed_white

DAYS = ("8.19.25", "8.22.25", "8.25.25")
CL = ("any", "white", "pink")
TILE_TO_FULL = 8192 * 6144 / (900 * 600)
lines = open(os.path.join(RESULTS, "test_set", "PINK_FROZEN.txt")).read().splitlines()
PINK = [json.loads(l) for l in lines if l.startswith("{")]          # first = the frozen choice, rest = secondary
OURS, HYB = "Ours (current) LR 0.6", "Hybrid: ours + YOLO 512"
PNAME = lambda p, b: "%s + %s pink (%s%s)" % (b, p["clf"], "Tsum %.1f" % p["rule"]["Tsum"] if "Tsum" in p["rule"] else "Tw %.1f/Tp %.1f" % (p["rule"]["Tw"], p["rule"]["Tp"]), "" if p is PINK[0] else ", secondary")

def ours_current(day, D):                           # exactly 07a_run_ours_on_tiles.py, timed
    first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
    extra, _ = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
    X, c = load_training_classes(TRAIN_CSV, extra)
    t0 = time.perf_counter(); model = logistic_regression_multiclass(X, c); tr = time.perf_counter() - t0
    PATCH = white_patch_model(WHITE_PATCH.get(day)) if USE_WHITE_PATCH else None
    out, tc, tk = [], 0.0, 0.0
    for t in D["T"]:
        DATA = t["DATA"]
        t0 = time.perf_counter()
        CLASSMAP = class_map(DATA, model); FPROB = flower_prob_map(DATA, model)
        t1 = time.perf_counter()
        FLOWER = ((CLASSMAP == 3) | (CLASSMAP == 4)) & (FPROB >= CONF_THRESH)
        st = clean_mask(FLOWER, OPEN_KSIZE, MIN_FLOWER_AREA, PCA_THRESH, ASPECT_THRESH,
                        data=DATA, means=D["MEANS"], pink_dist=PINK_DIST, white_min=WHITE_MIN, white_bright=WHITE_BRIGHT,
                        white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND,
                        green_dilate=GREEN_DILATE, green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND,
                        fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG, small_pink_area=SMALL_PINK_AREA,
                        brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN, return_stages=True)
        fm = st["6_fp"]
        if PATCH is not None:
            fm, _ = add_missed_white(fm, DATA, CLASSMAP, FPROB, PATCH, WHITE_PATCH_MERGE, GREEN_DILATE, GREEN_MIN_INT, VEG_EXG)
        num, lab, stats, cen = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
        p = []
        for i in range(1, num):
            x, y, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
            pk = is_pink_blob(DATA[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i], D["MEANS"])
            p.append((float(cen[i][0]), float(cen[i][1]), "pink" if pk else "white"))
        tk += time.perf_counter() - t1; tc += t1 - t0
        out.append(p)
    n = len(D["T"])
    return out, dict(train=tr, classify=tc / n * TILE_TO_FULL, cleanup=tk / n * TILE_TO_FULL)

def classifier(n, h, rule, D):                      # timed: every pixel classified directly (as a full run does)
    t0 = time.perf_counter(); model = make_clf(n, h).fit(D["X"], D["y"]); tr = time.perf_counter() - t0
    tc = 0.0
    for t in D["T"]:
        F = make_features(t["DATA"][..., 0], t["DATA"][..., 1], t["DATA"][..., 2]).reshape(-1, 6).astype(float)
        t0 = time.perf_counter(); model.predict_proba(F); tc += time.perf_counter() - t0
    Pp, Pw = colour_probs(model, D["U"])             # same numbers, computed once per colour
    t0 = time.perf_counter(); P = [run_tile(t, Pp, Pw, rule, DEFAULT_CLEAN, D["MEANS"]) for t in D["T"]]; tk = time.perf_counter() - t0
    k = len(D["T"])
    return P, dict(train=tr, classify=tc / k * TILE_TO_FULL, cleanup=tk / k * TILE_TO_FULL)

def tot(*T):
    return sum(t["classify"] + t["cleanup"] + t.get("yolo", 0) for t in T)

PRED, TIME, GT, DAYCOL = {}, {}, [], []
for date in DAYS:
    day = [k for k, v in DATES.items() if v == date][0]
    D = load_day(date, "new_" + date); folder = os.path.join(RESULTS, "test_set", "new_" + date)
    GT += [t["gt"] for t in D["T"]]; DAYCOL += [date] * len(D["T"])
    yt = {int(r["size"]): float(r["s_per_full_image"]) for r in csv.DictReader(open(os.path.join(folder, "yolo_time.csv")))}
    Y = {s: [[(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(folder, "yolo_%d" % s, t["name"] + ".csv"))] for t in D["T"]] for s in (512, 1376)}
    def add(m, P, sec):
        PRED.setdefault(m, []).extend(P); TIME.setdefault(m, {})[date] = sec
    ours, to = ours_current(day, D)
    hyb = [merged(ours[i], Y[512][i], 0.25, 15) for i in range(len(ours))]
    add(OURS, ours, tot(to)); add(HYB, hyb, tot(to) + yt[512])
    add("YOLO 512/0.10", [[(a, b, "white") for a, b, q in y if q >= 0.10] for y in Y[512]], yt[512])
    add("YOLO their exact 1376/0.5", [[(a, b, "white") for a, b, q in y if q >= 0.5] for y in Y[1376]], yt[1376])
    for n, (h, rule) in FROZEN.items():
        if n != "LR":
            P, tn = classifier(n, h, rule, D); add(n + " tuned", P, tot(tn))
    for p in PINK:
        P, tp = classifier(p["clf"], FROZEN[p["clf"]][0], p["rule"], D)
        xp = [[d for d in q if d[2] == "pink"] for q in P]
        add(PNAME(p, "Hybrid"), [pink_combo(hyb[i], xp[i], p["how"]) for i in range(len(hyb))], tot(to, tp) + yt[512])
        if p is PINK[0]:
            add(PNAME(p, "Ours"), [pink_combo(ours[i], xp[i], p["how"]) for i in range(len(ours))], tot(to, tp))
    print(date, len(D["T"]), "tiles done", flush=True)

N = len(GT); DAYCOL = np.array(DAYCOL)
SC = {m: np.array([[cnt(GT[i], P[i], c) for c in CL] for i in range(N)], float) for m, P in PRED.items()}
rng = np.random.default_rng(2026)
GROUPS = [(d, np.where(DAYCOL == d)[0]) for d in DAYS] + [("all days", np.arange(N))]
BOOT = {g: idx[rng.integers(0, len(idx), (2000, len(idx)))] for g, idx in GROUPS}
def F(a):
    s = a.sum(0); return 2 * s[2] / max(s[0] + s[1], 1e-9)
out = os.path.join(RESULTS, "test_set")
with open(os.path.join(out, "by_day_scores.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow("day,method,class,real,predicted,TP,FP,FN,recall,precision,F1,F1_lo,F1_hi,s_per_full_image".split(","))
    for g, idx in GROUPS:
        for m in SC:
            sec = np.mean(list(TIME[m].values())) if g == "all days" else TIME[m][g]
            for j, c in enumerate(CL):
                a = SC[m][:, j]; s = a[idx].sum(0); bt = [F(a[b]) for b in BOOT[g]]
                w.writerow([g, m, c, int(s[0]), int(s[1]), int(s[2]), int(s[1] - s[2]), int(s[0] - s[2]), "%.3f" % (s[2] / max(s[0], 1)), "%.3f" % (s[2] / max(s[1], 1)),
                            "%.3f" % F(a[idx]), "%.3f" % np.percentile(bt, 2.5), "%.3f" % np.percentile(bt, 97.5), "%.1f" % sec])
with open(os.path.join(out, "by_day_paired.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow("day,reference,method,class,diff,lo,hi".split(","))
    for g, idx in GROUPS:
        for ref in (OURS, HYB):
            for m in SC:
                if m != ref:
                    for j, c in enumerate(CL):
                        A, Z = SC[ref][:, j], SC[m][:, j]
                        d = [F(Z[b]) - F(A[b]) for b in BOOT[g]]
                        w.writerow([g, ref, m, c, "%+.3f" % (F(Z[idx]) - F(A[idx])), "%+.3f" % np.percentile(d, 2.5), "%+.3f" % np.percentile(d, 97.5)])
with open(os.path.join(out, "by_day_time.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["method"] + list(DAYS) + ["mean"])
    for m in TIME:
        w.writerow([m] + ["%.1f" % TIME[m][d] for d in DAYS] + ["%.1f" % np.mean(list(TIME[m].values()))])
print("Saved by_day_scores.csv, by_day_paired.csv, by_day_time.csv in", out)
