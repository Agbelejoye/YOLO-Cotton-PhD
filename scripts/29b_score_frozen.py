#!/usr/bin/env python3
#===================================================
# 29b_score_frozen.py  (the INDEPENDENT test: every frozen method, once, on the 50 new marked tiles)
#
#   RUN:  .venv/bin/python scripts/29a_yolo_new_tiles.py        (YOLO boxes first)
#         /usr/bin/python3 scripts/29b_score_frozen.py
#
#   Settings = results/test_set/FROZEN_SETTINGS.txt (written 2026-11-11, before the tiles were marked).
#   Nothing is chosen here. Same training points, features, cleanup and scoring as before
#   (one-to-one matching within 30 px).
#   "Ours (current)" is the full pipeline exactly as 07a runs it, so on 19 Aug it also uses
#   that day's white-patch spot check (USE_WHITE_PATCH in USER_PARS.py; 22 and 25 Aug have none).
#   "LR 0.6 (same relation)" is the same model through the shared code WITHOUT the spot check,
#   so it can be compared with the other classifiers on equal terms.
#   Writes results/test_set/new_scores.csv and new_paired.csv
#===================================================
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_common import *                         # (moves into the old project folder)
from logistic_regression import logistic_regression_multiclass, class_map, flower_prob_map, white_patch_model
from filters import add_missed_white

DAYS = ("8.19.25", "8.22.25", "8.25.25")
CL = ("any", "white", "pink")
FROZEN = [                                        # name, classifier settings, decision rule
    ("LR 0.6 (same relation)", "LR",             dict(C=1, cw=None),                                     dict(Tsum=0.6)),
    ("MLP tuned",              "MLP",            dict(hidden=[100], act="logistic", alpha=0.5),          dict(Tw=0.6, Tp=0.6)),
    ("RF tuned",               "RF",             dict(n=50, depth=None, mf="sqrt", leaf=1),              dict(Tsum=0.8)),
    ("SVM-LinearFast tuned",   "SVM-LinearFast", dict(C=1, cw=None),                                     dict(Tw=0.6, Tp=0.6)),
    ("NB tuned",               "NB",             dict(vs=0.5, uniform=True),                             dict(Tw=0.9, Tp=0.6)),
    ("QDA tuned",              "QDA",            dict(reg=0.5),                                          dict(Tw=0.9, Tp=0.6)),
    ("AdaBoost tuned",         "AdaBoost",       dict(n=200, lr=0.1),                                    dict(Tsum=0.4)),
]

def ours_current(day, D):                          # exactly 07a_run_ours_on_tiles.py
    first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
    extra, _ = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
    X, c = load_training_classes(TRAIN_CSV, extra)
    model = logistic_regression_multiclass(X, c)
    PATCH = white_patch_model(WHITE_PATCH.get(day)) if USE_WHITE_PATCH else None
    out = []
    for t in D["T"]:
        DATA = t["DATA"]
        CLASSMAP = class_map(DATA, model); FPROB = flower_prob_map(DATA, model)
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
        out.append(p)
    return out

def merged(base, boxes, C, M):                     # same as 17_hybrid / 26b
    out = list(base)
    for x, y, q in boxes:
        if q >= C and all(np.hypot(x - a, y - b) > M for a, b, _ in out):
            out.append((x, y, "white"))
    return out

PRED = {}; GT = []; DAYCOL = []
for date in DAYS:
    day = [k for k, v in DATES.items() if v == date][0]
    D = load_day(date, "new_" + date)
    folder = os.path.join(RESULTS, "test_set", "new_" + date)
    GT += [t["gt"] for t in D["T"]]; DAYCOL += [date] * len(D["T"])
    def add(m, preds):
        PRED.setdefault(m, []).extend(preds)
    ours = ours_current(day, D)
    Y = {s: [[(float(r[0]), float(r[1]), float(r[3])) for r in rows(os.path.join(folder, "yolo_%d" % s, t["name"] + ".csv"))] for t in D["T"]] for s in (512, 1376)}
    add("Ours (current) LR 0.6 full pipeline", ours)
    add("Hybrid: ours + YOLO 512 C.25 M15", [merged(ours[i], Y[512][i], 0.25, 15) for i in range(len(ours))])
    add("YOLO their exact 1376/0.5", [[(a, b, "white") for a, b, q in Y[1376][i] if q >= 0.5] for i in range(len(ours))])
    add("YOLO 512/0.10 (Nov 1)", [[(a, b, "white") for a, b, q in Y[512][i] if q >= 0.10] for i in range(len(ours))])
    for m, n, h, rule in FROZEN:
        model = make_clf(n, h).fit(D["X"], D["y"])
        Pp, Pw = colour_probs(model, D["U"])
        add(m, [run_tile(t, Pp, Pw, rule, DEFAULT_CLEAN, D["MEANS"]) for t in D["T"]])
    print(date, len(D["T"]), "tiles done", flush=True)

N = len(GT); DAYCOL = np.array(DAYCOL)
SC = {m: np.array([[cnt(GT[i], P[i], c) for c in CL] for i in range(N)], float) for m, P in PRED.items()}   # tiles x class x 3
rng = np.random.default_rng(2026); B = rng.integers(0, N, (2000, N))
def F(a):
    s = a.sum(0); return 2 * s[2] / max(s[0] + s[1], 1e-9)
out = os.path.join(RESULTS, "test_set")
with open(os.path.join(out, "new_scores.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow("method,class,real,predicted,TP,FP,FN,recall,precision,F1,F1_lo,F1_hi,count_error_per_tile,F1_19Aug,F1_22Aug,F1_25Aug".split(","))
    for m in SC:
        for j, c in enumerate(CL):
            a = SC[m][:, j]; s = a.sum(0); bt = [F(a[i]) for i in B]
            w.writerow([m, c, int(s[0]), int(s[1]), int(s[2]), int(s[1] - s[2]), int(s[0] - s[2]), "%.3f" % (s[2] / max(s[0], 1)), "%.3f" % (s[2] / max(s[1], 1)),
                        "%.3f" % F(a), "%.3f" % np.percentile(bt, 2.5), "%.3f" % np.percentile(bt, 97.5), "%.2f" % np.abs(a[:, 0] - a[:, 1]).mean()]
                       + ["%.3f" % F(a[DAYCOL == d]) for d in DAYS])
with open(os.path.join(out, "new_paired.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow("reference,method,class,diff,lo,hi".split(","))
    for ref in ("Ours (current) LR 0.6 full pipeline", "Hybrid: ours + YOLO 512 C.25 M15"):
        for m in SC:
            if m != ref:
                for j, c in enumerate(CL[:2]):
                    A, Z = SC[ref][:, j], SC[m][:, j]
                    d = [F(Z[i]) - F(A[i]) for i in B]
                    w.writerow([ref, m, c, "%+.3f" % (F(Z) - F(A)), "%+.3f" % np.percentile(d, 2.5), "%+.3f" % np.percentile(d, 97.5)])
print("Saved new_scores.csv and new_paired.csv in", out)
