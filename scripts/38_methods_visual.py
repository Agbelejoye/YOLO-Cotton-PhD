#!/usr/bin/env python3
#===================================================
# 38_methods_visual.py  (every METHOD shown the way Cotton_Flowers / validate_new_images.py shows ours:
#                        5 corner crops of a WHOLE image, "Cropped Image - ringed" | "Final Output",
#                        flowers in real colour on black, yellow ring = white, magenta ring = pink)
#
#   RUN:  cd /Users/mac/Documents/Cotton-PhD-Work
#         /usr/bin/python3 scripts/38_methods_visual.py                       (one image per day, the 5 best methods: 6 panels)
#         /usr/bin/python3 scripts/38_methods_visual.py day_08-25 S1041154.JPG
#         /usr/bin/python3 scripts/38_methods_visual.py --methods ours,rec,QDA,yolo512
#         /usr/bin/python3 scripts/38_methods_visual.py --all          (every method)
#         /usr/bin/python3 scripts/38_methods_visual.py --size 750x1500   (smaller crops = more zoomed in)
#         /usr/bin/python3 scripts/38_methods_visual.py noshow         (only save the pictures)
#   YOLO boxes come from results/yolo_visual/<day>/yolo_<image>.csv. If an image has none yet:
#         .venv/bin/python scripts/38a_yolo_boxes.py day_08-19 S1038807.JPG
#
#   On screen, for each crop: ONE window = the cropped image + the Final Output of every method,
#   titled with its White / Pink count in that crop. ENTER = next crop.
#   Saved in results/methods_visual/<day>/:
#     <image>_<crop>_ALL.png          the window above
#     <image>_<crop>_<method>.png     Cropped Image - ringed | Final Output, one method (the Cotton_Flowers look)
#     counts.csv                      whole-image White / Pink count and seconds, per method
#   Methods, settings and cleanup are exactly those in the Word report (frozen settings).
#   Reads only (local copies in Cotton-Flowers.PY/IMAGES/by_day); writes only into results/methods_visual/.
#===================================================
import os, sys
try:                                             # the Run button may use .venv (YOLO only, no sklearn): switch to /usr/bin/python3
    import sklearn
except ImportError:
    os.execv("/usr/bin/python3", ["/usr/bin/python3"] + sys.argv)
import os, sys, csv, json, time, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flex_common import *
from matplotlib import pyplot as plt

LOCAL = os.path.join(OLD_PROJECT, "IMAGES/by_day")
DEFAULT_IMAGES = {"day_08-19": "S1038807.JPG", "day_08-22": "S1039581.JPG", "day_08-25": "S1040917.JPG"}
# the 5 best methods on the 50 test tiles (all-flower F1, all 3 days, Word report):
#   Hybrid + NB pink 0.776 | RECOMMENDED 0.774 | Hybrid + QDA pink 0.769 | Hybrid + SVM pink 0.769 | Hybrid + MLP pink 0.769
#   (Hybrid + LR pink 0.774 and pink 0.8 + YOLO 0.15 0.773 are left out: they give the same flowers as RECOMMENDED)
BEST5 = ["rec", "hyb_NB", "hyb_QDA", "hyb_SVM", "hyb_MLP"]
MAIN = BEST5
ALL = ["ours", "ours08", "rec", "pre", "hyb", "yolo512", "MLP", "RF", "SVM", "NB", "QDA", "AdaBoost",
       "hyb_QDA", "hyb_NB", "hyb_SVM", "hyb_MLP", "hyb_RF", "hyb_LR"]
NAME = {"ours": "Ours current (LR 0.6)", "ours08": "Ours, pink gate 0.8", "rec": "RECOMMENDED: pink 0.8 + YOLO 0.25",
        "pre": "Pink 0.8 + YOLO 0.15", "hyb": "Current hybrid (ours + YOLO 0.25)", "yolo512": "YOLO 512 alone (conf 0.10)",
        "MLP": "MLP alone", "RF": "RF alone", "SVM": "SVM alone", "NB": "NB alone", "QDA": "QDA alone", "AdaBoost": "AdaBoost alone"}
CLF = {"MLP": "MLP", "RF": "RF", "SVM": "SVM-LinearFast", "NB": "NB", "QDA": "QDA", "AdaBoost": "AdaBoost", "LR": "LR"}
for k in ("QDA", "NB", "SVM", "MLP", "RF", "LR"):
    NAME["hyb_" + k] = "Hybrid + %s pink" % k
PINK = {p["clf"]: p for p in (json.loads(l) for l in open(os.path.join(RESULTS, "test_set", "PINK_FROZEN.txt")) if l.startswith("{"))}
L = open(os.path.join(RESULTS, "test_set", "RULES_FROZEN.txt")).read().splitlines()
CH = json.loads([l for l in L if l.startswith("CHOSEN")][0].split(": ", 1)[1])
P08 = dict(DEFAULT); P08["Tp"] = 0.8
NEWP = dict(DEFAULT); NEWP.update({k: v for k, v in CH.items() if k in DEFAULT})
assert NEWP == P08, "the pre-chosen rules differ from pink gate 0.8 alone"

#--- arguments ---
A = sys.argv[1:]
SHOW = "noshow" not in A
METHODS = ALL if "--all" in A else MAIN
if "--methods" in A:
    METHODS = A[A.index("--methods") + 1].split(",")
VET_H, VET_W = 1500, 3000                        # the crop size of validate_new_images.py
if "--size" in A:
    VET_H, VET_W = [int(v) for v in A[A.index("--size") + 1].split("x")]
days = [a for a in A if a.startswith("day_")]
imgs = [a for a in A if a.upper().endswith(".JPG")]
JOBS = [(days[0], f) for f in imgs] if days and imgs else [(d, DEFAULT_IMAGES[d]) for d in (days or ["day_08-25", "day_08-22", "day_08-19"])]

#--- a mask -> class image (0 none, 1 white, 2 pink) + detections, the way the pipeline counts blobs ---
def blobs(mask, DATA, MEANS, keep=False):         # keep = also return the label image (needed for ours only)
    num, lab, stats, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    cls = np.zeros(num, np.uint8); det = []
    for i in range(1, num):
        x, y, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        pk = is_pink_blob(DATA[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i], MEANS)
        cls[i] = 2 if pk else 1
        det.append(dict(x=float(cen[i][0]), y=float(cen[i][1]), c="pink" if pk else "white", r=max(10, max(w, h) // 2 + 6), kind="blob", id=i))
    return dict(img=cls[lab], lab=lab if keep else None, det=det)

def clf_mask(P, rule, DATA, MEANS, idx):         # = tune_common.run_tile, on the whole image
    p, w = P[0][idx], P[1][idx]
    FLOWER = (p + w >= rule["Tsum"]) if rule.get("Tsum") else ((w >= rule["Tw"]) | (p >= rule["Tp"]))
    return clean_mask(FLOWER, DEFAULT_CLEAN["ksize"], DEFAULT_CLEAN["min_area"], PCA_THRESH, ASPECT_THRESH,
                      data=DATA, means=MEANS, pink_dist=PINK_DIST, white_min=DEFAULT_CLEAN["white_min"], white_bright=WHITE_BRIGHT,
                      white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND,
                      green_dilate=GREEN_DILATE, green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND,
                      fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG, small_pink_area=SMALL_PINK_AREA,
                      brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN)

def add_yolo(base, boxes, C):                    # = tune_common.merged: YOLO boxes (conf >= C) not within 15 px of ours
    img = base["img"].copy(); det = list(base["det"])
    for x1, y1, x2, y2, q in boxes:
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        if q >= C and all(np.hypot(x - d["x"], y - d["y"]) > 15 for d in det):
            a, b, c, e = int(x1), int(y1), int(x2) + 1, int(y2) + 1
            reg = img[b:e, a:c]; reg[reg == 0] = 1
            det.append(dict(x=x, y=y, c="white", r=max(10, max(c - a, e - b) // 2 + 6), kind="box", box=(a, b, c, e)))
    return dict(img=img, lab=base["lab"], det=det)

def replace_pink(base, X):                       # = tune_common.pink_combo(..., "replace")
    img = base["img"].copy(); img[img == 2] = 0
    XP = [d for d in X["det"] if d["c"] == "pink"]
    det = []
    for d in base["det"]:
        if d["c"] == "pink":
            continue
        if any(np.hypot(d["x"] - q["x"], d["y"] - q["y"]) <= PINK_M for q in XP):
            if d["kind"] == "blob":
                img[base["lab"] == d["id"]] = 0
            else:
                a, b, c, e = d["box"]; reg = img[b:e, a:c]; reg[reg == 1] = 0
            continue
        det.append(d)
    img[X["img"] == 2] = 2
    return dict(img=img, lab=None, det=det + XP)

def two(crop, R, y0, x0):                        # Cropped - ringed | Final output (flowers on black), as circle_flowers()
    H, W = crop.shape[:2]
    ringed = crop.copy(); out = crop.copy(); out[R["img"][y0:y0 + H, x0:x0 + W] == 0] = 0
    t = max(2, W // 500); nw = npk = 0
    for d in R["det"]:
        x, y = d["x"] - x0, d["y"] - y0
        if 0 <= x < W and 0 <= y < H:
            col = (255, 0, 255) if d["c"] == "pink" else (255, 230, 0)
            npk += d["c"] == "pink"; nw += d["c"] == "white"
            for im in (ringed, out):
                cv2.circle(im, (int(x), int(y)), int(d["r"]) + 2 * t, col, t)
    return ringed, out, nw, npk

OUTROOT = os.path.join(RESULTS, "methods_visual")
for day, fn in JOBS:
    date = DATES[day]; stem = os.path.splitext(fn)[0]
    OUT = os.path.join(OUTROOT, day); os.makedirs(OUT, exist_ok=True)
    ycsv = os.path.join(RESULTS, "yolo_visual", day, "yolo_%s.csv" % stem)
    if not os.path.exists(ycsv) and any(m in METHODS for m in ("rec", "pre", "hyb", "yolo512") + tuple(k for k in METHODS if k.startswith("hyb_"))):
        print("No YOLO boxes for %s yet. Run first:\n   .venv/bin/python scripts/38a_yolo_boxes.py %s %s" % (fn, day, fn)); continue
    BOX = [tuple(float(v) for v in r) for r in rows(ycsv)] if os.path.exists(ycsv) else []
    print("\n==== %s  %s  (%s)" % (day, fn, date), flush=True)
    path = os.path.join(LOCAL, day, fn)
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB); DATA = img.astype(np.int32)
    extra, _ = calibration_for(day, path, DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
    X, y = load_training_classes(TRAIN_CSV, extra); X = X.astype(float); MEANS = class_color_means(TRAIN_CSV, extra)
    PATCH = white_patch_model(WHITE_PATCH.get(day)) if USE_WHITE_PATCH else None
    keys = (DATA[..., 0] << 16) | (DATA[..., 1] << 8) | DATA[..., 2]
    U, inv = np.unique(keys.ravel(), return_inverse=True); idx = inv.reshape(DATA.shape[:2]).astype(np.int32); del keys, inv
    t = dict(DATA=DATA, idx=idx)
    R, SEC = {}, {}
    def need(*k):
        return any(m in METHODS for m in k)
    if need("ours", "hyb", *["hyb_" + k for k in CLF]):
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            m_lr = logistic_regression_multiclass(X, y)
        P5 = colour_P5(m_lr, U)
        _, st = pipe(t, P5, MEANS, DEFAULT, PATCH, stages=True); R["ours"] = blobs(st["final"], DATA, MEANS, keep=True); SEC["ours"] = time.perf_counter() - t0
        R["hyb"] = add_yolo(R["ours"], BOX, 0.25); SEC["hyb"] = SEC["ours"]
    if need("ours08", "rec", "pre"):
        t0 = time.perf_counter()
        if "P5" not in dir():
            with contextlib.redirect_stdout(io.StringIO()):
                m_lr = logistic_regression_multiclass(X, y)
            P5 = colour_P5(m_lr, U)
        _, st = pipe(t, P5, MEANS, P08, PATCH, stages=True); R["ours08"] = blobs(st["final"], DATA, MEANS); SEC["ours08"] = time.perf_counter() - t0
        R["rec"] = add_yolo(R["ours08"], BOX, 0.25); R["pre"] = add_yolo(R["ours08"], BOX, CH["C"]); SEC["rec"] = SEC["pre"] = SEC["ours08"]
    if "yolo512" in METHODS:
        R["yolo512"] = add_yolo(dict(img=np.zeros(DATA.shape[:2], np.uint8), lab=None, det=[]), BOX, 0.10); SEC["yolo512"] = 0
    for k, name in CLF.items():
        if need(k, "hyb_" + k):
            t0 = time.perf_counter()
            P = colour_probs(make_clf(name, FROZEN[name][0]).fit(X, y), U)
            if k in METHODS:
                R[k] = blobs(clf_mask(P, FROZEN[name][1], DATA, MEANS, idx), DATA, MEANS); SEC[k] = time.perf_counter() - t0
            if "hyb_" + k in METHODS:
                Xp = blobs(clf_mask(P, PINK[name]["rule"], DATA, MEANS, idx), DATA, MEANS)
                R["hyb_" + k] = replace_pink(R["hyb"], Xp); SEC["hyb_" + k] = SEC["hyb"] + time.perf_counter() - t0
    if "P5" in dir():
        del P5
    print()
    #--- whole-image counts ---
    with open(os.path.join(OUT, "counts_%s.csv" % stem), "w") as fh:
        w = csv.writer(fh)
        for m in METHODS:
            nw = sum(d["c"] == "white" for d in R[m]["det"]); npk = sum(d["c"] == "pink" for d in R[m]["det"])
            w.writerow([fn, NAME[m], nw, npk, "%.0f" % SEC[m]])
            print("  %-36s whole image:  White %4d   Pink %4d   (our part %.0f s; YOLO adds ~45 s where used)" % (NAME[m], nw, npk, SEC[m]))
    #--- 5 corner crops, as in validate_new_images.py ---
    H, W = img.shape[:2]; ch, cw = min(VET_H, H), min(VET_W, W)
    corners = [("Top-Left", 0, 0), ("Top-Right", 0, W - cw), ("Center", (H - ch) // 2, (W - cw) // 2),
               ("Bottom-Left", H - ch, 0), ("Bottom-Right", H - ch, W - cw)]
    for label, y0, x0 in corners:
        crop = img[y0:y0 + ch, x0:x0 + cw]
        n = len(METHODS) + 1; ncol = 3 if n > 4 else 2; nrow = (n + ncol - 1) // ncol
        big = plt.figure(figsize=(7.2 * ncol, 3.9 * nrow))
        ax = big.add_subplot(nrow, ncol, 1); ax.imshow(crop); ax.set_title("Cropped Image", fontsize=10)
        for j, m in enumerate(METHODS, start=2):
            ringed, final, nw, npk = two(crop, R[m], y0, x0)
            ax = big.add_subplot(nrow, ncol, j); ax.imshow(final)
            ax.set_title("%s  (White- %d  &  Pink- %d)" % (NAME[m], nw, npk), fontsize=10, fontweight="bold" if m == "rec" else "normal")
            f = plt.figure(figsize=(16, 7))                 # the Cotton_Flowers two-panel look, one per method
            for jj, (tt, dd) in enumerate([("Cropped Image - ringed", ringed), ("Final Output - %s  (White- %d  &  Pink- %d)" % (NAME[m], nw, npk), final)], start=1):
                a2 = f.add_subplot(1, 2, jj); a2.imshow(dd); a2.set_title(tt)
            f.suptitle("%s   %s   %s   (yellow ring = white, magenta ring = pink)" % (day, fn, label)); f.tight_layout()
            f.savefig(os.path.join(OUT, "%s_%s_%s.png" % (stem, label, m)), dpi=95); plt.close(f)
        big.suptitle("%s   %s   %s   - every method's Final Output  (yellow ring = white, magenta ring = pink)" % (day, fn, label)); big.tight_layout()
        big.savefig(os.path.join(OUT, "%s_%s_ALL.png" % (stem, label)), dpi=95)
        if SHOW:
            plt.show(block=False); plt.pause(0.5)
            try:
                input("   >> %s %s: methods compared  --  press ENTER for the next crop... " % (fn, label))
            except (SystemError, EOFError):             # macOS window + terminal clash: wait for the window instead
                print("\n   (ENTER not available here: CLOSE the window to see the next crop)", flush=True)
                while plt.fignum_exists(big.number):
                    plt.pause(0.3)
        plt.close("all")
    del DATA, img, idx, t, R
    print("Pictures in", OUT)
