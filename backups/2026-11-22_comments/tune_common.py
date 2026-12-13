#===================================================
# tune_common.py  (shared by 25_tune_classifiers.py, 26_final_comparison.py, 27_runtime.py)
#
#   Same relation for every classifier (wk14 meeting):
#     same training points, same 6 features, same scaler, same test tiles, same cleanup code,
#     same scoring (one-to-one within 30 px).  What may differ: each classifier's own settings
#     and its own decision thresholds, chosen on the OTHER day only.
#   Decision rule:  Tsum  : P(pink) + P(white) >= Tsum
#                   Tw,Tp : P(white) >= Tw  or  P(pink) >= Tp   (white and pink loosened separately)
#===================================================
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"                      # one core per worker, so timings and workers do not fight
import sys, glob, json, itertools, warnings
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
cv2.setNumThreads(1)
warnings.filterwarnings("ignore")
os.chdir(OLD_PROJECT); sys.path.insert(0, OLD_PROJECT)
from USER_PARS import *
from logistic_regression import load_training_classes, class_color_means, make_features
from filters import clean_mask, is_pink_blob
from util_cotton_flowers import calibration_for
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF

TUNING = os.path.join(RESULTS, "tuning")
MATCH_PX = 30
DEFAULT_CLEAN = dict(ksize=OPEN_KSIZE, min_area=MIN_FLOWER_AREA, white_min=WHITE_MIN)

def grid(**k):
    return [dict(zip(k, v)) for v in itertools.product(*k.values())]

#--- every classifier's own settings to try (first group = Dr. Kim's list, widened) ---
GRIDS = {
 "LR":         grid(C=[0.01, 0.1, 1, 10, 100], cw=[None, "balanced"]),
 "SVM-Linear": grid(C=[0.01, 0.1, 0.5, 1, 10], cw=[None, "balanced"]),
 "SVM-LinearFast": grid(C=[0.01, 0.1, 1, 10], cw=[None, "balanced"]),
 "SVM-RBF":    grid(C=[0.5, 1, 10, 100], gamma=[0.01, 0.1, 0.5, 2]),
 "MLP":        grid(hidden=[[20], [100], [50, 50]], act=["logistic", "relu"], alpha=[1e-4, 0.01, 0.5]),
 "RF":         grid(n=[50, 200], depth=[5, 10, None], mf=[1, "sqrt"], leaf=[1, 3]),
 "KNN":        grid(k=[3, 5, 11, 21, 41], w=["uniform", "distance"]),
 "NB":         grid(vs=[1e-9, 1e-5, 1e-3, 1e-2, 0.1, 0.5], uniform=[False, True]),
 "AdaBoost":   grid(n=[50, 200], lr=[0.1, 0.5, 1.0]),
 "QDA":        grid(reg=[0.0, 0.01, 0.1, 0.3, 0.5, 0.8]),
 "GP":         grid(ls=[0.5, 1.0, 2.0]),
}
# Too slow for whole images, so not tuned (their untuned results stay in the record):
#   GP ~8,100 s per image, KNN ~2,240 s, SVM-RBF ~1,260 s, SVM-Linear (SVC) ~500 s.
#   SVM-LinearFast is the same linear SVM idea without the slow solver.
KEPT = ["LR", "SVM-LinearFast", "MLP", "RF", "NB", "AdaBoost", "QDA"]
T_SUM = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
T_W   = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
T_P   = [0.2, 0.3, 0.4, 0.6]
CLEAN_GRID = grid(ksize=[1, 3, 5], min_area=[15, 30], white_min=[30, 60, 90, 120])

def make_clf(name, h):
    if name == "LR":         c = LogisticRegression(C=h["C"], class_weight=h["cw"], max_iter=2000)
    elif name == "SVM-Linear": c = SVC(kernel="linear", C=h["C"], class_weight=h["cw"], probability=True, random_state=0)
    elif name == "SVM-LinearFast": c = CalibratedClassifierCV(LinearSVC(C=h["C"], class_weight=h["cw"], max_iter=5000, random_state=0), cv=3)
    elif name == "SVM-RBF":  c = SVC(C=h["C"], gamma=h["gamma"], probability=True, random_state=0)
    elif name == "MLP":      c = MLPClassifier(hidden_layer_sizes=h["hidden"], activation=h["act"], alpha=h["alpha"], max_iter=2000, random_state=0)
    elif name == "RF":       c = RandomForestClassifier(n_estimators=h["n"], max_depth=h["depth"], max_features=h["mf"], min_samples_leaf=h["leaf"], random_state=0)
    elif name == "KNN":      c = KNeighborsClassifier(h["k"], weights=h["w"])
    elif name == "NB":       c = GaussianNB(var_smoothing=h["vs"], priors=[0.2] * 5 if h["uniform"] else None)
    elif name == "AdaBoost": c = AdaBoostClassifier(n_estimators=h["n"], learning_rate=h["lr"], random_state=0)
    elif name == "QDA":      c = QuadraticDiscriminantAnalysis(reg_param=h["reg"])
    elif name == "GP":       c = GaussianProcessClassifier(kernel=1.0 * RBF(h["ls"]), optimizer=None, random_state=0)
    return make_pipeline(StandardScaler(), c)

def rows(path):
    return [l.strip().split(",") for l in open(path).readlines()[1:] if l.strip()] if os.path.exists(path) else []

#--- one day: the same model data as the pipeline (base points + that day's calibration) and its marked tiles ---
def load_day(date, folder_name=None):       # folder_name: e.g. "new_8.19.25" (default: the date itself)
    day = [k for k, v in DATES.items() if v == date][0]
    folder = os.path.join(RESULTS, "test_set", folder_name or date)
    first = sorted(os.listdir(os.path.join(IMAGE_DIR, day)))[0]
    extra, _ = calibration_for(day, os.path.join(IMAGE_DIR, day, first), DAY_CALIBRATION, DAY_FINGERPRINT, FINGERPRINT_MAX, USE_DAY_CALIBRATION)
    X, y = load_training_classes(TRAIN_CSV, extra)
    MEANS = class_color_means(TRAIN_CSV, extra)
    T = []
    for lab in sorted(glob.glob(os.path.join(folder, "labels", "*.csv"))):
        n = os.path.basename(lab)[:-4]
        BGR = cv2.imread(os.path.join(folder, n + ".png"))
        DATA = cv2.cvtColor(BGR, cv2.COLOR_BGR2RGB).astype(np.int32)
        keys = (DATA[..., 0] << 16) | (DATA[..., 1] << 8) | DATA[..., 2]
        T.append(dict(name=n, DATA=DATA, keys=keys, gt=[(float(a), float(b), c) for a, b, c in rows(lab)]))
    U = np.unique(np.concatenate([t["keys"].ravel() for t in T]))
    for t in T:
        t["idx"] = np.searchsorted(U, t["keys"]).astype(np.int32); del t["keys"]
    return dict(date=folder_name or date, X=X.astype(float), y=y, MEANS=MEANS, T=T, U=U)

#--- P(pink), P(white) for every colour that occurs: a tile pixel just looks its colour up ---
def colour_probs(model, U):
    R, G, B = (U >> 16) & 255, (U >> 8) & 255, U & 255
    F = make_features(R, G, B).astype(float)
    P = np.vstack([model.predict_proba(F[i:i + 200000]) for i in range(0, len(F), 200000)])
    c = list(model.classes_)
    return P[:, c.index(3)].astype(np.float32), P[:, c.index(4)].astype(np.float32)

def run_tile(t, Pp, Pw, rule, cl, MEANS):
    p, w = Pp[t["idx"]], Pw[t["idx"]]
    FLOWER = (p + w >= rule["Tsum"]) if rule.get("Tsum") else ((w >= rule["Tw"]) | (p >= rule["Tp"]))
    DATA = t["DATA"]
    m = clean_mask(FLOWER, cl["ksize"], cl["min_area"], PCA_THRESH, ASPECT_THRESH,
                   data=DATA, means=MEANS, pink_dist=PINK_DIST, white_min=cl["white_min"], white_bright=WHITE_BRIGHT,
                   white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND,
                   green_dilate=GREEN_DILATE, green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND,
                   fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG, small_pink_area=SMALL_PINK_AREA,
                   brown_hue=BROWN_HUE, pink_px_min=PINK_PX_MIN)
    num, lab, stats, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, num):
        x, y, w2, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        pk = is_pink_blob(DATA[y:y + h, x:x + w2][lab[y:y + h, x:x + w2] == i], MEANS)
        out.append((float(cen[i][0]), float(cen[i][1]), "pink" if pk else "white"))
    return out

#--- real, predicted, hits for one tile ---
def cnt(g, p, cls="any"):
    g = [q[:2] for q in g if cls == "any" or q[2] == cls]; p = [q[:2] for q in p if cls == "any" or q[2] == cls]
    h = 0
    if g and p:
        D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); r, c = linear_sum_assignment(D); h = int((D[r, c] <= MATCH_PX).sum())
    return len(g), len(p), h

def rpf(a):
    n, p, h = np.sum(a, axis=0) if np.ndim(a) > 1 else a
    R = h / max(n, 1); P = h / max(p, 1)
    return R, P, (2 * h / (n + p) if n + p else 0.0)

#--- added Nov 15 2026 (scripts 30a, 30b) ---
PINK_M = 15                                     # px: same closeness rule as the hybrid

def merged(base, boxes, C, M):                  # ours + YOLO boxes (conf >= C) not within M px of ours (17_hybrid, 26b)
    out = list(base)
    for x, y, q in boxes:
        if q >= C and all(np.hypot(x - a, y - b) > M for a, b, _ in out):
            out.append((x, y, "white"))
    return out

def near(p, L, M=PINK_M):
    return any(np.hypot(p[0] - a, p[1] - b) <= M for a, b in L)

def pink_combo(base, xpink, how):
    # base  = detections of ours or the hybrid (white and pink); xpink = pink detections of another classifier
    #   replace: pink from the other classifier only; a white of ours on the same spot is dropped
    #   agree  : keep our pink only if the other classifier also says pink there (fewer false pinks)
    #   union  : our pinks + its pinks that are not on any of our detections (more pinks found)
    W = [d for d in base if d[2] == "white"]; P = [d for d in base if d[2] == "pink"]
    X = [d[:2] for d in xpink]
    if how == "replace":
        return [d for d in W if not near(d, X)] + [(a, b, "pink") for a, b in X]
    if how == "agree":
        return W + [d for d in P if near(d, X)]
    if how == "union":
        allb = [d[:2] for d in base]
        return W + P + [(a, b, "pink") for a, b in X if not near((a, b), allb)]

# frozen settings (results/test_set/FROZEN_SETTINGS.txt): classifier -> (its settings, decision rule)
FROZEN = {"LR":             (dict(C=1, cw=None),                            dict(Tsum=0.6)),
          "MLP":            (dict(hidden=[100], act="logistic", alpha=0.5), dict(Tw=0.6, Tp=0.6)),
          "RF":             (dict(n=50, depth=None, mf="sqrt", leaf=1),     dict(Tsum=0.8)),
          "SVM-LinearFast": (dict(C=1, cw=None),                            dict(Tw=0.6, Tp=0.6)),
          "NB":             (dict(vs=0.5, uniform=True),                    dict(Tw=0.9, Tp=0.6)),
          "QDA":            (dict(reg=0.5),                                 dict(Tw=0.9, Tp=0.6)),
          "AdaBoost":       (dict(n=200, lr=0.1),                           dict(Tsum=0.4))}
