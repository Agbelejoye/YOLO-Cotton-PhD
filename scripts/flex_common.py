#===================================================
# flex_common.py  (shared by 31-33: the FULL pipeline of 07a, with every rule open to change)
#
#   pipe(t, P5, MEANS, prm, PATCH) = exactly 07a_run_ours_on_tiles.py when prm = DEFAULT
#   (checked by 31_loss_audit.py against the saved outputs), but each probability is computed
#   ONCE per distinct colour (the colour look-up), so it is much faster with identical output.
#   prm keys: Tw, Tp (confidence gate for white / pink pixels; the current pipeline uses 0.6 for both),
#             ksize, min_area, white_min, white_bright, pink_dist, small_pink_area, pink_px_min, patch (on/off),
#             pink_maxp (NEW: a pink blob is kept only if its most-pink pixel has P(pink) >= this; 0 = off)
#===================================================
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_common import *
from logistic_regression import logistic_regression_multiclass, white_patch_model
from filters import add_missed_white

DEFAULT = dict(Tw=CONF_THRESH, Tp=CONF_THRESH, ksize=OPEN_KSIZE, min_area=MIN_FLOWER_AREA, white_min=WHITE_MIN,
               white_bright=WHITE_BRIGHT, pink_dist=PINK_DIST, small_pink_area=SMALL_PINK_AREA,
               pink_px_min=PINK_PX_MIN, patch=True, pink_maxp=0.0)
ALL_SETS = [("8.22.25", "8.22.25", "old"), ("8.25.25", "8.25.25", "old"),
            ("8.19.25", "new_8.19.25", "new"), ("8.22.25", "new_8.22.25", "new"), ("8.25.25", "new_8.25.25", "new")]

def day_of(date):
    return [k for k, v in DATES.items() if v == date][0]

def load_set(date, folder):
    D = load_day(date, folder)
    D["day"] = day_of(date); D["folder"] = folder
    D["PATCH"] = white_patch_model(WHITE_PATCH.get(D["day"])) if USE_WHITE_PATCH else None
    return D

def colour_P5(model, U):                      # all 5 class probabilities for every distinct colour
    R, G, B = (U >> 16) & 255, (U >> 8) & 255, U & 255
    F = make_features(R, G, B).astype(float)
    return np.vstack([model.predict_proba(F[i:i + 200000]) for i in range(0, len(F), 200000)]).astype(np.float64)

def lr_model(D):                               # the pipeline's own logistic regression
    return logistic_regression_multiclass(D["X"], D["y"])

def lrq_model(D):                              # logistic regression with squared colour terms (curved boundaries)
    from sklearn.preprocessing import PolynomialFeatures
    m = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(C=1, max_iter=5000))
    return m.fit(D["X"], D["y"])

def pipe(t, P5, MEANS, prm, PATCH=None, stages=False):
    idx = t["idx"]                              # per-colour values first, then one look-up per pixel
    CLASSMAP = P5.argmax(axis=1).astype(np.uint8)[idx]; FPROB = (P5[:, 3] + P5[:, 4])[idx]
    FLOWER = ((CLASSMAP == 4) & (FPROB >= prm["Tw"])) | ((CLASSMAP == 3) & (FPROB >= prm["Tp"]))
    DATA = t["DATA"]
    st = clean_mask(FLOWER, prm["ksize"], prm["min_area"], PCA_THRESH, ASPECT_THRESH,
                    data=DATA, means=MEANS, pink_dist=prm["pink_dist"], white_min=prm["white_min"], white_bright=prm["white_bright"],
                    white_surround=WHITE_SURROUND, light_norm=LIGHT_NORM, pink_surround=PINK_SURROUND,
                    green_dilate=GREEN_DILATE, green_min_int=GREEN_MIN_INT, fp_white_surround=FP_WHITE_SURROUND,
                    fp_pink_surround=FP_PINK_SURROUND, veg_exg=VEG_EXG, small_pink_area=prm["small_pink_area"],
                    brown_hue=BROWN_HUE, pink_px_min=prm["pink_px_min"], return_stages=True)
    fm = st["6_fp"]
    if PATCH is not None and prm.get("patch", True):
        fm, _ = add_missed_white(fm, DATA, CLASSMAP, FPROB, PATCH, WHITE_PATCH_MERGE, GREEN_DILATE, GREEN_MIN_INT, VEG_EXG)
    num, lab, stats, cen = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, num):
        x, y, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        inb = lab[y:y + h, x:x + w] == i
        pk = is_pink_blob(DATA[y:y + h, x:x + w][inb], MEANS)
        if pk and prm.get("pink_maxp", 0) > 0 and P5[idx[y:y + h, x:x + w][inb], 3].max() < prm["pink_maxp"]:
            continue                            # weak pink blob: dropped (NEW rule, off by default)
        out.append((float(cen[i][0]), float(cen[i][1]), "pink" if pk else "white"))
    if stages:
        st["final"] = fm; st["CLASSMAP"] = CLASSMAP; st["FPROB"] = FPROB
        return out, st
    return out
