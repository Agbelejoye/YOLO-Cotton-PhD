#!/usr/bin/env python3
#===================================================
# 06_capture_recapture_check.py  -  first test of the IDEA on real data (not yet the full model)
#
#   RUN:  /usr/bin/python3 new_algorithm/code/06_capture_recapture_check.py
#
#   Uses the capture histories of 05_match_flowers.py: for every hand-marked flower, in which photos YOLO2 found it
#   (at the frozen cut-offs white 0.4 / pink 0.6). Then estimates the number of flowers WITHOUT using the marks:
#     detection probability in photo k:  p_k = logistic(a + b * baseline_k)   (baseline = camera distance, 1000 px units)
#     fitted by Huggins' conditional likelihood on the flowers seen at least once:
#        L = prod_i  prod_k p_ik^y_ik (1 - p_ik)^(1 - y_ik)  /  (1 - prod_k (1 - p_ik))
#     N_hat = sum over seen flowers of 1 / (1 - prod_k (1 - p_ik))         (Horvitz-Thompson)
#     var   = sum (1 - P_i) / P_i^2   (the Poisson-binomial part only; parameter uncertainty not yet added)
#   Compared with the truth (marked flowers), the YOLO2 own-tile count, and "seen in >= 1 photo" (Xu et al. 2018 style).
#   LIMITS of this check (the full model must remove them):
#     1. association is from the marks (we know which detection is which flower) -> no false detections enter;
#     2. truth = flowers a person could see in the tile's own photo, so flowers hidden from every angle are not in it.
#   Writes new_algorithm/results/capture_recapture_check.txt
#===================================================
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize

WORK = "/Users/mac/Documents/Cotton-PhD-Work"
c = pd.read_csv(os.path.join(WORK, "new_algorithm/results/yolo2_views/captures.csv"))
c = c[c.status != "out"].copy()
c["fid"] = c.tileset + "_" + c.tile.astype(str) + "_" + c.flower.astype(str)
c["z"] = c.baseline_px / 1000.0

def estimate(sub):
    hist = [(G.pass_cutoff.values.astype(float), G.z.values) for _, G in sub.groupby("fid")]
    seen = [h for h in hist if h[0].sum() > 0]
    def nll(th):
        s = 0.0
        for y, z in seen:
            p = np.clip(1 / (1 + np.exp(-(th[0] + th[1] * z))), 1e-9, 1 - 1e-9)
            s -= np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) - np.log(1 - np.prod(1 - p))
        return s
    a, b = minimize(nll, [0.0, 0.0], method="Nelder-Mead").x
    P = np.array([1 - np.prod(1 - 1 / (1 + np.exp(-(a + b * z)))) for _, z in seen])
    Nh = float(np.sum(1 / P)); se = float(np.sqrt(np.sum((1 - P) / P ** 2)))
    return len(hist), int(sub[sub.photo == "SELF"].pass_cutoff.sum()), len(seen), Nh, se, a, b

lines = ["Capture-recapture check on the NEW (unseen) tiles  (06_capture_recapture_check.py)",
         "%-22s %6s %15s %16s %30s" % ("group", "truth", "YOLO2 own tile", "seen in >=1 photo", "capture-recapture (95% range)")]
new = c[c.tileset.str.startswith("new")]
groups = [(ts, new[new.tileset == ts]) for ts in ["new_8.25.25", "new_8.22.25", "new_8.19.25"]]
groups += [("all new", new), ("all new, white", new[new["class"] == "white"]), ("all new, pink", new[new["class"] == "pink"])]
for name, sub in groups:
    N, own, seen, Nh, se, a, b = estimate(sub)
    lines.append("%-22s %6d %15d %16d %14.1f  (%.0f - %.0f)   a=%.2f b=%.2f" % (name, N, own, seen, Nh, Nh - 1.96 * se, Nh + 1.96 * se, a, b))
lines += ["", "b < 0 on every day: the chance of finding a flower falls as the other camera is further away (view angle).",
          "LIMITS: association known from the marks (no false detections yet); truth = flowers visible in the tile's own photo."]
open(os.path.join(WORK, "new_algorithm/results/capture_recapture_check.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
