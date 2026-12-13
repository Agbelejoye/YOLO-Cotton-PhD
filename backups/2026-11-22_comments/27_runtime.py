#!/usr/bin/env python3
#===================================================
# 27_runtime.py  (wk14: how long does each tuned classifier take? one core, nothing else running)
#
#   RUN:  /usr/bin/python3 scripts/27_runtime.py
#   train s; classify s per full image (every pixel, 8192 x 6144); cleanup s per full image (from tiles);
#   and classify s if each distinct colour is computed only once (colour look-up on a real full image).
#   Settings = those chosen on 22 Aug for best F1, standard cleanup. Writes results/tuning/runtime.csv
#===================================================
import os, sys, json, csv, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_common import *
FULL_MPX = 8192 * 6144 / 1e6
D = load_day("8.25.25")
S = {r["method"]: r for r in csv.DictReader(open(os.path.join(TUNING, "chosen_settings.csv"))) if r["tune"] == "tune 8.22.25"}
img = cv2.cvtColor(cv2.imread(os.path.join(IMAGE_DIR, "day_08-25", "S1041097.JPG")), cv2.COLOR_BGR2RGB).astype(np.int32)
U_full = np.unique((img[..., 0] << 16) | (img[..., 1] << 8) | img[..., 2]); print("distinct colours in a full image:", len(U_full), flush=True)
tiles = D["T"][:3]; cols = []
out = []
for m, r in S.items():
    if not m.endswith("|F1|std") or "YOLO" in m:
        continue
    n = m.split("|")[0]; hp = json.loads(r["hp"])
    model = make_clf(n, hp); t0 = time.perf_counter(); model.fit(D["X"], D["y"]); tr = time.perf_counter() - t0
    tc = 0; px = 0
    for t in tiles:
        F = make_features(t["DATA"][..., 0], t["DATA"][..., 1], t["DATA"][..., 2]).reshape(-1, 6).astype(float)
        t0 = time.perf_counter(); model.predict_proba(F); tc += time.perf_counter() - t0; px += len(F)
    per_img = tc / px * FULL_MPX * 1e6
    Pp, Pw = colour_probs(model, D["U"])
    rule = dict(Tsum=float(r["Tsum"])) if r["Tsum"] else dict(Tw=float(r["Tw"]), Tp=float(r["Tp"]))
    t0 = time.perf_counter()
    for t in D["T"][:6]:
        run_tile(t, Pp, Pw, rule, DEFAULT_CLEAN, D["MEANS"])
    clean = (time.perf_counter() - t0) / (6 * 0.54) * FULL_MPX
    t0 = time.perf_counter(); colour_probs(model, U_full); lut = time.perf_counter() - t0
    out.append([n, "%.3f" % tr, "%.1f" % per_img, "%.1f" % clean, "%.1f" % lut])
    print("%-15s train %.3f s | classify %.1f s/image | cleanup %.1f s/image | colour look-up %.1f s/image" % (n, tr, per_img, clean, lut), flush=True)
with open(os.path.join(TUNING, "runtime.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["classifier", "train_s", "classify_s_per_image", "cleanup_s_per_image", "lookup_classify_s_per_image"]); w.writerows(out)
print("Saved", os.path.join(TUNING, "runtime.csv"))
