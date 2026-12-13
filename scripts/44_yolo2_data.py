#!/usr/bin/env python3
#===================================================
# 44_yolo2_data.py  (data for a YOLO that finds BOTH white and pink flowers; training runs on Google Colab, 45_yolo2_colab.ipynb)
#
#   RUN:  /usr/bin/python3 scripts/44_yolo2_data.py crops     (cut extra crops from the 27 local full images + our pipeline on them)
#         .venv/bin/python scripts/44_yolo2_data.py yolo      (the published YOLO-512 on the same crops)
#         /usr/bin/python3 scripts/44_yolo2_data.py pack      (labels + the upload folder results/yolo2/upload)
#
#   Hand-marked training data = the 40 OLD tiles (22 + 25 Aug) only. Each mark becomes a 26 x 26 px box
#   (flowers are ~21 px across). Class 0 = white, class 1 = pink.
#   Extra (machine-labelled) crops: 900 x 600 crops of the 27 local full images. A crop is used only if it can NOT show
#   the same ground as a marked tile of the same day (a bloom lasts one day): for every same-day tile,
#   distance(image GPS, tile GPS) must exceed the crop's distance from its image centre + 3 m (any heading is allowed for).
#   Labels of the extra crops (kept only where two methods agree, so they are mostly right):
#     white = our white within 15 px of a YOLO-512 box conf >= 0.25, or a YOLO-512 box conf >= 0.6
#     pink  = our pink with the pink gate 0.8 (the pink part of RECOMMENDED)
#     unsure spots (our white with no YOLO box, or a YOLO box 0.25-0.6 with nothing of ours) are blurred out,
#     so the network is not told "this is background" where we do not know.
#   The 50 TEST tiles go to Colab as images ONLY (no marks): their marks stay on this Mac and are scored here (46).
#===================================================
import os, sys, csv, glob, re, json, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
import numpy as np, cv2

OUT = os.path.join(RESULTS, "yolo2"); CROPS = os.path.join(OUT, "crops"); UP = os.path.join(OUT, "upload")
os.makedirs(CROPS, exist_ok=True)
BOX = 26; TW, TH = 900, 600
OLD = [("8.22.25", "8.22.25"), ("8.25.25", "8.25.25")]
NEW = [("8.19.25", "new_8.19.25"), ("8.22.25", "new_8.22.25"), ("8.25.25", "new_8.25.25")]
IMG_DIR = os.path.join(OLD_PROJECT, "IMAGES/by_day")

def gps(p):
    from PIL import Image
    x = Image.open(p).info.get("xmp", b"").decode("utf8", "ignore")
    return [float(re.search(r'skydio:%s="([-\d.]+)"' % k, x).group(1)) for k in ("Latitude", "Longitude", "RelativeAltitude")]

def metres(a, b):
    return float(np.hypot((a[0] - b[0]) * 111320.0, (a[1] - b[1]) * 111320.0 * np.cos(np.radians(33.47))))

def tiles_of(date):                                   # GPS of every marked tile (old + new) of that date
    L = []
    for f in (date, "new_" + date):
        p = os.path.join(RESULTS, "test_set", f, "tiles.csv")
        if os.path.exists(p):
            L += [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open(p))]
    return L

step = sys.argv[1] if len(sys.argv) > 1 else "crops"

if step == "crops":
    from flex_common import *
    P08 = dict(DEFAULT); P08["Tp"] = 0.8
    rows_out = []; kept = dropped = 0
    for day, date in DATES.items():
        D = load_set(date, date if date != "8.19.25" else "new_8.19.25")   # model, colour means, white-patch check of that day
        model = lr_model(D); TL = tiles_of(date)
        for im in sorted(glob.glob(os.path.join(IMG_DIR, day, "*.JPG"))):
            la, lo, alt = gps(im); g = alt * 0.000211          # metres per pixel (GSD 0.0211 cm/px per metre of height)
            if g > 0.0025: continue                            # the one low/odd flight (S1042283, 4.7 m, 450 m away) is a different scale
            bgr = cv2.imread(im); H, W = bgr.shape[:2]
            for y0 in range(0, H - TH + 1, TH):
                for x0 in range(0, W - TW + 1, TW):
                    r = np.hypot(x0 + TW / 2 - W / 2, y0 + TH / 2 - H / 2) * g
                    if any(metres((la, lo), t) <= r + 3.0 for t in TL):
                        dropped += 1; continue
                    crop = bgr[y0:y0 + TH, x0:x0 + TW]
                    name = "%s_%s_x%d_y%d" % (date, os.path.basename(im)[:-4], x0, y0)
                    cv2.imwrite(os.path.join(CROPS, name + ".png"), crop)
                    DATA = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.int32)
                    keys = (DATA[..., 0] << 16) | (DATA[..., 1] << 8) | DATA[..., 2]
                    U = np.unique(keys); P5 = colour_P5(model, U)
                    t = dict(DATA=DATA, idx=np.searchsorted(U, keys).astype(np.int32))
                    for x, y, c in pipe(t, P5, D["MEANS"], P08, D["PATCH"]):
                        rows_out.append((name, x, y, c))
                    kept += 1
            print(day, os.path.basename(im), "crops kept so far", kept, "dropped (could overlap a marked tile)", dropped, flush=True)
    with open(os.path.join(OUT, "crops_ours.csv"), "w") as fh:
        fh.write("crop,x,y,class\n"); [fh.write("%s,%.1f,%.1f,%s\n" % r) for r in rows_out]
    print("crops", kept, "dropped", dropped)

elif step == "yolo":
    from ultralytics import YOLO
    m = YOLO(YOLO_WEIGHTS)
    with open(os.path.join(OUT, "crops_yolo512.csv"), "w") as fh:
        fh.write("crop,x,y,conf\n")
        for p in sorted(glob.glob(os.path.join(CROPS, "*.png"))):
            r = m.predict(cv2.imread(p), imgsz=512, conf=0.25, verbose=False)[0]
            for (x1, y1, x2, y2), q in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                fh.write("%s,%.1f,%.1f,%.3f\n" % (os.path.basename(p)[:-4], (x1 + x2) / 2, (y1 + y2) / 2, q))
    print("done")

elif step == "pack":
    def yolo_line(c, x, y, W=TW, H=TH):
        return "%d %.6f %.6f %.6f %.6f\n" % (c, x / W, y / H, BOX / W, BOX / H)
    if os.path.exists(UP): shutil.rmtree(UP)
    for d in ("hand/images", "hand/labels", "extra/images", "extra/labels", "test/images"):
        os.makedirs(os.path.join(UP, "data", d))
    # hand-marked old tiles
    n = {"white": 0, "pink": 0}
    for date, folder in OLD:
        for lab in sorted(glob.glob(os.path.join(RESULTS, "test_set", folder, "labels", "*.csv"))):
            nm = "old%s_%s" % (date, os.path.basename(lab)[:-4])
            img = cv2.imread(os.path.join(RESULTS, "test_set", folder, os.path.basename(lab)[:-4] + ".png"))
            cv2.imwrite(os.path.join(UP, "data/hand/images", nm + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(UP, "data/hand/labels", nm + ".txt"), "w") as fh:
                for r in csv.DictReader(open(lab)):
                    fh.write(yolo_line(0 if r["class"] == "white" else 1, float(r["x"]), float(r["y"]))); n[r["class"]] += 1
    print("hand-marked old tiles:", n)
    # test tiles: images only
    for date, folder in NEW:
        for p in sorted(glob.glob(os.path.join(RESULTS, "test_set", folder, "tile_*.png"))):
            cv2.imwrite(os.path.join(UP, "data/test/images", "%s_%s.jpg" % (folder, os.path.basename(p)[:-4])), cv2.imread(p), [cv2.IMWRITE_JPEG_QUALITY, 95])
    # extra crops with agreed labels
    ours, yolo = {}, {}
    for r in csv.DictReader(open(os.path.join(OUT, "crops_ours.csv"))):
        ours.setdefault(r["crop"], []).append((float(r["x"]), float(r["y"]), r["class"]))
    for r in csv.DictReader(open(os.path.join(OUT, "crops_yolo512.csv"))):
        yolo.setdefault(r["crop"], []).append((float(r["x"]), float(r["y"]), float(r["conf"])))
    near = lambda a, L: any(np.hypot(a[0] - b[0], a[1] - b[1]) <= 15 for b in L)
    stats = []
    for p in sorted(glob.glob(os.path.join(CROPS, "*.png"))):
        nm = os.path.basename(p)[:-4]; O = ours.get(nm, []); Y = yolo.get(nm, [])
        Ow = [o for o in O if o[2] == "white"]; Op = [o for o in O if o[2] == "pink"]
        W_ = [y for y in Y if y[2] >= 0.6 or near(y, Ow)]
        W_ += [o for o in Ow if near(o, Y) and not near(o, W_)]           # ours confirmed by a YOLO box (one label per flower)
        W_ = [w for i, w in enumerate(W_) if not near(w, W_[:i])]
        P_ = [o for o in Op if not near(o, W_)]
        unsure = [o for o in Ow if not near(o, Y)] + [y for y in Y if y[2] < 0.6 and not near(y, Ow) and not near(y, W_)]
        stats.append((nm, len(W_), len(P_), len(unsure), W_, P_, unsure))
    # keep crops that contain flowers; all crops with a pink, the rest by number of flowers, at most 320 crops
    stats.sort(key=lambda s: (-s[2], -(s[1] + s[2])))
    use = [s for s in stats if s[1] + s[2] > 0][:320]
    nw = npk = nu = 0
    for nm, a, b, c, W_, P_, unsure in use:
        img = cv2.imread(os.path.join(CROPS, nm + ".png")); blur = cv2.GaussianBlur(img, (0, 0), 8)
        for x, y, *_ in unsure:                                             # blur the unsure spots
            x0, y0 = int(max(0, x - 16)), int(max(0, y - 16)); img[y0:int(y + 16), x0:int(x + 16)] = blur[y0:int(y + 16), x0:int(x + 16)]
        cv2.imwrite(os.path.join(UP, "data/extra/images", nm + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(UP, "data/extra/labels", nm + ".txt"), "w") as fh:
            for x, y, *_ in W_: fh.write(yolo_line(0, x, y))
            for x, y, *_ in P_: fh.write(yolo_line(1, x, y))
        nw += a; npk += b; nu += c
    print("extra crops used %d of %d with flowers (%d crops in all): white %d, pink %d, unsure spots blurred %d"
          % (len(use), sum(1 for s in stats if s[1] + s[2]), len(stats), nw, npk, nu))
    shutil.copy(YOLO_WEIGHTS, os.path.join(UP, "start_weights.pt"))
