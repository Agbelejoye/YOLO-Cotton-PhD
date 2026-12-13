#!/usr/bin/env python3
#===================================================
# 39_check_areas.py  (Are all the areas we score and show really DIFFERENT pieces of the field?)
#
#   RUN:  /usr/bin/python3 scripts/39_check_areas.py
#   1. TEST TILES (90): every tile is the 900 x 600 centre of a drone image, so its ground position = the
#      image's GPS (tiles.csv, read from the drive by 05 / 28). Checks:
#        - the crop really is the image centre (x0 = (8192-900)/2, y0 = (6144-600)/2)
#        - within a day, every pair of tiles >= 3 m apart (tile ~2.1 x 1.4 m, so no flower in two tiles)
#        - new tiles >= 3 m from the old tiles of the same day
#        - pairs closer than 4 m: SIFT picture matching, to PROVE they share no ground
#        - across days (same field, other flowers): how close the tiles are (for information)
#   2. DISPLAY IMAGES (local copies used by 38_methods_visual.py): an 8192 x 6144 image covers about
#      19 x 14 m at 10 m height (2.33 mm per px). Two images cannot overlap when their centres are
#      farther apart than the footprint diagonal (~24 m, any heading). Picks one image per day so that
#      ALL chosen images (all days) are that far apart -> every crop shown is a different area.
#   Writes results/area_check/tile_distances.csv, display_images.txt
#===================================================
import os, sys, re, csv, itertools
import numpy as np
import cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import RESULTS, OLD_PROJECT

OUT = os.path.join(RESULTS, "area_check"); os.makedirs(OUT, exist_ok=True)
SETS = ["8.22.25", "8.25.25", "new_8.19.25", "new_8.22.25", "new_8.25.25"]
MIN_GAP, SIFT_BELOW = 3.0, 4.0
GSD_10M = 2.1 / 900                       # metres per pixel at 10 m (tile 900 px ~ 2.1 m)
LOCAL = os.path.join(OLD_PROJECT, "IMAGES/by_day")
DAYOF = {"day_08-19": "8.19.25", "day_08-22": "8.22.25", "day_08-25": "8.25.25"}

T = []
for s in SETS:
    for r in csv.DictReader(open(os.path.join(RESULTS, "test_set", s, "tiles.csv"))):
        T.append(dict(set=s, date=s.replace("new_", ""), tile=int(r["tile"]), image=r["image"], x0=int(r["x0"]), y0=int(r["y0"]),
                      lat=float(r["lat"]), lon=float(r["lon"]), alt=float(r["rel_alt_m"])))
lat0 = np.median([t["lat"] for t in T])
def metres(a, b):
    return np.hypot((a["lat"] - b["lat"]) * 111320.0, (a["lon"] - b["lon"]) * 111320.0 * np.cos(np.radians(lat0)))

def tile_png(t):
    return [os.path.join(RESULTS, "test_set", t["set"], f) for f in os.listdir(os.path.join(RESULTS, "test_set", t["set"]))
            if f.startswith("tile_%02d_" % t["tile"]) and f.endswith(".png")][0]

sift = cv2.SIFT_create()
def shared(a, b):                          # number of SIFT matches that agree on one homography
    A, B = [cv2.imread(tile_png(t), cv2.IMREAD_GRAYSCALE) for t in (a, b)]
    ka, da = sift.detectAndCompute(A, None); kb, db = sift.detectAndCompute(B, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    m = [p for p, q in cv2.BFMatcher().knnMatch(da, db, k=2) if p.distance < 0.75 * q.distance]
    if len(m) < 8:
        return len(m) if len(m) < 4 else 0
    H, ok = cv2.findHomography(np.float32([ka[p.queryIdx].pt for p in m]), np.float32([kb[p.trainIdx].pt for p in m]), cv2.RANSAC, 5.0)
    return int(ok.sum()) if ok is not None else 0

print("1. TEST TILES (%d)" % len(T))
bad_centre = [t for t in T if (t["x0"], t["y0"]) != ((8192 - 900) // 2, (6144 - 600) // 2)]
print("   crop = image centre:            %s" % ("all %d OK" % len(T) if not bad_centre else "%d NOT centre" % len(bad_centre)))
dups = [k for k, v in itertools.groupby(sorted((t["date"], t["image"]) for t in T)) if len(list(v)) > 1]
print("   same image used twice:          %s" % ("none" if not dups else dups))
rows, worst, close = [], {}, []
for a, b in itertools.combinations(T, 2):
    d = metres(a, b); same = a["date"] == b["date"]
    kind = ("same set" if a["set"] == b["set"] else "new vs old") if same else "other day"
    rows.append([a["set"], a["tile"], b["set"], b["tile"], kind, "%.2f" % d])
    key = (kind, a["date"] if same else "%s|%s" % tuple(sorted((a["date"], b["date"]))))
    worst[key] = min(worst.get(key, 1e9), d)
    if same and d < SIFT_BELOW:
        close.append((a, b, d))
for (kind, day), d in sorted(worst.items()):
    flag = "" if kind == "other day" else ("OK" if d >= MIN_GAP - 1e-6 else "TOO CLOSE")
    print("   %-11s %-17s closest pair %6.2f m  %s" % (kind, day, d, flag))
print("   same-day pairs closer than %.0f m: %d -> SIFT picture check:" % (SIFT_BELOW, len(close)))
for a, b, d in close:
    n = shared(a, b)
    print("      %s tile %2d  vs  %s tile %2d   %.2f m apart   matching points %3d  -> %s" % (a["set"], a["tile"], b["set"], b["tile"], d, n,
          "no shared ground" if n < 15 else "SHARE GROUND - check"))
with open(os.path.join(OUT, "tile_distances.csv"), "w") as fh:
    w = csv.writer(fh); w.writerow(["set_a", "tile_a", "set_b", "tile_b", "kind", "metres"]); w.writerows(rows)

print("\n2. DISPLAY IMAGES (local copies)")
def gps(path):
    x = Image.open(path).info.get("xmp", b"").decode("utf8", "ignore")
    g = lambda k: float(re.search(r'skydio:%s="([-\d.]+)"' % k, x).group(1))
    return dict(lat=g("Latitude"), lon=g("Longitude"), alt=g("RelativeAltitude"))
IM = []
for day in sorted(DAYOF):
    for f in sorted(os.listdir(os.path.join(LOCAL, day))):
        if f.upper().endswith(".JPG"):
            g = gps(os.path.join(LOCAL, day, f)); g.update(day=day, image=f)
            g["diag"] = np.hypot(8192, 6144) * GSD_10M * g["alt"] / 10.0
            IM.append(g)
for g in IM:
    print("   %-10s %s  alt %5.2f m  footprint ~%4.1f x %4.1f m" % (g["day"], g["image"], g["alt"], 8192 * GSD_10M * g["alt"] / 10, 6144 * GSD_10M * g["alt"] / 10))
apart = lambda a, b: metres(a, b) > (a["diag"] + b["diag"]) / 2
cur = {"day_08-19": "S1038807.JPG", "day_08-22": "S1039581.JPG", "day_08-25": "S1040917.JPG"}
C = [g for g in IM if cur.get(g["day"]) == g["image"]]
print("   images shown so far (38):", ", ".join("%s %s" % (g["day"], g["image"]) for g in C))
for a, b in itertools.combinations(C, 2):
    print("      %s vs %s: %.1f m apart -> %s" % (a["image"], b["image"], metres(a, b), "different areas" if apart(a, b) else "MAY OVERLAP"))
# best choice: one image per day, all pairwise apart, largest smallest distance
best = None
for combo in itertools.product(*[[g for g in IM if g["day"] == d] for d in sorted(DAYOF)]):
    ds = [metres(a, b) for a, b in itertools.combinations(combo, 2)]
    if all(apart(a, b) for a, b in itertools.combinations(combo, 2)) and (best is None or min(ds) > best[0]):
        best = (min(ds), combo)
with open(os.path.join(OUT, "display_images.txt"), "w") as fh:
    if best:
        print("   CHOSEN (one per day, no two can overlap; closest pair %.1f m):" % best[0])
        for g in best[1]:
            print("      %s %s" % (g["day"], g["image"])); fh.write("%s %s\n" % (g["day"], g["image"]))
    else:
        print("   no set of local images is far enough apart")
print("Saved in", OUT)
