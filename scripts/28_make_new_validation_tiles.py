#!/usr/bin/env python3
#===================================================
# 28_make_new_validation_tiles.py  (A NEW validation set that no setting has ever seen)
#
#   RUN (drive connected, read-only):
#        .venv/bin/python scripts/28_make_new_validation_tiles.py 8.19.25 20
#        .venv/bin/python scripts/28_make_new_validation_tiles.py 8.22.25 15
#        .venv/bin/python scripts/28_make_new_validation_tiles.py 8.25.25 15
#   Same rules as 05_make_test_tiles.py (image centre, random, >= 30% canopy, >= 3 m apart), plus:
#     - images used in development and images of the 40 old tiles are left out,
#     - every new tile is >= 3 m from every old tile, so no flower is shared with the old test set.
#   Writes results/test_set/new_<date>/ (tiles + tiles.csv). Mark them BEFORE looking at any detections:
#        .venv/bin/python scripts/06_annotate_points.py new_8.19.25
#===================================================
import os, sys, re, random, glob
import numpy as np
import cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

date = sys.argv[1]; N_TILES = int(sys.argv[2]) if len(sys.argv) > 2 else 20
SRC = sys.argv[3] if len(sys.argv) > 3 else os.path.join(FIELD, date, "raw", "rgb")
TILE_W, TILE_H, MIN_GAP, MIN_CANOPY = 900, 600, 3.0, 0.30
random.seed(2027)                      # a different seed from the first test set; fixed so it can be repeated
out = os.path.join(RESULTS, "test_set", "new_" + date); os.makedirs(out, exist_ok=True)
day = [k for k, v in DATES.items() if v == date]
used = set(os.listdir(os.path.join(OLD_PROJECT, "IMAGES/by_day", day[0]))) if day and len(sys.argv) <= 3 else set()

def gps(path):
    x = Image.open(path).info.get("xmp", b"").decode("utf8", "ignore")
    lat = float(re.search(r'skydio:Latitude="([-\d.]+)"', x).group(1))
    lon = float(re.search(r'skydio:Longitude="([-\d.]+)"', x).group(1))
    alt = float(re.search(r'skydio:RelativeAltitude="([-\d.]+)"', x).group(1))
    return lat, lon, alt

old = []                               # GPS of the old tiles of this flight
old_csv = os.path.join(RESULTS, "test_set", date, "tiles.csv")
if os.path.exists(old_csv):
    for l in open(old_csv).readlines()[1:]:
        p = l.split(","); used.add(p[1]); old.append((float(p[6]), float(p[7])))
files = sorted(f for f in os.listdir(SRC) if f.lower().endswith(".jpg") and f not in used)
print("%s: %d images available (%d left out, %d old tiles kept away from)" % (date, len(files), len(used), len(old)))
info = {}
for f in files:
    try:
        info[f] = gps(os.path.join(SRC, f))
    except Exception:
        pass
lat0 = np.median([v[0] for v in info.values()])
def metres(a, b):
    dy = (a[0] - b[0]) * 111320.0; dx = (a[1] - b[1]) * 111320.0 * np.cos(np.radians(lat0))
    return np.hypot(dx, dy)

order = list(info); random.shuffle(order)
kept = []
for f in order:
    if any(metres(info[f], o) < MIN_GAP for o in old) or any(metres(info[f], info[k[0]]) < MIN_GAP for k in kept):
        continue
    img = cv2.imread(os.path.join(SRC, f))
    H, W = img.shape[:2]; y0, x0 = H//2 - TILE_H//2, W//2 - TILE_W//2
    tile = img[y0:y0+TILE_H, x0:x0+TILE_W]
    b, g, r = [tile[..., i].astype(int) for i in range(3)]
    canopy = float(((g >= r) & (g > b) & (2*g - r - b > VEG_EXG)).mean())
    if canopy < MIN_CANOPY:
        continue
    kept.append((f, x0, y0, canopy))
    cv2.imwrite(os.path.join(out, "tile_%02d_%s.png" % (len(kept), f[:-4])), tile)
    if len(kept) == N_TILES:
        break
with open(os.path.join(out, "tiles.csv"), "w") as fh:
    fh.write("tile,image,x0,y0,width,height,lat,lon,rel_alt_m,canopy\n")
    for i, (f, x0, y0, c) in enumerate(kept, 1):
        la, lo, al = info[f]
        fh.write("%d,%s,%d,%d,%d,%d,%.7f,%.7f,%.2f,%.3f\n" % (i, f, x0, y0, TILE_W, TILE_H, la, lo, al, c))
print("Saved %d tiles in %s" % (len(kept), out))
