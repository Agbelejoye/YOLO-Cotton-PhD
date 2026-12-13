#!/usr/bin/env python3
#===================================================
# 05_make_test_tiles.py  (A fair, NON-overlapping test set from a whole flight)
#
#   RUN:  .venv/bin/python scripts/05_make_test_tiles.py 8.25.25 20
#
#   Rules (so every algorithm is judged on the same, unbiased areas):
#   1. Use ALL images of the flight on the drive (read-only), not the 27 we tuned on:
#      the images already used during development are left out.
#   2. The tile is the 900 x 600 px CENTRE of an image: right under the camera,
#      so there is no tilt, little lens distortion, and its ground position is
#      simply the drone's GPS position (no Pix4D needed).
#   3. Two tiles must be at least MIN_GAP metres apart on the ground, so no flower
#      can be in two tiles (tile ~2.1 x 1.4 m + GPS error 0.25 m each).
#   4. Tiles must contain some canopy (>= MIN_CANOPY of green pixels), otherwise many
#      tiles would be bare soil; within that, tiles are picked AT RANDOM (not the densest).
#   Writes into results/test_set/<date>/ :
#      tile_XX_<image>.png   the tiles to annotate
#      tiles.csv             image, crop position, GPS, canopy share
#===================================================
import os, sys, re, random
import numpy as np
import cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
N_TILES = int(sys.argv[2]) if len(sys.argv) > 2 else 20
TILE_W, TILE_H = 900, 600
MIN_GAP = 3.0          # metres between tile centres
MIN_CANOPY = 0.30      # share of green pixels in the tile
random.seed(2026)      # fixed seed: the same test set every time

src = os.path.join(FIELD, date, "raw", "rgb")
out = os.path.join(RESULTS, "test_set", date); os.makedirs(out, exist_ok=True)
day = [k for k, v in DATES.items() if v == date]
used = set(os.listdir(os.path.join(OLD_PROJECT, "IMAGES/by_day", day[0]))) if day else set()

#--- GPS of every image (from the image's own metadata) ---
def gps(path):
    x = Image.open(path).info.get("xmp", b"").decode("utf8", "ignore")
    lat = float(re.search(r'skydio:Latitude="([-\d.]+)"', x).group(1))
    lon = float(re.search(r'skydio:Longitude="([-\d.]+)"', x).group(1))
    alt = float(re.search(r'skydio:RelativeAltitude="([-\d.]+)"', x).group(1))
    return lat, lon, alt

files = sorted(f for f in os.listdir(src) if f.lower().endswith(".jpg") and f not in used)
print("%s: %d images on the drive (%d used during development left out)" % (date, len(files), len(used)))
info = {}
for f in files:
    try:
        info[f] = gps(os.path.join(src, f))
    except Exception:
        pass
lat0 = np.median([v[0] for v in info.values()])
def metres(a, b):                      # flat-earth distance, fine over a field
    dy = (a[0] - b[0]) * 111320.0; dx = (a[1] - b[1]) * 111320.0 * np.cos(np.radians(lat0))
    return np.hypot(dx, dy)

#--- random order, keep a tile if it is far from every kept tile and has canopy ---
order = list(info); random.shuffle(order)
kept = []
for f in order:
    if any(metres(info[f], info[k[0]]) < MIN_GAP for k in kept):
        continue
    img = cv2.imread(os.path.join(src, f))
    H, W = img.shape[:2]; y0, x0 = H//2 - TILE_H//2, W//2 - TILE_W//2
    tile = img[y0:y0+TILE_H, x0:x0+TILE_W]
    b, g, r = [tile[..., i].astype(int) for i in range(3)]
    canopy = float(((g >= r) & (g > b) & (2*g - r - b > VEG_EXG)).mean())
    if canopy < MIN_CANOPY:
        continue
    kept.append((f, x0, y0, canopy))
    cv2.imwrite(os.path.join(out, "tile_%02d_%s.png" % (len(kept), f[:-4])), tile)
    print("  tile %2d  %s  canopy %.0f%%  alt %.1f m" % (len(kept), f, 100 * canopy, info[f][2]))
    if len(kept) == N_TILES:
        break

with open(os.path.join(out, "tiles.csv"), "w") as fh:
    fh.write("tile,image,x0,y0,width,height,lat,lon,rel_alt_m,canopy\n")
    for i, (f, x0, y0, c) in enumerate(kept, 1):
        fh.write("%d,%s,%d,%d,%d,%d,%.7f,%.7f,%.2f,%.3f\n" % (i, f, x0, y0, TILE_W, TILE_H, info[f][0], info[f][1], info[f][2], c))
gaps = [metres(info[a[0]], info[b[0]]) for i, a in enumerate(kept) for b in kept[i+1:]]
print("%d tiles saved to %s (closest pair %.1f m apart)" % (len(kept), out, min(gaps) if gaps else 0))
