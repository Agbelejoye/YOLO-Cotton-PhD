#!/usr/bin/env python3
#===================================================
# 02_overlap_groups.py  (Which images show the SAME piece of field?)
#
#   RUN:  .venv/bin/python scripts/02_overlap_groups.py 8.25.25
#
#   Every image's footprint on the ground is computed from the Pix4D cameras + DSM
#   (geo.py).
#   WARNING (Oct 2026): the Pix4D projects on the drive were solved WITHOUT ground control.
#   Their camera heights are ~2x the drone's own altitude log, and 8.25.25 is split into
#   2 blocks (the second pass is scaled wrongly). Treat these footprints as rough until the
#   flights are re-processed with ground control; use 04_same_flower_two_images.py
#   (direct image matching) to decide whether two images show the same flowers.
#   Then:
#     - the overlap of every pair = shared area / area of the smaller footprint
#     - how many images cover each spot of the field (1x, 2x, 5x ...)
#     - a NON-overlapping set of images (greedy), for a fair test set
#   Writes into results/overlap/<date>/ :
#      footprints.csv          image, centre east/north, area m2, polygon (WKT)
#      overlap_local.csv       overlap % between the images we already use (local copies)
#      nonoverlap_set.txt      images whose footprints do not overlap (<5%)
#      footprints.png          map of all footprints (our images highlighted)
#===================================================
import os, sys
import numpy as np
from shapely.geometry import Polygon
from shapely import wkt
import matplotlib; matplotlib.use("Agg")
from matplotlib import pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *
from geo import pix4d_folder, load_cameras, load_dsm, footprint

date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
proj = pix4d_folder(os.path.join(FIELD, date))
out = os.path.join(RESULTS, "overlap", date); os.makedirs(out, exist_ok=True)
cams = load_cameras(proj); dsm = load_dsm(proj)
z_guess = float(np.nanmedian(dsm["z"]))
print("%s: %d cameras, DSM %s, median surface %.2f m" % (date, len(cams), os.path.basename(dsm["path"]), z_guess))

#--- footprints ---
polys = {}
for name, cam in cams.items():
    p = Polygon(footprint(cam, dsm, z_guess))
    if p.is_valid and p.area > 1:
        polys[name] = p
with open(os.path.join(out, "footprints.csv"), "w") as fh:
    fh.write("image,east,north,area_m2,wkt\n")
    for n, p in polys.items():
        fh.write("%s,%.2f,%.2f,%.1f,\"%s\"\n" % (n, p.centroid.x, p.centroid.y, p.area, p.wkt))
areas = np.array([p.area for p in polys.values()])
print("footprint area: median %.0f m2 (%.1f x %.1f m-ish)" % (np.median(areas), np.sqrt(np.median(areas)*4/3), np.sqrt(np.median(areas)*3/4)))

#--- overlap between the images we already use (local copies in the old project) ---
day = [k for k, v in DATES.items() if v == date]
local = sorted(os.listdir(os.path.join(OLD_PROJECT, "IMAGES/by_day", day[0]))) if day else []
local = [f for f in local if f in polys]
with open(os.path.join(out, "overlap_local.csv"), "w") as fh:
    fh.write("image_a,image_b,overlap_pct\n")
    for i, a in enumerate(local):
        for b in local[i+1:]:
            o = polys[a].intersection(polys[b]).area / min(polys[a].area, polys[b].area)
            if o > 0.01:
                fh.write("%s,%s,%.0f\n" % (a, b, 100 * o)); print("  overlap %s - %s: %.0f%%" % (a, b, 100 * o))

#--- greedy non-overlapping set (walk the flight in order, keep an image if it overlaps <5% of kept ones) ---
kept = []
for n in sorted(polys):
    if all(polys[n].intersection(polys[k]).area < 0.05 * polys[n].area for k in kept):
        kept.append(n)
open(os.path.join(out, "nonoverlap_set.txt"), "w").write("\n".join(kept) + "\n")
print("non-overlapping images: %d of %d" % (len(kept), len(polys)))

#--- how many images see each spot: sample the field on a 0.5 m grid ---
from shapely.prepared import prep
allp = [prep(p) for p in polys.values()]
union = Polygon(np.array(list(polys.values())[0].exterior.coords))
for p in polys.values():
    union = union.union(p)
minx, miny, maxx, maxy = union.bounds
from shapely.geometry import Point
cover = []
for e in np.arange(minx, maxx, 0.5):
    for nn in np.arange(miny, maxy, 0.5):
        pt = Point(e, nn)
        if union.contains(pt):
            cover.append(sum(p.contains(pt) for p in allp))
cover = np.array(cover)
print("each field spot is seen by: median %d images, mean %.1f, min %d, max %d" % (np.median(cover), cover.mean(), cover.min(), cover.max()))
open(os.path.join(out, "coverage.txt"), "w").write("median %d mean %.2f min %d max %d (0.5 m grid, field area %.0f m2)\n"
                                                   % (np.median(cover), cover.mean(), cover.min(), cover.max(), union.area))

#--- map ---
plt.figure(figsize=(12, 7))
for n, p in polys.items():
    x, y = p.exterior.xy
    if n in local:
        plt.fill(x, y, alpha=0.35, label=n[:-4]); plt.plot(x, y, lw=1.5)
    else:
        plt.plot(x, y, color="0.75", lw=0.4)
plt.axis("equal"); plt.title("%s: image footprints on the ground (grey = all %d images, colour = images we use)" % (date, len(polys)))
plt.legend(fontsize=7, ncol=2); plt.xlabel("east (m, UTM)"); plt.ylabel("north (m, UTM)")
plt.tight_layout(); plt.savefig(os.path.join(out, "footprints.png"), dpi=130)
print("Saved to", out)
