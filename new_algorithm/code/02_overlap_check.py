# 02_overlap_check.py  -  step R2 (go/no-go): how many photos show the same spot of the field?
# READ ONLY on the drive: it only reads the GPS/altitude/time stored inside each JPG header.
# For each marked tile (tile = 900x600 at the photo centre, so its ground centre = the photo's GPS point)
# count the OTHER photos of the same flight that also show that spot:
#   sure     = spot within 0.648*alt of their centre (inside the circle that fits in every photo, any rotation)
#   probably = spot within 0.864*alt (inside the photo if the long side points that way)
# Footprint: 8192 x 6144 px at 0.000211 m/px per metre of altitude -> 1.73*alt x 1.30*alt metres.
# Also, for every flight day: the same count for every photo centre (is the whole field covered several times?).
# Writes new_algorithm/results/overlap_check.txt and overlap_per_tile.csv
import os, re, sys, csv
import numpy as np
from PIL import Image
FIELD = "/Volumes/Seagate Portable Drive/Field 5"
WORK = "/Users/mac/Documents/Cotton-PhD-Work"
OUT = os.path.join(WORK, "new_algorithm", "results")

def meta(path):
    x = Image.open(path).info.get("xmp", b"").decode("utf8", "ignore")
    g = lambda k: float(re.search(k + r'="([-\d.]+)"', x).group(1))
    t = re.search(r'xmp:CreateDate="([^"]+)"', x).group(1)
    hh, mm, ss = t[11:19].split(":")
    return g("skydio:Latitude"), g("skydio:Longitude"), g("skydio:RelativeAltitude"), int(hh) * 3600 + int(mm) * 60 + int(ss)

def day_meta(date):
    src = os.path.join(FIELD, date, "raw", "rgb"); M = {}
    for f in sorted(os.listdir(src)):
        if f.lower().endswith(".jpg") and not f.startswith("."):
            try: M[f] = meta(os.path.join(src, f))
            except Exception: pass
    return M

def xy(M):
    lat0 = np.median([v[0] for v in M.values()])
    return {f: ((v[1]) * 111320.0 * np.cos(np.radians(lat0)), v[0] * 111320.0, v[2], v[3]) for f, v in M.items()}

lines, rows = [], []
TILESETS = {"8.25.25": ["8.25.25", "new_8.25.25"], "8.22.25": ["8.22.25", "new_8.22.25"], "8.19.25": ["new_8.19.25"]}
days = sorted(d for d in os.listdir(FIELD) if not d.startswith("."))
for date in days:
    if not os.path.isdir(os.path.join(FIELD, date, "raw", "rgb")): continue
    M = day_meta(date)
    if len(M) < 2: continue
    P = xy(M); names = list(P); A = np.array([P[f][:3] for f in names])
    sure, prob = [], []
    for i in range(len(names)):
        d = np.hypot(A[:, 0] - A[i, 0], A[:, 1] - A[i, 1]); d[i] = 1e9
        sure.append(int((d < 0.648 * A[:, 2]).sum())); prob.append(int((d < 0.864 * A[:, 2]).sum()))
    alt = np.median(A[:, 2])
    lines.append("%-10s %4d photos, median altitude %5.1f m | other photos showing each photo centre: sure median %d (min %d), probably median %d"
                 % (date, len(names), alt, np.median(sure), min(sure), np.median(prob)))
    for ts in TILESETS.get(date, []):
        f_csv = os.path.join(WORK, "results", "test_set", ts, "tiles.csv")
        if not os.path.exists(f_csv): continue
        for r in csv.DictReader(open(f_csv)):
            if r["image"] not in P: continue
            e, n = P[r["image"]][:2]; t0 = P[r["image"]][3]
            d = np.hypot(A[:, 0] - e, A[:, 1] - n)
            own = names.index(r["image"]); d[own] = 1e9
            s = np.where(d < 0.648 * A[:, 2])[0]; p = np.where(d < 0.864 * A[:, 2])[0]
            gaps = sorted(abs(P[names[j]][3] - t0) for j in p)
            rows.append([ts, r["tile"], r["image"], len(s), len(p), gaps[0] if gaps else "", gaps[-1] if gaps else ""])
open(os.path.join(OUT, "overlap_per_tile.csv"), "w").write(
    "tileset,tile,image,other_photos_sure,other_photos_probably,closest_time_gap_s,largest_time_gap_s\n" +
    "".join(",".join(map(str, r)) + "\n" for r in rows))
S = np.array([r[3] for r in rows]); Pp = np.array([r[4] for r in rows])
lines.append("")
lines.append("MARKED TILES: %d tiles. Other photos that surely show the same spot: median %d, min %d, max %d; tiles with >=2 others: %d"
             % (len(rows), np.median(S), S.min(), S.max(), (S >= 2).sum()))
lines.append("                 probably show it: median %d, min %d, max %d" % (np.median(Pp), Pp.min(), Pp.max()))
open(os.path.join(OUT, "overlap_check.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
