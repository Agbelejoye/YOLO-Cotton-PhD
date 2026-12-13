#!/usr/bin/env python3
#===================================================
# 01_index_drive.py  (A READ-ONLY list of what is on the USDA Seagate drive)
#
#   RUN:  .venv/bin/python scripts/01_index_drive.py
#
#   For every field / flight date it records: number of RGB and thermal images,
#   whether a Pix4D project + orthomosaic exist, the mosaic GSD, and how many
#   Pix4D blocks the flight was split into (more than 1 = parts solved separately).
#   Nothing on the drive is written, moved or deleted.
#   Writes data_index/drive_index.csv
#===================================================
import os, sys, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

def count_jpg(folder):
    return len([f for f in os.listdir(folder) if f.lower().endswith(".jpg")]) if os.path.isdir(folder) else 0

rows = []
for field in sorted(glob.glob(os.path.join(DRIVE, "Field *"))):
    dates = [d for d in glob.glob(os.path.join(field, "*")) + glob.glob(os.path.join(field, "*", "*"))
             if os.path.isdir(os.path.join(d, "raw"))]
    for d in sorted(dates):
        rgb = count_jpg(os.path.join(d, "raw", "rgb")); th = count_jpg(os.path.join(d, "raw", "thermal"))
        mosaic = glob.glob(os.path.join(d, "processed", "*", "*", "3_dsm_ortho", "2_mosaic", "*.tif"))
        rep = glob.glob(os.path.join(d, "processed", "rgb", "*", "1_initial", "report", "report.xml"))
        gsd = blocks = ""
        if rep:
            x = open(rep[0], errors="ignore").read()
            g = re.search(r'<gsd cm="([\d.]+)"', x); b = re.search(r'blocks="(\d+)"', x)
            gsd = "%.3f" % float(g.group(1)) if g else ""; blocks = b.group(1) if b else ""
        rows.append((os.path.relpath(d, DRIVE), rgb, th, "yes" if mosaic else "no", gsd, blocks,
                     " ".join(sorted(os.listdir(os.path.join(d, "raw"))))))
        print("%-28s rgb %5d  thermal %5d  mosaic %-3s  gsd %-6s blocks %-2s raw: %s" % rows[-1])

os.makedirs(DATA_INDEX, exist_ok=True)
with open(os.path.join(DATA_INDEX, "drive_index.csv"), "w") as fh:
    fh.write("folder,rgb_images,thermal_images,orthomosaic,gsd_cm,pix4d_blocks,raw_subfolders\n")
    for r in rows:
        fh.write(",".join('"%s"' % v if " " in str(v) else str(v) for v in r) + "\n")
print("Saved", os.path.join(DATA_INDEX, "drive_index.csv"))
