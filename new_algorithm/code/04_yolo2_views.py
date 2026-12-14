#!/usr/bin/env python3
#===================================================
# 04_yolo2_views.py  -  step R4: run YOLO2 on every marked tile (SELF) and on every photo lined up with it
#                       (the "ok" views of 03_register_views.py). Only detection here; matching = 05_match_flowers.py
#
#   RUN:  .venv/bin/python new_algorithm/code/04_yolo2_views.py
#
#   YOLO2 exactly as frozen (results/yolo2/colab/YOLO2_FROZEN.json): imgsz 512, every box down to conf 0.05,
#   iou 0.5, class-agnostic NMS. The cut-offs (white 0.4, pink 0.6) are NOT applied: the score is kept as a "mark".
#   Writes  new_algorithm/results/yolo2_views/detections.csv   tileset,tile,photo,x,y,class,conf   (x, y in TILE pixels,
#           i.e. in the ground-aligned view; flowers there are still shifted by parallax)
#   v1 (backup .04_yolo2_views_v1.py.bak) also matched with optical flow: that failed for photos > 4 m away.
#   NOTE: the OLD tile sets (8.25.25, 8.22.25) were YOLO2's training tiles -> their SELF scores are in-sample.
#===================================================
import os, csv, json, time
import cv2
from ultralytics import YOLO

WORK = "/Users/mac/Documents/Cotton-PhD-Work"
NA = os.path.join(WORK, "new_algorithm", "results")
OUT = os.path.join(NA, "yolo2_views"); os.makedirs(OUT, exist_ok=True)
F = json.load(open(os.path.join(WORK, "results", "yolo2", "colab", "YOLO2_FROZEN.json")))
model = YOLO(os.path.join(WORK, "results", "yolo2", "colab", "yolo2_final.pt"))

ok = {}
for r in csv.DictReader(open(os.path.join(NA, "views.csv"))):
    if r["status"] == "ok": ok.setdefault((r["tileset"], r["tile"]), []).append(r["other_photo"])

fh = open(os.path.join(OUT, "detections.csv"), "w")
fh.write("tileset,tile,photo,x,y,class,conf\n")
t0 = time.time()
for ts in ["8.25.25", "new_8.25.25", "8.22.25", "new_8.22.25", "new_8.19.25"]:
    for tr in csv.DictReader(open(os.path.join(WORK, "results", "test_set", ts, "tiles.csv"))):
        d = os.path.join(NA, "views", ts, "tile_%02d_%s" % (int(tr["tile"]), tr["image"][:-4]))
        if not os.path.isdir(d): continue
        for ph in ["SELF"] + ok.get((ts, tr["tile"]), []):
            img = cv2.imread(os.path.join(d, "SELF_" + tr["image"] if ph == "SELF" else ph))
            if img is None: continue
            r = model.predict(img, imgsz=F["imgsz"], conf=0.05, iou=0.5, agnostic_nms=True, max_det=300, verbose=False)[0]
            for (x1, y1, x2, y2), c, q in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                fh.write("%s,%s,%s,%.1f,%.1f,%s,%.4f\n" % (ts, tr["tile"], ph, (x1 + x2) / 2, (y1 + y2) / 2, r.names[int(c)], q))
        print("%s tile %s: %d photos (%.0f s)" % (ts, tr["tile"], 1 + len(ok.get((ts, tr["tile"]), [])), time.time() - t0), flush=True)
fh.close()
