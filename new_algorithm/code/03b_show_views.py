# 03b_show_views.py  -  eye check of the registration: the tile and its registered views side by side,
# with Ahmed's marks (white = W, pink = P circles) drawn at the SAME tile coordinates in every view.
#   RUN: /usr/bin/python3 new_algorithm/code/03b_show_views.py new_8.25.25 tile_04_S1040608
#   Writes new_algorithm/results/views_check_<tileset>_<tile>.jpg
import os, sys, csv, glob
import cv2, numpy as np
WORK = "/Users/mac/Documents/Cotton-PhD-Work"; ts, tile = sys.argv[1], sys.argv[2]
d = os.path.join(WORK, "new_algorithm", "results", "views", ts, tile)
marks = list(csv.DictReader(open(os.path.join(WORK, "results", "test_set", ts, "labels", tile + ".csv"))))
files = sorted(glob.glob(os.path.join(d, "SELF_*"))) + sorted(f for f in glob.glob(os.path.join(d, "*.JPG")) if "SELF_" not in f)
panels = []
for f in files[:12]:
    im = cv2.imread(f)
    for m in marks:
        c = (255, 255, 255) if m["class"].startswith("w") else (203, 102, 255)
        cv2.circle(im, (int(float(m["x"])), int(float(m["y"]))), 18, c, 2)
    cv2.putText(im, os.path.basename(f)[:-4], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
    panels.append(cv2.resize(im, (450, 300)))
while len(panels) % 3: panels.append(np.zeros_like(panels[0]))
sheet = np.vstack([np.hstack(panels[i:i + 3]) for i in range(0, len(panels), 3)])
out = os.path.join(WORK, "new_algorithm", "results", "views_check_%s_%s.jpg" % (ts, tile))
cv2.imwrite(out, sheet); print(out, len(files) - 1, "views")
