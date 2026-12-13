#!/bin/bash
#===================================================
# run_yolo_visual.sh  (Show the published YOLO on our own images, next to our algorithm)
#
#   RUN:  cd /Users/mac/Documents/Cotton-PhD-Work && bash run_yolo_visual.sh
#         bash run_yolo_visual.sh day_08-25            (every local image of that day)
#         bash run_yolo_visual.sh noshow               (save the pictures, open no windows)
#   Works with .venv on or off. Pictures: results/yolo_visual/<day>/
#===================================================
set -e
cd /Users/mac/Documents/Cotton-PhD-Work
/usr/bin/python3 scripts/23a_ours_detections.py "$@" | grep -E "^ours|Error" || true
.venv/bin/python scripts/23b_yolo_visual.py "$@"
