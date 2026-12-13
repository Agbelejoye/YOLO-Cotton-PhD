#===================================================
# PARS.py  (settings shared by every script in Cotton-PhD-Work)
#
#   The Seagate drive is READ-ONLY for us: scripts only read from DRIVE and
#   write everything into this working area (results/, data_index/).
#===================================================
import os

WORK  = "/Users/mac/Documents/Cotton-PhD-Work"
DRIVE = "/Volumes/Seagate Portable Drive"          # USDA images (never written to)
FIELD = os.path.join(DRIVE, "Field 5")
OLD_PROJECT = "/Users/mac/Documents/Cotton-Flowers.PY"   # current pipeline + local image copies

RESULTS    = os.path.join(WORK, "results")
DATA_INDEX = os.path.join(WORK, "data_index")

#--- flight dates we work on first (folder names on the drive) ---
DATES = {"day_08-22": "8.22.25", "day_08-25": "8.25.25", "day_08-19": "8.19.25"}

#--- the 6 showcase images (same as the slides) ---
SHOWCASE = {"day_08-22": ["S1039581.JPG", "S1039863.JPG", "S1039716.JPG"],
            "day_08-25": ["S1040917.JPG", "S1041154.JPG", "S1041097.JPG"]}

#--- baseline 1: Adhikari/Petti et al. (2025) YOLOv8m flower detector (Dryad) ---
YOLO_WEIGHTS  = os.path.join(WORK, "baselines/weights/yolov8m_flower_active_9.pt")
YOLO_IMGSZ    = 640      # their pipeline default (count_plots/nodes.py)
YOLO_MIN_CONF = 0.5      # their min_confidence (conf/base/pipelines/count_plots/parameters.yml)
YOLO_LOW_CONF = 0.25     # we also keep weaker boxes, to see what a lower cut-off adds
TILE, TILE_OVERLAP = 1024, 128   # big 8192x6144 images are cut into tiles (their plot crops are ~430-1150 px)

#--- validation windows: the SAME 2 densest-canopy windows per image as validation_table.py ---
ZOOM_H, ZOOM_W = 600, 900
VEG_EXG = 25
WINDOWS_PER_IMAGE = 2

#--- manual counts from the user's validation_table.py run (2 windows per image, Oct 2026) ---
#    image: (real pink, real white)
MANUAL_REAL = {"S1039581": (4, 5),  "S1039716": (7, 11), "S1039863": (14, 16),
               "S1040917": (6, 9),  "S1041097": (7, 15), "S1041154": (2, 11)}
#    what OUR pipeline found in those windows (no false rings, so found = detected)
OURS_FOUND  = {"S1039581": (4, 5),  "S1039716": (7, 8),  "S1039863": (14, 14),
               "S1040917": (6, 9),  "S1041097": (7, 13), "S1041154": (1, 11)}

#--- VALIDATED BEST SETTINGS (Nov 2026, 40 marked tiles of 22 + 25 Aug; chosen on one day, tested on the other) ---
#    written by the scripts into results/test_set/yolo_chosen.txt and hybrid_chosen.txt; kept here for reference
BEST_OURS       = "logistic regression + 0.6 rule, all cleanup stages as in USER_PARS.py"   # 07a
BEST_YOLO_IMGSZ = 512    # their model's TRAINING pixel size (not 1377, not 640) -> 13_yolo_their_settings.py
BEST_YOLO_CONF  = 0.10   # their 0.5 is too strict on our images
BEST_HYBRID     = dict(C=0.25, M=15)   # ours + YOLO-512 boxes (conf >= 0.25) not within 15 px of ours -> 17_hybrid_ours_yolo.py

#--- external benchmark: the authors' own annotated dataset (Dryad 10.5061/dryad.5qfttdzhb), see aerial_dataset.yaml ---
DRYAD = os.path.join(WORK, "baselines/dryad/aerial_dataset")
DRYAD_TEST = ["2018-08-22", "2018-09-21"]        # their TEST sessions: never used in training
DRYAD_VAL  = ["2016-08-26", "active_5"]          # their VALIDATION sessions: not trained on, but used to monitor training
OUR_FLOWER_PX = 25.0                             # replaced by the value 19b measures (results/dryad/flower_size.txt)
