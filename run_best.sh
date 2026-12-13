#!/bin/bash
#===================================================
# run_best.sh  (re-run the whole validation with the settings we kept, in the right order)
#
#   RUN:  cd /Users/mac/Documents/Cotton-PhD-Work && bash run_best.sh 8.25.25 8.22.25
#         (first date = the day we report, second = the day settings are tuned on)
#   Needs: the marked tiles in results/test_set/<date>/labels/ (06_annotate_points.py).
#   Two pythons, called by full path below, so it does not matter whether .venv is switched on:
#     /usr/bin/python3 = our pipeline (has sklearn)     .venv/bin/python = YOLO (has ultralytics)
#   The drive is NOT needed for this (the tiles are already copied into results/test_set/).
#===================================================
set -e
REPORT=${1:-8.25.25}; TUNE=${2:-8.22.25}
cd /Users/mac/Documents/Cotton-PhD-Work
OURS=/usr/bin/python3

for D in $REPORT $TUNE; do
    $OURS scripts/07a_run_ours_on_tiles.py $D            # OUR pipeline (logistic regression + 0.6 rule) = the method we keep
done
.venv/bin/python scripts/13_yolo_their_settings.py $TUNE $REPORT       # YOLO at THEIR sizes; size + cut-off chosen on $TUNE
.venv/bin/python scripts/17_hybrid_ours_yolo.py $TUNE $REPORT          # ours + YOLO whites; chosen on $TUNE
.venv/bin/python scripts/08_evaluate.py $REPORT $TUNE                  # all scores with 95% intervals -> results/test_set/scores.csv
.venv/bin/python scripts/18_paired_test.py pred_ours pred_hybrid $REPORT $TUNE    # is the hybrid REALLY better? (paired)
.venv/bin/python scripts/18_paired_test.py pred_yolo_512 pred_hybrid $REPORT $TUNE

# optional checks (slow; already done once, results in results/):
#   /usr/bin/python3 scripts/09_classifier_comparison_pixels.py                  # the 10 standard classifiers on the pixels
#   /usr/bin/python3 scripts/10_classifier_comparison_pipeline.py $REPORT        # the same classifiers inside the pipeline
#   /usr/bin/python3 scripts/11_stage_ablation.py $REPORT                        # is every cleanup stage needed?
#   /usr/bin/python3 scripts/14_split_flowers.py $TUNE $REPORT                   # split / half-shown flower fixes
#   /usr/bin/python3 scripts/15a_altitude_ours.py $REPORT && .venv/bin/python scripts/15b_altitude_yolo_and_score.py $REPORT
#   /usr/bin/python3 scripts/16_training_points_check.py                         # suspect training points
