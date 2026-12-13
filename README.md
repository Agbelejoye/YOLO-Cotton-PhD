# Cotton-PhD-Work: validation of the cotton flower counter

All results below come from 40 random test tiles (20 from 22 Aug, 20 from 25 Aug, Field 5) that Ahmed marked by hand: 149 flowers (96 white, 53 pink).
- A detection counts as a hit when it is within 30 px of a mark, matched one-to-one.
- Every setting was **chosen on one day and tested on the other**.
- The USDA drive is **read-only**. Nothing is ever written to it.

## Run everything with the kept settings

```bash
cd /Users/mac/Documents/Cotton-PhD-Work && bash run_best.sh 8.25.25 8.22.25
```

There are two Pythons: `/usr/bin/python3` runs our pipeline (the old project's code, needs sklearn) and `.venv/bin/python` runs YOLO. `run_best.sh` calls both by full path, so it works with `.venv` on or off. When running a single script by hand with `.venv` on, type `/usr/bin/python3` wherever a script's header says `python3`. The drive is not needed, because the tiles are already copied into `results/test_set/`.

## See YOLO on our images (same display as our algorithm)

```bash
cd /Users/mac/Documents/Cotton-PhD-Work && bash run_yolo_visual.sh
```

The windows open like `validate_new_images.py`; press ENTER for the next image. Add `day_08-25` for every local image of a day, or `noshow` to only save. Pictures go in `results/yolo_visual/<day>/`:
- `yolo_*`: Cropped - ringed | Final output on black.
- `compare_*`: Ours | YOLO on the same crop. Green = both, yellow = only ours white, magenta = only ours pink, cyan = only YOLO.

These whole images have no hand marks, so the counts show agreement between methods, not accuracy. Accuracy comes only from the marked tiles (`08_evaluate.py`).

## Results we keep (Nov 2026)

| Method | White F1 (25 Aug / both days) | Pink F1 | All-flower F1 (25 Aug / both days) |
|---|---|---|---|
| Ours: logistic regression with the 0.6 rule (`07a`) | 0.71 / 0.73 | 0.77 | 0.74 / 0.75 |
| Adhikari et al. YOLOv8m, their code's exact settings (imgsz 1377, conf 0.5) | 0.69 / 0.59 | none | 0.49 / 0.44 |
| YOLOv8m, first run: imgsz 640 (my error), conf 0.5 | 0.79 / 0.67 | none | 0.57 / 0.49 |
| YOLOv8m corrected: imgsz 512, conf 0.10 (`13`) | **0.84** / 0.78 | none | 0.62 / 0.59 |
| **Hybrid: ours + YOLO-512 white flowers we missed** (`17`) | 0.81 / **0.80** | 0.77 | **0.79 / 0.79** |

- The hybrid is better than ours alone on both days combined (paired bootstrap, F1 +0.04, 95% interval [+0.01, +0.08]; script `18`).
- Ours is better than the YOLO detector alone for all flowers (+0.16 [+0.09, +0.23]), because YOLO has no pink class.

Notes on the YOLO numbers:
- At their 0.5 cut-off, image size makes no clear difference. Most of the gain comes from lowering the cut-off, and small sizes are what keep precision high once it is low (both days, conf 0.10: white F1 0.79 at 448, 0.78 at 512, 0.69 at 928, 0.52 at 1376).
- 448 and 512 are tied within noise. 512 stays because it was chosen on the tuning day.
- The training-scale explanation is unproven until the Dryad crops are checked.
- These 40 tiles have now been used for many comparisons, so the final numbers need a fresh, untouched day.

## External test on the authors' own dataset (Dryad; scripts 19-22, 24)

White flowers only, because their labels mark no pink. Held-out 2018 test sessions, 272 patches, 362 flowers. Intervals resample whole photos, and each session has only 10-11 photos.

| Method | White F1 on their 2018 test |
|---|---|
| YOLO, their exact settings (1376, 0.5) | 0.79 |
| YOLO, chosen on their validation (1152, 0.5) | 0.80 |
| Ours as-is (L0) | 0.26 |
| Ours + automatic colour gain (L1) | 0.03 |
| Ours calibrated on 2 photos (L2) | 0.31 |
| Ours retrained on their training sessions (L3) | 0.23 |
| Ours retrained on the same camera (2018-08-22 / 2018-09-21) | 0.33 / 0.36 |
| Ours retrained on the same session, other photos (2018-08-22 / 2018-09-21) | 0.30 / 0.14 |
| Hybrid L3 + YOLO | 0.74 |

- Our method does not transfer to a new field, and retraining with automatic points does not rescue it. Its value is on the field it was calibrated for, and for pink there.
- Our pink does not transfer either: by eye, most pink detections on their images are red-clay soil.
- Their settings work well on their own images, so 1377 / 0.5 is not a flaw in their paper. It is only a poor fit for our images.
- Limit: points here were taken automatically from boxes, not hand-picked as ours were.

## Tested and NOT adopted (honest negative results)

| Idea | Script | Result |
|---|---|---|
| Other classifiers in the pipeline (10 standard classifiers) | 09, 10 | MLP and SVC-Linear tie with LR but are 8 to 25 times slower; the rest are worse |
| Small-white rescue (size + brightness) | 12 | No gain: picks up sun glints |
| Grow / bridge split flowers | 14 | Helps 22 Aug a little, hurts 25 Aug precision |
| Edge rule for half-shown flowers | 14 | Not needed: 86–100% of edge flowers are already found |
| YOLO test-time augmentation | 13 | No gain |
| YOLO at their inference size of 1377 | 13 | Weakest at low cut-offs on our tiles. Caution: on our 900 px tiles this enlarges flowers 1.5x, while on their plot crops it is about native size. Native size for us is 928 (conf 0.5: white F1 0.74 on 25 Aug, 0.64 on 22 Aug) |

## Fair tuning of every classifier vs YOLO (scripts 25, 25b, 26, 26b, 27, 28)

Same training points, features, scaler, tiles, cleanup code and scoring for all; each classifier gets its own settings and thresholds (P(pink)+P(white) >= T, or white and pink thresholds separately). YOLO gets every size and confidence down to 0.01. Too slow, so not tuned (untuned results kept): Gaussian process, KNN, SVM-RBF, SVC-linear.

Main check (`26b`): tuned on 32 tiles of both days, scored on the 8 left out, 5 folds x 20 repeats. All-flower F1:

| Method | All F1 | White F1 | Pink F1 | Classify s per full image |
|---|---|---|---|---|
| Current hybrid (LR 0.6 + YOLO 512) | **0.79** | 0.80 | 0.77 | 9 + YOLO 66 |
| Best tuned combination (LR / NB / QDA + YOLO) | 0.77 | 0.73-0.76 | 0.76-0.83 | |
| **Current LR, untuned (C 1, 0.6)** | **0.75** | 0.73 | 0.77 | **9** |
| Best tuned single classifier (LR, aim recall) | 0.72 | 0.67 | 0.79 | 9 |
| MLP tuned | 0.70-0.72 | 0.66-0.71 | 0.74-0.75 | 107 |
| RF tuned | 0.69-0.70 | 0.65-0.66 | 0.74-0.76 | 231 |
| QDA / NB tuned | 0.66-0.69 | 0.53-0.59 | **0.83** | 22-32 |
| SVM linear (fast) tuned | 0.65-0.67 | 0.58-0.63 | 0.76-0.78 | 39 |
| AdaBoost tuned | 0.42-0.56 | 0.35-0.53 | 0.56-0.62 | 136 |
| YOLO tuned (white only) | 0.57-0.58 | 0.70-0.74 | none | 66 at 512 |

- No tuned classifier beats the current LR; tuning LR itself picks C 1 / 0.6 most often (58 of 100 folds). Choosing settings on 20-32 tiles adds noise and loses about 0.03.
- Settings chosen on one day and used on the other (`26`) are worse still (LR tuned on 22 Aug gives 0.30 on 25 Aug): thresholds do not carry across days; the fixed 0.6 rule does.
- QDA and NB are best at pink (precision 0.84 vs 0.71) but poor at white. Untested idea, for the new set only.
- Every pixel's result depends only on its colour, so a colour look-up (about 370,000 distinct colours per image) gives identical output in 0.1-1.8 s per image for every classifier.
- Caveat: the hybrid's and YOLO 512/0.10's settings were chosen on these same tiles earlier; LR 0.6 was not. A new validation set is needed (`28`, drive required).

## Independent test on 50 NEW tiles (scripts 28, 29a, 29b; Nov 15 2026)

50 new tiles (19 Aug 20, 22 Aug 15, 25 Aug 15) from images never used before, at least 3 m from old tiles,
marked by Ahmed BEFORE any detection was seen. Every method run ONCE with FROZEN_SETTINGS.txt (fixed Nov 11).
159 real flowers (104 white, 55 pink). F1, all flowers [95% interval over tiles]:

| Method | All F1 | White F1 | Pink F1 |
|---|---|---|---|
| Hybrid: ours + YOLO 512 (conf >= 0.25, 15 px) | **0.747** [0.669, 0.817] | 0.776 | 0.740 |
| RF tuned | 0.718 | 0.686 | 0.768 |
| QDA tuned | 0.688 | 0.599 | 0.800 |
| Ours (current) LR 0.6, full pipeline | 0.687 [0.604, 0.763] | 0.673 | 0.740 |
| LR 0.6 without the 19 Aug spot check | 0.664 | 0.605 | 0.740 |
| MLP tuned | 0.662 | 0.594 | 0.750 |
| NB tuned | 0.649 | 0.532 | 0.786 |
| YOLO 512/0.10 | 0.628 | **0.795** | 0 (white only) |
| SVM-LinearFast tuned | 0.576 | 0.408 | 0.812 |
| AdaBoost tuned | 0.520 | 0.436 | 0.699 |
| YOLO their exact 1376/0.5 | 0.496 | 0.650 | 0 |

Paired differences vs ours (all flowers): hybrid +0.061 [+0.018, +0.109] (real); RF +0.031 [-0.038, +0.101] (tie);
QDA, MLP, NB tie; SVM-LinearFast -0.111 and AdaBoost -0.167 (really worse). White: YOLO 512/0.10 beats ours
by +0.121 [+0.023, +0.220]. 19 Aug is the hardest day for every method. Results: results/test_set/new_scores.csv, new_paired.csv.

## Pink test, per day and combined, with time (scripts 30a, 30b, 30c; Nov 15 2026)

Pink rule chosen on the OLD 40 tiles only (30a, 1 260 candidates) and frozen in results/test_set/PINK_FROZEN.txt:
white from the hybrid, pink from QDA (reg 0.5) with P(pink)+P(white) >= 0.7, replacing our pinks.
Then scored once on the 50 new tiles (30b). Pink F1 (TP / FP / FN), new tiles:

| Method | 19 Aug (22 pink) | 22 Aug (18) | 25 Aug (15) | All (55) | All-flower F1 | s / full image (1 core) |
|---|---|---|---|---|---|---|
| Hybrid (ours pink, 0.6) | 0.870 | 0.686 | 0.652 | 0.740 (47/25/8) | 0.747 | 86 |
| Hybrid + QDA pink 0.7 (frozen choice) | 0.850 | 0.765 | 0.800 | 0.807 (44/10/11) | 0.769 | 140 |
| Hybrid + NB pink 0.8 (secondary) | 0.850 | 0.788 | 0.848 | 0.830 (44/7/11) | 0.776 | 124 |
| Hybrid + LR pink 0.8 (secondary) | 0.857 | 0.727 | 0.811 | 0.804 (45/12/10) | 0.774 | 106 |

All-days paired pink difference vs the hybrid: QDA +0.067 [-0.007, +0.138], NB +0.090 [+0.012, +0.167],
MLP +0.067 [+0.003, +0.130], LR 0.8 +0.063 [-0.009, +0.134]. Every pink candidate cuts false pinks
(25 -> 5-14); the gain is on 22 and 25 Aug (25 Aug: 16 of our 31 pinks were false); 19 Aug is already good.
Files: results/test_set/by_day_scores.csv, by_day_paired.csv, by_day_time.csv; results/tuning/pink/old_choice.csv.

## Where flowers are lost, and the rule fix (scripts 31-34; Nov 15 2026)

31 (all 90 tiles, exact copy of the pipeline checked: 0 differences): white flowers are lost mainly at the size
rule (23), the classifier/confidence gate (24, mostly 19 Aug: cream flowers look like soil), the colour rule (11)
and opening (8); YOLO recovers 33 of the 70. Pink is rarely missed (17 of 108); the pink problem is FALSE pinks:
41, small (median 28 px vs 79), browner, weaker P(pink) (max 0.89 vs 0.99); some look like wilted pink blooms (to check).
MLP gives the same class as LR on 96-99% of pixels (= a slower copy of LR); QDA differs strongly (curved boundaries).

32 (old 40 tiles only, 1 536 settings, rule: no old day/class worse, then best F1) chose plain LR with
pink confidence gate 0.8 (was 0.6) and YOLO conf 0.15 (was 0.25). LR with squared colour terms failed (25 Aug white 0.52).
33, new 50 tiles (F1 all / white / pink):

| | 19 Aug | 22 Aug | 25 Aug | All days |
|---|---|---|---|---|
| Current hybrid | 0.724 / 0.719 / 0.870 | 0.755 / 0.794 / 0.686 | 0.783 / 0.913 / 0.652 | 0.747 / 0.776 / 0.740 |
| New rules + YOLO | 0.733 / 0.723 / 0.857 | 0.771 / 0.794 / 0.727 | 0.857 / 0.894 / 0.811 | 0.773 / 0.775 / 0.804 |

All days, all flowers +0.025 [+0.004, +0.048] (real); pink +0.063 [-0.009, +0.134]; white -0.001.
Not better in every cell: 19 Aug pink -0.012 (2 pinks lost), 25 Aug white -0.019 (1 extra false white).
Time (real full image, 1 core): current program ~41-49 s + YOLO ~42-51 s; with the colour look-up 23-32 s + YOLO;
the new rules cost nothing extra. 34 (Dryad, other field): Tp 0.8 cuts false pinks per image 2.5->0.9, 13.7->0.7,
5.7->1.8 (as good as QDA pink); white unchanged (0.16-0.27, far below YOLO 0.79): no version of ours transfers.

## Altitude (`15a`, `15b`, simulated by shrinking the tiles)

Our size limits are in **pixels**.
- At twice the height, white recall falls from 55% to 5% with fixed limits.
- With the limits converted to **centimetres** (GSD scaling: area × s², distance × s, where GSD = 0.0211 cm/px × altitude in m), all-flower F1 stays at 0.71–0.77.

**Any flight that is not at about 10 m needs the GSD-scaled limits.**

## Training points (`16`)

- 23 of 361 points (6%) look like a different class to a model trained without them (listed in `results/training_check/suspect_points.csv`).
- Most are white-vs-soil (yellowish) and sunlit leaf-vs-white.
- The 22 Aug calibration shifts leaf colour by +70–90 per channel (haze).

## Scripts

| Script | Job |
|---|---|
| 01–02 | Drive index and overlap groups |
| 03 | YOLO on the showcase images |
| 04 | Same flower in two images (SIFT, Lincoln–Petersen) |
| 05 | Make the test tiles |
| 06 | Mark the tiles (left click = white, right click = pink) |
| 07a / 07b | Ours and YOLO on the tiles |
| 08 | All scores with 95% intervals |
| 09–11 | Classifier comparison and stage ablation |
| 12 | Small-white rescue |
| 13 | YOLO at their settings |
| 14 | Split and edge flower fixes |
| 15a / 15b | Altitude check |
| 16 | Training-point check |
| 17 | Hybrid |
| 18 | Paired significance test |
| 19-24 | Dryad external test, YOLO pictures on our images |
| 25, 25b | Tune every classifier; YOLO down to conf 0.01 |
| 26, 26b | Final comparison: day to day, and mixed-tile folds |
| 27 | Runtime of the tuned classifiers |
| 28 | New validation tiles (drive, read-only) |
| 29a | YOLO on the new tiles (.venv) |
| 29b | Independent score of every frozen method on the new tiles |
| 30a | Choose the pink classifier on the old tiles (frozen before 30b) |
| 30b | New tiles per day + all days, with time per full image |
| 30c | YOLO time per day, one core (.venv) |
| 31 | Loss audit: where each missed flower is lost, what each false detection is |
| 32 | Rule search on old tiles (frozen in RULES_FROZEN.txt) |
| 33 | New rules on new tiles per day + full-image time |
| 34 | Transfer of the pink fixes to the Dryad images |

## Word report by day (scripts 35, 35b, report_docx) — 19 Nov 2026
- `35_report_tables.py`: every method, test tiles (25 Aug, 22 Aug, 22+25, 19 Aug, all) and old tiles; writes `results/report/scores.csv`, `paired.csv`. Matches 30b/33 exactly (228/228 checks).
- `35b_variant_c025.py`: pink gate 0.8 + YOLO 0.25 (white identical to current hybrid on every day; not pre-chosen, stated in the report).
- `report_docx/build.js` (node, `docx` package) -> `results/report/Results_by_day_2026-11-19.docx`.
- `38_methods_visual.py` (+ `38a_yolo_boxes.py` in .venv for YOLO boxes): every method shown like Cotton_Flowers (5 corner crops, "Cropped Image - ringed" | "Final Output" on black, yellow = white, magenta = pink) on whole images; pictures in `results/methods_visual/<day>/`.
- `39_check_areas.py`: checks that all 90 test tiles are different ground (image centre, >= 3 m apart within a day, new >= 3 m from old, SIFT proof for pairs < 4 m) and that the images shown by 38 cannot overlap; `results/area_check/`.
- `40_xu2018.py` (.venv): Xu et al. 2018 (Frontiers in Plant Science) rebuilt from the paper (no code was published): bright-spot candidates (CIELAB L) + small CNN on 36x36 patches, white only. `check` = train on one old day, score the other (old tiles only); `test` = train on all 40 old tiles, run once on the 50 new tiles. Two versions: published (L >= 0.75) and adapted (L >= 0.90, chosen on old tiles because bright soil glues flowers together at 0.75). `results/xu2018/`.
- `41_count_error.py`: count error per tile (MAE with interval, RMSE, bias, R^2, total % error) for every method of 35, RECOMMENDED and the Xu versions, next to F1 and time; checks its F1 equals 35. `results/report/count_error.csv`.
- `42_xu_tune.py` (.venv): fair tuning of Xu 2018 on the OLD tiles only (brightness 0.85/0.90/0.95, training data = old tiles / their group's Dryad drone flowers / both, CNN cut-off 0.3-0.9; train one old day, score the other). Chosen: 0.95, Dryad, 0.5 (`results/xu2018/XU_FROZEN.txt`); `test` runs it once on the new tiles. Scored by 41.
- `43_petti_wscount.py` (.venv): Petti & Li 2022 weakly-supervised counter (WS-Count) rebuilt in PyTorch from their code (branch feature/ws-count): trained on Dryad drone patches with YES/NO labels only; `train` (capped by TRAIN_MIN minutes; uses a GPU if present), `ours` writes `results/petti/counts.csv`; 41 then writes `count_error_petti.csv`.
- 38 default = the 5 best methods (Hybrid + NB / QDA / SVM / MLP pink, RECOMMENDED): 6 panels per crop.

## 2-class YOLO (white + pink), trained on Google Colab (2026-11-24)
- scripts/44_yolo2_data.py   : training data (40 old marked tiles -> 26 px boxes; 320 extra crops from the 27 local full images,
                               labelled where our pipeline and the published YOLO agree, unsure spots blurred; crops that could show
                               the same ground as a same-day marked tile are left out). Test tiles go to Colab as images only.
- scripts/45_yolo2_colab.py  : the Colab notebook (Drive folder cotton_yolo2). Choices made on the old tiles only (train one day,
                               score the other): data {hand, hand+extra} x size {512, 896} x white/pink cut-offs.
                               Chosen: hand+extra, 512, white 0.4, pink 0.6 (results/yolo2/colab/YOLO2_FROZEN.json). Final weights: Drive cotton_yolo2/results/yolo2_final.pt
- scripts/46_yolo2_score.py  : scores the test tiles on the Mac (same matching); combination with LR chosen on the old tiles -> YOLO2 alone.
                               results/yolo2/yolo2_scores.csv, yolo2_per_tile.csv
