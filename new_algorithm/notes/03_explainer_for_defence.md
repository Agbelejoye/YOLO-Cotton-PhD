# What we are doing, why, and how to defend it

Written 14 Dec 2026. Every number below was re-checked today from the files named next to it.

---

## 1. Where we are, in one minute

**The problem.**
- We count white and pink cotton flowers in drone photos.
- Today we use **one photo per spot**: YOLO2 finds flowers, and we count the boxes above a confidence cut-off.
- That count has two faults:
  1. It misses every flower that is hidden, faint or shaded **in that photo**. No loss function, cut-off or NMS change can bring back a flower that leaves no trace in the image.
  2. It comes with **no uncertainty**. It is one number with no ± attached.

**The fact we use.**
- The drone takes overlapping photos, so every spot on the ground appears in about 4–21 photos.
  - Source: `results/overlap_check.txt`.
- A flower missed in one photo is often found in another.
- "Found in photos 1 and 3, missed in 2" is a **capture history**. It is the same kind of data ecologists use to count animals by catching, marking and re-catching them.

**The contribution.** A statistical layer on top of YOLO that:
1. uses all the photos of one flight as repeated looks at the same flowers;
2. estimates **how many flowers there are, including the ones YOLO missed**;
3. gives a **95% interval** for the count;
4. comes with **proofs**:
   - one photo cannot identify the true count;
   - several photos can, even with false detections;
   - the matching error is bounded;
   - the estimator is consistent and efficient.

**Status.**
- Steps R2, R3 and R4 are done: the overlap check, lining up the photos, and running YOLO2 on all of them.
- **First real-data test (today): it works.** See section 5.

---

## 2. YOLO2: what it is, why we use it, and whether it is new

**YOLO2 is NOT "YOLOv2 (2017)".** It is our own name for "our 2-class YOLO". It is a fine-tuned YOLOv8m. I checked this today by loading `results/yolo2/colab/yolo2_final.pt`.

| Question | Answer (checked) |
|---|---|
| Architecture | YOLOv8m (ultralytics 8.4.189): C2f backbone, SPPF, FPN+PAN neck, anchor-free decoupled `Detect` head; **25.9 M parameters** |
| Classes | 2: `white`, `pink` |
| Started from scratch? | **No.** It started from the published YOLOv8m weights of Adhikari/Petti et al. (2025, UGA; data and weights on Dryad, doi 10.5061/dryad.5qfttdzhb; code github.com/UGA-BSAIL/aerial_flower_counting). That model detects **white flowers only**. |
| What we changed | Fine-tuned it to detect white **and** pink, on our 40 hand-marked "old" tiles plus machine-labelled extra crops (only crops where two methods agreed). Settings: 30 epochs, 512 px input, AdamW, up–down and left–right flips (`scripts/44_yolo2_data.py`, `45_yolo2_colab.py`) |
| How the settings were chosen | Only on the old tiles: train on 22 Aug and score 25 Aug, then the reverse. Then frozen as hand+extra, 512 px, cut-off white 0.4, pink 0.6 (`YOLO2_FROZEN.json`). The 50 test tiles were used **once**, at the end. |
| Test result (50 unseen tiles, 3 days) | F1: all flowers **0.830**, white 0.831, pink **0.883**. It found 132 of 159 flowers, with 27 false and 27 missed (`results/yolo2/yolo2_scores.csv`). |
| Against our earlier best (pixel classifier + white-only YOLO) | All-flower F1 0.830 vs 0.774. Pink 0.883 vs 0.804. |
| Is the algorithm new? | **No.** YOLO2 is a well-trained **tool**, not the contribution. It is our per-photo detector. |
| Why use it | It is the best detector we have on our own images, and Prof. Kim asked for a method that is *compatible with YOLO and compared against it*. Keeping YOLO2 unchanged makes the comparison fair: any gain comes from our layer, not from a better detector. |

**Say this in a defence:** "The detector is standard, a fine-tuned YOLOv8m. My contribution is what happens *after* detection: turning many uncertain detections across overlapping photos into a count with an error bar, and proving when that works."

**A trap to be ready for.**
- On the test tiles, YOLO2 counted 159 boxes for 159 real flowers. The total looks perfect.
- But that is because 27 misses and 27 false boxes cancel out. It is *right for the wrong reason*, and it would not cancel on another field.
- Our layer models misses and false boxes **separately**. That is why it can be right for the right reason.

---

## 3. The papers: what each does, how it performs, what to note, and what we take

Full details and equations are in `01_how_the_papers_work.md`. All of these papers were checked to exist. Performance numbers are the ones reported in the papers themselves.
- VOC mAP = accuracy on the PASCAL VOC benchmark.
- COCO AP = accuracy on the harder COCO benchmark.
- These scores are not comparable with our F1.

### 3a. The YOLO line: how the detector we use was built

| Paper | What it does | Reported performance | Note for us | What we take |
|---|---|---|---|---|
| **YOLOv1** (Redmon et al., CVPR 2016) | Grid; each cell predicts 2 boxes and 1 class; one pass, squared-error loss | 63.4 mAP on VOC 2007, 45 frames/s | The authors admit it "struggles with small objects that appear in groups", and that the loss does not match the goal | The training goal (box fit) is not the quantity we report (a count). No later version fixed this. |
| **YOLOv2/YOLO9000** (Redmon & Farhadi, CVPR 2017) | Anchor boxes chosen by k-means; bounded offsets | 78.6 mAP on VOC 2007 | Anchors matter when object sizes vary | Our flowers all have about the same size, so anchors don't help us |
| **YOLOv3** (2018, report) | 3 scales, logistic objectness, Darknet-53 | (COCO; see paper) | Many choices were trial and error; focal loss "dropped our mAP" and they "aren't totally sure" why | Prof. Kim's point that YOLO is engineering rather than mathematics, in the authors' own words |
| **YOLOv4** (Bochkovskiy et al., 2020) | Systematic test of training tricks ("bag of freebies/specials") | 43.5% AP on COCO, about 65 frames/s | No theory | From v4 on, progress came from combining parts; v5 and v8 have **no paper** |
| **Review** (Terven & Cordova-Esparza, 2023) | History v1 → v8 | — | Lasting weakness: small and overlapping objects | Confirms what YOLOv8 is made of |

### 3b. The parts inside YOLOv8, and so inside YOLO2

| Paper | Role in YOLOv8 | Reported evidence | Note for us |
|---|---|---|---|
| **YOLOX** (Ge et al., 2021) | Anchor-free, decoupled head; SimOTA assignment | Decoupled head: the NMS-free version lost 0.8 AP instead of 4.2 | Matching predictions to objects is an optimisation problem, solved approximately |
| **DIoU/CIoU** (Zheng et al., AAAI 2020) | Box loss | Faster and better box fitting | For round flowers of one size, CIoU reduces to a **centre-distance** loss |
| **GFL/DFL** (Li et al., NeurIPS 2020) | Each box edge is predicted as a probability distribution | — | The only probabilistic part of YOLO, and its uncertainty is **thrown away** before counting |
| **TOOD** (Feng et al., ICCV 2021) | Task-aligned assigner (YOLOv8 uses top-k 10, α 0.5, β 6) | — | Training is shaped around NMS, a hand-made post-processing step |
| **FPN** (Lin et al., CVPR 2017) | Multi-scale features | — | High-resolution maps help small objects (ours are about 12 px at 512) |
| **Focal Loss** (Lin et al., ICCV 2017) | Handles the background imbalance | — | Helps on some data sets and not on others (YOLOv3) |

### 3c. Point and counting methods: our first ideas, now only baselines

| Paper | Idea | Reported evidence | Why it is not our contribution |
|---|---|---|---|
| **CenterNet** (Zhou et al., 2019) | Objects as heatmap peaks; no NMS | Adding NMS changed AP only from 39.2 to 39.7 | "Points instead of boxes" is already published |
| **P2PNet** (Song et al., ICCV 2021) | Points with one-to-one Hungarian matching | — | Training on points is already published. It also shows our fake 26 px boxes are a known weak spot. |
| **Lempitsky & Zisserman** (NeurIPS 2010) | Count = integral of a learned density | — | Gives no flower locations |
| **DM-Count** (Wang et al., NeurIPS 2020) | Optimal-transport counting loss, with **theorems** | Theorem: Gaussian-smoothed targets generalise worse | **A model of the paper we want**: a method backed by proofs |
| **Bayesian Loss** (Ma et al., ICCV 2019) | Supervises expected counts | — | A probabilistic view of counting |
| **NMS papers**: Soft-NMS, learned NMS, Adaptive NMS, DPP, DETR, YOLOv10 | Remove or replace NMS | — | Heavily studied. **We also measured that NMS is not our problem**: NMS would remove about 0.2 of our 308 flowers (`results/spacing_check.txt`). |

### 3d. Papers in our own lane: the ones a reviewer will compare us with

| Paper | What it does | Gap we fill |
|---|---|---|
| **Xu et al. 2018**, Front. Plant Sci. (cotton blooms) | Uses the overlap only to **remove double counts** (3-D positions, then clustering) | A flower missed in every photo stays missed; there is no uncertainty |
| **Stein et al. 2016**; **Liu et al. 2019** (fruit) | Track fruit across frames and remove duplicates | Same gap |
| **Adhikari/Petti et al. 2025** (UGA) | YOLOv8m for white cotton flowers; our starting weights | Single image, white only |
| **Couturier et al. 2024**, Sci. Rep. | Capture–recapture from **repeated drone flights**, read by people | No automatic detector, false detections or proofs |
| **Huggins 1989**; **Borchers & Efford 2008** | Capture–recapture theory: conditional likelihood, spatial version | Built for animal traps, not detector scores or image matching |
| **Royle & Link 2006**; **Augustine et al. 2018** | False positives and uncertain identity in ecology | They warn that false positives can make the model non-identifiable. Our theorem T2 must solve this. |

**What to say about novelty:**
- "I found no paper that treats the overlapping photos of one flight as recapture occasions, using an automatic detector's scores, with false detections and uncertain matching, and with proofs."
- The formal Google Scholar check, step R1, is still to do.

---

## 4. Is this new code, or still the old ideas?

**New, built on top of YOLO2.**

| Kept from before | Dropped as "the contribution" | New since 13 Dec |
|---|---|---|
| YOLO2 as the per-photo detector, unchanged | Points instead of boxes (published: CenterNet, P2PNet) | `new_algorithm/code/01`–`06`: spacing check, overlap check, photo registration, YOLO2 on all views, flower matching, first capture–recapture test |
| The 89 hand-marked tiles as truth | A new NMS rule (heavily studied; not our problem) | The multi-view capture–recapture model and theorems T1–T5 (`02_research_direction.md`) |
| The fair test design (choose on the old tiles, test once on the new) | Density counting (published) | The NMS-as-Matérn-thinning lemma, kept as a side result |

---

## 5. Tested today: does the idea work on real data?

The script is `new_algorithm/code/06_capture_recapture_check.py`; the output is `results/capture_recapture_check.txt`.

**What it does.**
- For each marked flower on the **unseen** tiles, it looks up in which photos YOLO2 found it (at the frozen cut-offs).
- It fits a detection probability p = logistic(a + b·camera distance) by Huggins' conditional likelihood. This uses only flowers seen at least once; **the true count is never used**.
- It then estimates N̂ = Σ 1 / P(seen at least once).

| Group | True | YOLO2, own photo | Seen in ≥1 photo (Xu 2018 style) | **Capture–recapture (95% range)** |
|---|---|---|---|---|
| 25 Aug | 37 | 34 | 36 | **36.1 (35–37)** |
| 22 Aug | 48 | 40 | 43 | **48.2 (43–53)** |
| 19 Aug | 73 | 60 | 68 | **71.5 (68–75)** |
| All, white | 104 | 86 | 97 | **105.7 (99–112)** |
| All, pink | 54 | 48 | 50 | **53.4 (49–58)** |
| **All** | **158** | **134** | **147** | **159.2 (151–167)** |

- **Every interval contains the truth.**
  - YOLO2 on one photo is 15% low.
  - Removing double counts across photos (the Xu approach) is still 7% low.
- **b < 0 on every day:** the further away the other camera, the lower the chance of finding the flower.
  - This is real heterogeneity, the case the model is built for.
  - It was also seen in R4: a flower is found 57–61% of the time when the other camera is near, and 31–35% when it is far.

**Limits (say them before anyone asks):**
1. In this test we used the hand marks to know which detection belongs to which flower. So **false detections did not enter**. Handling them is the real job of the full model; there are about 2–3 false boxes per extra photo.
2. "Truth" here means flowers a person could see in the tile's own photo. Flowers hidden from *every* angle are in neither the truth nor the estimate. Theorem T5 addresses this, and step R5 marking improves the truth.
3. The variance uses only the Poisson-binomial part. Parameter uncertainty (the delta method) is still to be added.

So the test shows the **estimator works when matching is known**. The open research is doing it when matching is uncertain and false boxes are present. That is exactly theorems T2 and T3.

---

## 6. The paper: recommended structure

**Working title:** *Counting what the detector misses: multi-view capture–recapture for object counts from overlapping drone images, with identifiability and error guarantees.*

1. **Introduction.**
   - Single-image detectors, YOLO included, count only what is visible, and give no uncertainty.
   - Mapping flights photograph every spot several times.
   - Contribution: a model, theorems, and a field test on cotton flowers (white and pink).
2. **Related work.** Uses section 3: the YOLO line, counting methods, multi-view de-duplication (Xu, Stein, Liu), and capture–recapture (Huggins, Borchers & Efford, Royle & Link, Augustine, Couturier).
3. **Model.**
   - Flowers form a point pattern on the ground.
   - Each photo has a known geometry: ground alignment plus the **parallax line**, so a flower at height h is shifted by k·b with k = h/(A−h). We measured k ≈ 0.05 in R4.
   - Detection probability p_k(x) = logistic(β₀ + βᵀz + u_x).
   - False detections follow a Poisson process with rate μ_k.
   - YOLO scores are marks with densities f₁ (real) and f₀ (false).
   - Colour: white and pink are two classes. YOLO's class label is itself uncertain (97% of matches in other photos keep the marked colour, R4), so colour is modelled too, with a confusion matrix.
4. **Theory.**
   - T1: one view cannot identify N.
   - T2: K ≥ 2 views plus score marks identify (N, β, μ).
   - T3: the matching-error bound exp(−c·d²/σ²) along the parallax line.
   - T4: consistency, asymptotic normality, and that thresholding loses information.
   - T5: bias under hiding that is correlated across all views.
5. **Estimation.** Detection → matching along the parallax line → conditional likelihood (EM over unknown matches) → N̂ with a 95% interval, for white and for pink.
6. **Simulation.** Known truth; checks each theorem; tests sensitivity to registration noise, false-box rate and number of views.
7. **Field study.** Three days and 89 marked tiles, plus R5 patches marked in every photo. Methods compared:
   1. YOLO2, one photo;
   2. YOLO2 with removal of double counts (Xu 2018 style);
   3. ours.

   Scores: count error, bias, and whether the 95% intervals contain the truth 95% of the time.
8. **Discussion.** Limits (correlated hiding, wind) and other uses (fruit, wildlife, crowds).

Realistic time: a first result (simulation + T1–T3 + one field day) takes a few months.

---

## 7. How the code will be structured: getting white and pink cleanly counted

Each step reads the previous step's output; it is never re-run by hand. Steps 01–06 exist and run. Steps 07–11 are the plan.

```
DRONE PHOTOS (Seagate, read-only)
 01_spacing_check      how close flowers are            -> NMS is not the problem            [done]
 02_overlap_check      which photos see each spot       -> 4-21 photos per tile              [done]
 03_register_views     line up photos on the ground     -> 77/89 tiles, 2-3 px error         [done]
 04_yolo2_views        YOLO2 on every photo (conf>=0.05, both classes, scores kept)          [done]
 05_match_flowers      match along the parallax line    -> capture histories                 [done]
 06_capture_recapture_check   estimator with known matching -> 159 vs 158                    [done]
 ---------------------------------------------------------------------------------------------
 07_simulate           simulated fields with known truth (our spacing, p, false-box rate, colours)
 08_candidates         group ALL boxes across photos into candidate flowers along parallax lines
                       (no hand marks used) -> each candidate: its box in each photo, score, class
 09_fit_model          EM/likelihood: P(candidate is real), P(white vs pink), p_k, mu_k, f1/f0
 10_count              N_white, N_pink with 95% intervals per tile/plot
 11_compare            vs YOLO2 one-photo and Xu-style de-duplication; on simulation + field
```

How white and pink are kept clean:
- **Detection.** YOLO2 already outputs a class and a score for every box (step 04). No cut-off is applied: the score is kept as data.
- **Colour across photos.** One real flower can be labelled white in one photo and pink in another (in R4, 97% of matches in other photos kept the marked colour; 3% switched). In step 09, each candidate gets a *true* colour c ∈ {white, pink}, with a confusion matrix P(YOLO says j | true colour c) estimated from all photos. Several looks at the same flower vote on its colour, weighted by score.
- **False boxes.** In step 09, a candidate seen once with a low score, in a far photo, has a low P(real). Such candidates are mostly leaves and light spots: about 2–3 per extra photo, which the R4 eye check confirmed.
- **Output.** For each plot: white count ± interval, and pink count ± interval.
- **Later extension.** A white flower turns pink in about a day (Xu 2018). Flights on consecutive days could then link white today with pink tomorrow.

---

## 8. Questions you will be asked, and the answers

- **"Isn't this just YOLO?"**
  - No. YOLO2 is the unchanged per-photo detector.
  - The contribution is the counting model across photos and its theory.
  - YOLO alone cannot count unseen flowers or give an interval (theorem T1).
- **"Why not train a better detector?"**
  - A flower hidden under a leaf leaves no trace in that photo, so a better detector still misses it.
  - Another photo might see it. Only several views can recover it.
- **"Xu et al. 2018 already used overlapping images."**
  - They removed double counts.
  - We also estimate the flowers that every photo missed, and give uncertainty and proofs.
  - In today's test their approach is 7% low; ours is within 1%.
- **"Capture–recapture assumes the same chance of capture for every flower."**
  - We don't assume that.
  - p depends on view angle (b < 0 on every day), and u_x models flowers that are hard to see from any angle.
  - T5 gives the bias when hiding is correlated across views.
- **"How do you know two boxes are the same flower?"**
  - Through ground registration (2–3 px error) plus the parallax line (k ≈ 0.05).
  - T3 bounds the error. Flowers are at least 15 px apart, with a median of 130 px.
- **"What about false detections?"**
  - They are modelled as a Poisson process, and the score marks separate them from real flowers.
  - This is the hardest part (Royle & Link 2006) and the centre of theorem T2.

---

## 9. What I recommend next

1. **R1 novelty search.** I do it, and you confirm before we claim novelty.
2. **Step 07 simulation + T1.** T1 is short, and the simulation lets us test T2 and T3 before proving them.
3. **R5 marking.** About 20 patches across all their photos: YOLO2 pre-marks, you correct. This gives truth *with* false boxes for step 09.
4. **Show Prof. Kim** this document plus the test in section 5. It shows the direction is real, compatible with YOLO, and mathematical.
