# How the papers work: a summary of each, and what it means for our flower model

Written 13 Dec 2026.

**How this was checked**
- Every paper below was opened and checked: title, authors, year and arXiv/DOI match the real paper.
- Equations were copied from the paper text itself, not from memory.
- The YOLOv8 settings were also read from the ultralytics code we actually run (`.venv`, version 8.4.189).
- Two papers could only be read through their arXiv HTML pages (P2PNet, and the Terven review); this is marked where it applies.

**Our setting, used throughout**
- Each flower is about 21 px wide in the full image.
- At our YOLO input size of 512, a 900 px wide tile is shrunk by 0.57, so a flower becomes about 12 px.
- YOLOv8's finest output grid has cells 8 px apart, so one flower covers only about 1.5 grid cells.
- Our marks are POINTS, and we turn them into fake 26 px boxes.
- Our duplicate-removal (NMS) setting is IoU 0.5, class-agnostic (`scripts/45_yolo2_colab.py`, line 75).

---

## Part A. The history of YOLO (the "handful" of papers Prof. Kim asked for)

### A1. YOLOv1 — Redmon, Divvala, Girshick, Farhadi. "You Only Look Once: Unified, Real-Time Object Detection". CVPR 2016. arXiv 1506.02640

**How it works**
- The image is cut into an S × S grid. On PASCAL VOC, S = 7.
- The rule (verbatim): "If the center of an object falls into a grid cell, that grid cell is responsible for detecting that object."
- Each cell predicts B = 2 boxes. Each box is (x, y, w, h, confidence), plus C class probabilities for the whole cell.
- The output is one tensor of size S × S × (5B + C), which is 7 × 7 × 30 on VOC.
- Confidence is defined as Pr(Object) · IOU(pred, truth).
- Test score: Pr(Class_i | Object) · Pr(Object) · IOU = Pr(Class_i) · IOU.

**Loss.** The loss is a sum of squared errors (paper eq. 3):

```
λ_coord Σ_i Σ_j 1^obj_ij [(x_i − x̂_i)² + (y_i − ŷ_i)²]
+ λ_coord Σ_i Σ_j 1^obj_ij [(√w_i − √ŵ_i)² + (√h_i − √ĥ_i)²]
+ Σ_i Σ_j 1^obj_ij (C_i − Ĉ_i)²
+ λ_noobj Σ_i Σ_j 1^noobj_ij (C_i − Ĉ_i)²
+ Σ_i 1^obj_i Σ_c (p_i(c) − p̂_i(c))²,      λ_coord = 5, λ_noobj = 0.5
```

- The square root of w and h is used so that an error in a small box costs more than the same error in a large box.
- λ_noobj = 0.5 is there because most cells are empty. Without it, the empty cells "overpower" the gradient and training can diverge.
- The box that is "responsible" for an object is the one of the B boxes with the highest current IOU with the truth box.

**After prediction**
- 98 boxes come out per image.
- NMS removes duplicates. The paper says NMS "adds 2-3% in mAP".

**What the authors admit is weak** (Section 2.4)
1. Strong spatial constraint: each cell has only 2 boxes and 1 class, which "limits the number of nearby objects".
2. In their words: "Our model struggles with small objects that appear in groups, such as flocks of birds."
3. Coarse features after many downsampling layers.
4. The loss treats errors in small and large boxes the same. "Our main source of error is incorrect localizations."
5. Sum-squared error "does not perfectly align with our goal of maximizing average precision".

**Results:** 63.4 mAP on VOC 2007 at 45 frames per second.

**Meaning for us**
- Weakness 2 is exactly our situation: small objects, many per image.
- Weakness 5 is the deeper problem: the training goal (a box-fitting error) is not the quantity we report (a COUNT). No later YOLO version fixed this.

### A2. YOLOv2 / YOLO9000 — Redmon, Farhadi. "YOLO9000: Better, Faster, Stronger". CVPR 2017. arXiv 1612.08242

**What changed**
- Anchor boxes (box "priors").
- The prior shapes are found by k-means on the training boxes, using the distance d(box, centroid) = 1 − IOU(box, centroid). They chose k = 5.
- A bounded box parametrisation:

  ```
  b_x = σ(t_x) + c_x,   b_y = σ(t_y) + c_y,   b_w = p_w e^{t_w},   b_h = p_h e^{t_h},
  Pr(object) · IOU(b, object) = σ(t_o)
  ```

  Here (c_x, c_y) is the cell corner and (p_w, p_h) is the prior size.
- A "passthrough" layer from 26 × 26 features (+1%).
- Multi-scale training (input size from 320 to 608).
- Result: 78.6 mAP on VOC 2007.

**Why**
- The earlier offset formula was "unconstrained", so training was unstable at the start.
- The sigmoid keeps each prediction inside its own cell.

**Admitted weak points**
- The hand-picked anchor sizes needed clustering.
- The 13 × 13 map "may benefit from finer grained features for localizing smaller objects".

**Meaning for us**
- Our flowers all have nearly the same size, so k-means on box shapes would give one cluster.
- The whole anchor machinery is wasted on our problem.

### A3. YOLOv3 — Redmon, Farhadi. "YOLOv3: An Incremental Improvement". arXiv 1804.02767 (2018, a tech report)

**What changed**
- Objectness uses logistic regression. Its target is 1 for the single prior that overlaps the object best.
- A prior that is not the best but has IOU > 0.5 is *ignored* (it gets no loss).
- One prior per object.
- Classes use independent logistic outputs with binary cross-entropy instead of softmax.
- Prediction at 3 scales, in an FPN-like way, with 9 k-means priors.
- Backbone: Darknet-53.

**Admitted weak points**
- "Performance drops significantly as the IOU threshold increases": its boxes are not precisely aligned with the objects.
- In "Things We Tried That Didn't Work", focal loss "dropped our mAP about 2 points", and "we aren't totally sure" why.
- Dual IOU thresholds also did not work. The authors call their formulation "a local optima at least".

**Meaning for us**
- Many design choices in YOLO were found by trial and error, and the authors say so.
- That is the "engineering" character Prof. Kim pointed out. The ignore threshold of 0.5 and the one-prior rule are heuristics with no stated principle.

### A4. YOLOv4 — Bochkovskiy, Wang, Liao. "YOLOv4: Optimal Speed and Accuracy of Object Detection". arXiv 2004.10934 (2020)

**What it is.** A large, systematic engineering study. The authors sort tricks into two groups:
- "Bag of freebies": things that cost only training time, such as Mosaic (mixing 4 images), CIoU loss, DropBlock and self-adversarial training.
- "Bag of specials": things that cost a little inference time, such as SPP, PAN, the SAM block, Mish activation and DIoU-NMS.

**"Eliminate grid sensitivity"**
- With b_x = σ(t_x) + c_x, a centre exactly on a cell border needs t_x → ±∞.
- Their fix is to multiply the sigmoid by a factor larger than 1.
- This is one of the few places where a mathematical defect is named and repaired.

**Result:** 43.5% AP on COCO at about 65 FPS.

**Meaning for us.** This paper adds no theory. It shows that progress from v4 onwards came from combining parts, which is why v5 and v8 have no papers of their own.

### A5. Review — Terven, Cordova-Esparza. "A Comprehensive Review of YOLO Architectures in Computer Vision: From YOLOv1 to YOLOv8 and YOLO-NAS". Mach. Learn. Knowl. Extr. 2023, 5, 1680–1716. arXiv 2304.00501

Read through the arXiv HTML page, of which roughly the first third was verbatim and the rest a summary.

- **YOLOv5** (2020) and **YOLOv8** (Jan 2023) were released by Ultralytics as code, with **no paper**.
- **YOLOv8** has a C2f backbone block and an anchor-free, decoupled head (the class part and the box part are computed separately).
- The review states YOLO's lasting weak point: accuracy suffers "mainly when dealing with small objects or objects with overlapping bounding boxes".

**What our YOLOv8 actually does** (checked in the ultralytics 8.4.189 code we run, `utils/loss.py`)
- Box loss = CIoU (paper A7) + DFL (paper A8), with gains box 7.5 and dfl 1.5.
- Class loss = binary cross-entropy, with gain 0.5.
- Label assignment = TaskAlignedAssigner (paper A9), with top-k 10, α = 0.5 and β = 6.0.
- NMS keeps candidates above a score cut and removes boxes with IoU above a threshold. Our setting is IoU 0.5, class-agnostic.

So **YOLOv8 = YOLOX-style anchor-free head + CIoU + DFL + TOOD assigner + FPN/PAN neck + classic NMS.** Papers A6–A11 below are those parts.

---

## Part B. The parts inside YOLOv8

### A6. YOLOX — Ge, Liu, Wang, Li, Sun. "YOLOX: Exceeding YOLO Series in 2021". arXiv 2107.08430

**Decoupled head**
- The class branch and the box branch are separated.
- Reason given: "the conflict between classification and regression tasks is a well-known problem".
- With a shared ("coupled") head, the NMS-free version lost 4.2 AP. With the decoupled head it lost only 0.8.

**Anchor-free.** Each location predicts 4 numbers directly. Anchors are "domain-specific and less generalized" and need clustering.

**Multi positives.** The centre 3 × 3 area of each object is treated as positive (+2.1 AP).

**SimOTA**
- Assigning predictions to objects is treated as optimal transport, with cost c_ij = L^cls_ij + λ L^reg_ij.
- Each object takes its k lowest-cost predictions, where k changes from object to object ("dynamic top-k").
- The full Sinkhorn solver cost 25% more training time, so it was simplified.

**NMS-free variant**
- They tried a one-to-one assignment, which removes the need for NMS, and it was slightly worse.
- The paper says it ran out of room for this experiment, so it is reported but not used in the final model.

**Meaning for us**
- "Which prediction is responsible for which object" is a matching problem. YOLOX solves it approximately and without guarantees.
- Our scorer already uses exact one-to-one Hungarian matching for evaluation.

### A7. DIoU / CIoU — Zheng, Wang, Liu, Li, Ye, Ren. "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression". AAAI 2020. arXiv 1911.08287

```
L_DIoU = 1 − IoU + ρ²(b, b_gt)/c²
L_CIoU = 1 − IoU + ρ²(b, b_gt)/c² + α v,
v = (4/π²)(arctan(w_gt/h_gt) − arctan(w/h))²,      α = v / ((1 − IoU) + v)
```

- ρ is the distance between the two box centres, and c is the diagonal of the smallest box that encloses both.
- **DIoU-NMS:** a box is removed only if IoU − ρ²/c² ≥ ε. In the paper's words, "two boxes with distant central points probably locate different objects".

**Meaning for us**
- For fixed-size round flowers, the aspect-ratio term v is about 0.
- The only useful part of CIoU is the centre-distance term ρ²/c².
- So, in effect, the box loss reduces to **a point-distance loss**. This supports dropping boxes for our problem.

### A8. Generalized Focal Loss (DFL) — Li, Wang, Wu, Chen, Hu, Li, Tang, Yang. NeurIPS 2020. arXiv 2006.04388

**Distribution Focal Loss (DFL)**
- Each box edge is predicted as a *probability distribution* over n bins y_0 < … < y_n. The prediction is ŷ = Σ_j P(y_j) y_j.
- The loss is DFL(S_i, S_{i+1}) = −[(y_{i+1} − y) log S_i + (y − y_i) log S_{i+1}]. The paper proves its minimum gives ŷ = y.
- The reason given is the "ambiguity and uncertainty of boundaries".

**Quality Focal Loss**

```
QFL(σ) = −|y − σ|^β [(1 − y) log(1 − σ) + y log σ]
```

The class score is trained to equal the IoU quality.

**Meaning for us**
- This is the one place where YOLOv8 is truly *probabilistic*: it predicts a distribution for each box edge.
- But that uncertainty is thrown away at the end. Only ŷ is kept, and NMS and the count ignore it.
- **No part of YOLO carries uncertainty through to the number of objects.**

### A9. TOOD — Feng, Zhong, Gao, Scott, Huang. "TOOD: Task-aligned One-stage Object Detection". ICCV 2021. arXiv 2108.07755

**The problem it targets.** Classification and localisation are "misaligned": the box with the best score is often not the best-placed box. NMS then keeps the wrong one.

**Alignment metric:** t = s^α · u^β, where s is the class score and u is the IoU.
- The paper uses α = 1 and β = 6. YOLOv8 uses α = 0.5 and β = 6.
- For each object, the m anchors with the largest t become positives. The paper uses m = 13; YOLOv8 uses top-k 10.
- The normalised t̂ (scaled so its maximum equals the object's best IoU) replaces the 0/1 label in the classification loss.

**Meaning for us**
- The assigner was designed "to cope with NMS". In other words, training is shaped around a hand-made post-processing step.
- That is a sign NMS itself is the part without a principle behind it.

---

## Part C. Background the YOLO papers build on

### A10. FPN — Lin, Dollár, Girshick, He, Hariharan, Belongie. "Feature Pyramid Networks for Object Detection". CVPR 2017. arXiv 1612.03144

- A top-down pathway plus lateral connections give semantically strong features at every scale.
- The paper notes that high-resolution maps "are important for detecting small objects".
- YOLOv3 and later use this idea (YOLOv8 uses FPN + PAN).

**Meaning for us.** Our flowers are about 12 px at input 512. A finer level (stride 4, often called "P2") would help. That is an engineering option, not a contribution.

### A11. Focal Loss — Lin, Goyal, Girshick, He, Dollár. "Focal Loss for Dense Object Detection". ICCV 2017. arXiv 1708.02002

**The problem.** A one-stage detector looks at "~100k locations", and almost all of them are background. That imbalance is "the central cause" of weak training.

**The fix**

```
FL(p_t) = −α_t (1 − p_t)^γ log(p_t),    γ = 2, α = 0.25
```

The bias is also started at a prior π = 0.01.

**Meaning for us**
- Our tiles are almost all leaves, with 0 to 15 flowers each, so the same imbalance applies.
- YOLOv3's report that focal loss did not help shows these fixes depend on the data set, with no general rule.

---

## Part D. Point-based and counting alternatives (our marks are points)

### A12. CenterNet — Zhou, Wang, Krähenbühl. "Objects as Points". arXiv 1904.07850 (2019)

**How it works**
- The network predicts a heatmap Ŷ ∈ [0,1]^{W/R × H/R × C}. Each object is a Gaussian bump Y = exp(−‖x − p̃‖² / 2σ_p²).
- The loss is a "penalty-reduced" focal loss, with α = 2 and β = 4:

  ```
  L_k = −(1/N) Σ { (1 − Ŷ)^α log Ŷ                 if Y = 1
                 { (1 − Y)^β Ŷ^α log(1 − Ŷ)         otherwise
  ```

- An offset head fixes rounding to the grid. The size is a separate head.

**No NMS.** Peaks are found with a 3 × 3 max-pool. Adding NMS changed AP only from 39.2 to 39.7.

**Collisions.** On COCO, 614 pairs out of 860,001 objects fall on the same centre at stride 4, which is under 0.1%.

**Meaning for us**
- This is almost exactly the "point instead of box" model I suggested last time. **So that idea is not new.**
- We can use it as an engineering baseline, not as the contribution.

### A13. P2PNet — Song, Wang, Jiang, Wang, Tai, Wang, Li, Huang, Wu. "Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework". ICCV 2021 (oral). arXiv 2107.12746

Read through the arXiv HTML page.

**How it works**
- The network predicts point proposals with confidences.
- They are matched one-to-one to the marked points with the Hungarian algorithm, using cost D = (τ‖p_i − p̂_j‖₂ − ĉ_j), with τ = 0.05.
- Loss = cross-entropy (unmatched proposals weighted by λ₁ = 0.5) + λ₂ · (squared distance), with λ₂ = 2e-4.
- **No NMS and no boxes.**

**Why.** The authors say making pseudo-boxes from point marks is "error-prone or even infeasible" and makes NMS "fail to suppress false detections". That is exactly what we did with our 26 px boxes.

**Admitted weak points**
- Scale variation is not handled.
- Failure cases are very large heads and grey-scale photos.

**Meaning for us.** Training on points with one-to-one matching is already published. It is a good second baseline, not a contribution.

### A14. Lempitsky, Zisserman. "Learning To Count Objects in Images". NeurIPS 2010 (Advances in NIPS 23, pp. 1324–1332)

**How it works.** Counting is turned into learning a density F(p). Its integral over any region is the count.

**MESA distance**

```
D_MESA(F1, F2) = max over all boxes B of | Σ_{p∈B} F1(p) − Σ_{p∈B} F2(p) |
```

- It is computed exactly with a maximum-subarray algorithm.
- Learning becomes a convex quadratic program, solved with cutting planes.

**Meaning for us**
- Counting without detection is possible, and the loss can be built around counts in regions rather than around boxes.
- It gives no flower locations, so it cannot be scored with our one-to-one matching.

### A15. DM-Count — Wang, Liu, Samaras, Hoai. "Distribution Matching for Crowd Counting". NeurIPS 2020. arXiv 2009.13077

**Theorem 1.** Training on Gaussian-smoothed points has a generalisation gap. In fact, "the better a good model performs on the Gaussian smoothed ground truth, the poorer it generalizes on the real ground truth".

**The method.** It uses count loss + optimal-transport loss + total-variation loss, and Theorem 2 gives a generalisation bound for each.

**Meaning for us.** This is **a model of the kind of result Prof. Kim wants**: a theorem that explains why a common choice (Gaussian smoothing) is worse. Our theorem should look like this, but about counting with a detector.

### A16. Bayesian Loss — Ma, Wei, Hong, Gong. "Bayesian Loss for Crowd Count Estimation with Point Supervision". ICCV 2019. arXiv 1908.03684

**How it works**
- Each marked point n gets an *expected count*, E[c_n] = Σ_m p(y_n | x_m) D(x_m). The loss is Σ_n |1 − E[c_n]|.
- Summing over the points gives the total count C = Σ_m D(x_m).

**Meaning for us.** Supervising expected counts (rather than pixels) is a probabilistic view of counting, so it is a useful ingredient.

---

## Part E. Papers that try to remove or fix NMS (checked through their arXiv pages)

| Paper (verified) | Idea | Weakness they state |
|---|---|---|
| Bodla, Singh, Chellappa, Davis. Soft-NMS, "Improving Object Detection With One Line of Code", ICCV 2017, arXiv 1704.04503 | lower neighbours' scores instead of deleting them: s_i ← s_i·exp(−IoU²/σ) | "also a greedy algorithm", not globally optimal |
| Hosang, Benenson, Schiele. "Learning non-maximum suppression", CVPR 2017, arXiv 1705.02950 | a network rescores boxes using pairwise box features | may need much data |
| Liu, Huang, Wang. "Adaptive NMS: Refining Pedestrian Detection in a Crowd", CVPR 2019, arXiv 1904.03629 | threshold rises with predicted crowd density: N_M = max(N_t, d_M) | keeps more false positives |
| Azadi, Feng, Darrell. "Learning Detection with Diverse Proposals", CVPR 2017, arXiv 1704.03533 | determinantal point process: P(Y) = det(L_Y)/det(L + I) | fixed similarity |
| Carion et al. DETR, "End-to-End Object Detection with Transformers", ECCV 2020, arXiv 2005.12872 | set prediction + Hungarian loss, no NMS | "lower performances on small objects", very long training |
| Wang et al. "YOLOv10: Real-Time End-to-End Object Detection", NeurIPS 2024, arXiv 2405.14458 | two heads (one-to-many + one-to-one), the one-to-one head used at test, no NMS | slightly lower accuracy for small models |
| Ge, Liu, Li, Yoshie, Sun. "OTA: Optimal Transport Assignment for Object Detection", CVPR 2021, arXiv 2103.14259 | assignment as optimal transport (Sinkhorn) | extra training time |

The Hosang paper's venue (CVPR 2017) and DETR's (ECCV 2020) are not printed on their arXiv pages. They are their known publication venues; cite the arXiv IDs if unsure.

**Meaning for us**
- The NMS problem has been attacked many times: point processes, learned NMS, and NMS-free set prediction.
- **A new NMS variant would not be a strong contribution.**
- Also, see `02_research_direction.md`: on our data, NMS is *not* what loses flowers.

---

## Part F. What everything above says, in one paragraph

From v1 to v8, YOLO improved by:
- better features: FPN, CSP, C2f;
- better box losses: IoU → GIoU → DIoU/CIoU → DFL;
- better training-time matching: one cell → best anchor → SimOTA/OT → task-aligned assigner;
- better data tricks: Mosaic and others.

Four things never changed:
1. **It is a per-image method.** A flower that is hidden or faint in the image cannot be recovered by any loss or threshold.
2. **Counts come from thresholding.** The number of objects is "boxes above a cut-off", which carries no uncertainty and no correction for missed objects.
3. **Its probabilities are not used as probabilities.** DFL and QFL predict distributions and qualities, but the output is reduced to hard boxes.
4. **NMS remains a heuristic.** Even the alternatives are trained around it, as in TOOD.

For our problem, items 1–3 are the real limits; see `02_research_direction.md`.

---

## How each part could be changed for our own model, the difficulty, and how to deal with it

| YOLO part | Change for flowers | Difficulty | How to deal with it |
|---|---|---|---|
| Grid + box output (A1–A3) | predict points (a heatmap peak), as in CenterNet/P2PNet | already published, so not a contribution | use as baseline / detector component only |
| Box loss CIoU + DFL (A7, A8) | point-distance loss | flowers vary a bit in size, and partly hidden ones look smaller | keep a 1-parameter size, or simply ignore size |
| Anchors / k-means (A2) | none needed (one size) | none | drop |
| Assigner (A6, A9) | one-to-one Hungarian on points (P2PNet) | fewer positives, so slower training | YOLOv10's dual heads: one-to-many for training, one-to-one for test |
| Imbalance (A11) | focal loss / prior π | sometimes hurts (YOLOv3) | test it with our fair protocol |
| Small objects (A1, A10) | add a stride-4 level, or use a larger input size (we tried 896: no gain) | GPU memory | Colab GPU is enough for 512–640 px inputs |
| Thresholded count (all) | **probabilistic count with uncertainty, using several views** | needs overlapping images and their geometry | **this is the proposed research; see `02_research_direction.md`** |
