# Research direction: what is needed for a strong, provable contribution

Written 13 Dec 2026.

Every paper named here was checked to exist: title, authors, venue and ID/DOI. The links are in `../papers/DOWNLOAD_LINKS.md`.

---

## 1. An honest look at my earlier suggestions

You are right that they are not strong enough.

| Earlier idea | Verdict after reading the papers |
|---|---|
| Predict flowers as points or density instead of boxes | **Already published.** CenterNet (2019) predicts heatmap peaks with no NMS, P2PNet (ICCV 2021) trains on points with one-to-one matching, and Lempitsky & Zisserman (2010) and DM-Count (2020) count with densities. Useful as a *baseline*, not as a contribution. |
| NMS merge distance d < s(1−t)/(1+t) | Correct, but a small lemma. Many papers already attack NMS: Soft-NMS, learned NMS, Adaptive-NMS, DPP, DETR, YOLOv10. |
| "Integral of a density gives an unbiased count" | Already used in Lempitsky (2010) and the Bayesian loss (2019). |

**More importantly, I tested the NMS idea on our own marked flowers, and it is not our problem.**

The script is `code/01_spacing_check.py`; the output is in `results/spacing_check.txt`. It covers 90 tiles and 308 marked flowers.

| Nearest other flower | Flowers |
|---|---|
| under 15 px | **0** |
| under 20 px | 8 (2.6%) |
| median distance | 130 px |

- NMS merges two of our 26 px boxes only when they are closer than 8.7 px. No real pair is that close.
- Stochastic geometry gives the same answer (Matérn type-II thinning, see section 7). At our flower density, NMS is expected to remove about **0.2 of the 308 flowers**.
- **18 of 308 flowers (5.8%) received no YOLO2 box at all**, even at confidence 0.05. Only 1 of those 18 has a close neighbour.

So our misses are not caused by duplicate removal. They come from flowers that the network **does not see in that image**: hidden under leaves, faint, partly closed, or in shadow. No threshold, loss function or NMS change can recover a flower that leaves no trace in the image. Our test-set numbers show the same split. On the 50 test tiles, 27 flowers were missed at the chosen cut-offs:
- **12 of them are still missed even at cut-off 0.1** (11 white, 1 pink);
- the other 15 are found only by lowering the cut-off, at the cost of 58 false flowers (34 white, 24 pink) instead of 27.

This is the real "big challenge", and it is not specific to us. Every single-image detector, YOLO included, counts only what is visible in one photo. It reports that number with no uncertainty and no correction for objects it never saw.

---

## 2. The proposed direction

**Count what the detector cannot see: a multi-view capture–recapture model on top of YOLO, with proofs.**

### The key fact we have not used yet

A mapping drone flight takes overlapping photos, usually 60–80% overlap. So **every flower is photographed several times**, from slightly different positions and angles, seconds apart.
- A flower hidden under a leaf in one photo can be visible in the next.
- Whether YOLO finds the same flower in photo 1, photo 2, photo 3… is a **capture history**, exactly like marking and re-catching animals in ecology.

### What already exists (verified), and what does not

| Already done | By whom | What it does NOT do |
|---|---|---|
| Multi-view cotton bloom counting | Xu, Li, Paterson, Jiang, Sun, Robertson (2018), *Aerial Images and Convolutional Neural Network for Cotton Bloom Detection*, Front. Plant Sci., doi 10.3389/fpls.2017.02235 | Uses the overlap only to **remove double counts**: 3-D positions from structure-from-motion, then clustering. Flowers missed in every view stay missed, and there is no uncertainty. |
| Multi-view fruit counting | Stein, Bargoti, Underwood (2016) Sensors 16(11):1915; Liu et al. (2019) IEEE RA-L 4(3), arXiv 1811.01417 | Same: tracking and de-duplication, no estimate of the unseen fruit. |
| Capture–recapture on drone images | Couturier et al. (2024) Sci. Rep. 14:3673, doi 10.1038/s41598-024-53961-w | Uses *repeated flights* and manual reading of nests. No automatic detector, false detections or proofs. |
| Spatial capture–recapture (SCR) theory | Borchers & Efford (2008) Biometrics 64(2):377–385; Huggins (1989) Biometrika (conditional likelihood) | Built for animal traps, not for images, detector scores or registration error. |
| Uncertain identity in SCR | Augustine et al. (2018) Ann. Appl. Stat. 12(1):67–95 | Camera traps with partial identity; no detector false positives. |
| False positives in occupancy models | Royle & Link (2006) Ecology 87(4):835–841 | Shows false positives make the likelihood hard to identify. A known difficulty we must face. |

**The gap, as far as my searches show:** I found no paper that:
1. treats the overlapping frames of one flight as recapture occasions,
2. uses an automatic detector's scores as data,
3. handles both false detections and uncertain matching of the same flower across photos, and
4. proves identifiability, consistency and error bounds.

The searches did not find such a paper. **This must be confirmed by a proper Google Scholar review before we claim novelty** (section 6, step R1).

**Why it is a strong publication target**
- It attacks a limit that all YOLO versions share: the single-image, thresholded count. It does not tweak one part.
- It is **compatible with YOLO**, as Prof. Kim asked. YOLO2 stays the per-photo detector, and our layer sits on top. The comparison with YOLO is direct and fair.
- It is **mathematics and statistics, not engineering**: a likelihood model, identifiability, asymptotics and bounds. That fits a mathematics and statistics PhD.
- It applies beyond cotton: fruit, wildlife from drones, crowds from multiple cameras.

---

## 3. The model, precisely (first version)

For each colour separately (white, pink):

- **Flowers.** Unknown points X = {x_1, …, x_N} on the ground of a plot A. N is the unknown count we want.
- **Photos.** k = 1…K. Each has a ground footprint F_k and a map π_k from ground to image. The map comes from GPS, altitude and camera angles, refined by image matching (OpenCV, already installed). Registration error: ε ~ N(0, σ_r² I).
- **Detection.** A flower x inside F_k is detected by YOLO in photo k with probability
  p_k(x) = logistic(β₀ + βᵀz_k(x) + u_x).
  - z_k(x) are known covariates: distance from the image centre (view angle), brightness, and so on.
  - u_x ~ N(0, σ_u²) is a per-flower effect. It models "this flower is partly hidden from every angle".
- **Location.** A detected flower appears at π_k(x) + noise.
- **False detections.** In photo k they form a Poisson process with rate μ_k per area.
- **Scores.** YOLO scores are marks: density f₁(s) for real flowers and f₀(s) for false ones. This replaces the hard cut-off.
- **Data.** For each photo, the list of (location, score) above a very low cut, e.g. 0.05.

**Estimation**
1. Project all detections to the ground.
2. Group them into candidate flowers, allowing for registration error.
3. Fit (β, σ_u, μ, f₀, f₁) with a conditional likelihood (Huggins-type).
4. Estimate N̂ = Σ_c w_c / (1 − Π_{k ∋ c} (1 − p̂_k(x_c))):
   - w_c is the posterior probability that candidate c is a real flower;
   - the denominator is the probability that a flower at c is seen at least once.
5. Variance: delta method plus a Poisson-binomial term. This gives a **confidence interval for the count**, which YOLO cannot give.

---

## 4. What we would prove: the mathematical core

These are targets. Each one needs careful work, and some may change as we go.

**T1. A single photo cannot identify the count.**
- With one view, N and the detection probability p enter the data only through their product, N·p (and more generally through the visible part).
- So no estimator from one image is unbiased for N for all p, unless p is known.
- Any thresholded YOLO count has bias E[N̂_τ] − N = −Σ_i (1 − p_i(τ)) + μ(τ)|F|.
- This is easy, but it states the limit precisely and motivates everything else.

**T2. Several photos can identify the count, with false detections present.**
- Give conditions under which K ≥ 2 views (or K ≥ 3, or score information) make (N, p, μ) identifiable, even though some detections are false and the matching is uncertain.
- This is the main theorem. It is not trivial: Royle & Link (2006) show that false positives can make likelihoods symmetric and non-identifiable.

**T3. Bound on matching errors.**
- If flowers are at least d_min apart and registration noise is σ_r, the chance of matching the wrong flowers across photos falls like exp(−c · d_min² / σ_r²).
- This also bounds the bias it causes in N̂.
- Our data gives d_min ≥ 15 px and a median of 130 px. So the theorem gives a checkable condition: "this method is safe on our field if σ_r is below …".

**T4. Large-sample behaviour and efficiency.**
- As the field area grows (increasing-domain asymptotics for point processes), N̂ is consistent and asymptotically normal, with an explicit variance.
- A Cramér–Rao bound shows how the variance falls with the number of views K and with detector quality.
- **Thresholding loses information:** using the score density (f₁/f₀) gives a strictly smaller asymptotic variance than any fixed cut-off. This is a precise statement about why YOLO's conf-threshold counting is wasteful.

**T5. What happens when a flower is hidden from every angle.**
- If hiding is correlated across views (a leaf covers the flower in all photos), capture–recapture estimates are biased low.
- Derive the bias formula in terms of the correlation, show N̂ is then a lower bound, and give the heterogeneity correction (the u_x effect).
- This is the main risk; see section 8. Stating it honestly makes the paper stronger.

Together, T2 + T3 + T4 are the core paper, and T1 and T5 frame it. The DM-Count paper (NeurIPS 2020), with its two generalisation theorems, is a good example of how much theory a strong paper of this kind carries.

---

## 5. The comparison Prof. Kim asked for (own algorithm against YOLO)

**Methods**
1. YOLO2, one photo, threshold count. This is our current best.
2. YOLO2 + overlap de-duplication: count each flower once across photos. This is the Xu et al. (2018) approach.
3. **Ours:** YOLO2 + multi-view capture–recapture, with count and 95% interval.

**Truth**
- Ground patches marked in **every** photo that covers them, about 20 patches × 3–5 photos each. YOLO2 can pre-mark them so you only correct.
- The union of your marks across all views gives the best available truth.
- A field count, if USDA has one for those dates, would be even better.

**Simulation study**
- Truth is known exactly, so every theorem can be checked numerically.
- Inputs: a simulated flower pattern with our measured spacing, our measured detection rates, and false detections.

**Scores**
- count error per patch;
- bias;
- whether the 95% intervals contain the truth about 95% of the time;
- the same one-to-one matching for locations.

---

## 6. What is required, step by step

| Step | What | Who | Needs |
|---|---|---|---|
| R1 | **DONE 14 Dec (web; Scholar pass still advised)**: still novel but narrower: detector scores in the likelihood (Wang, Ye, Borchers 2024) and drone-count correction (Corcoran et al. 2020) already exist; see `04_novelty_check.md`. Was: Literature check for novelty: Google Scholar searches "capture-recapture" + "object detection" + "UAV/drone"; "multi-view counting" + "detection probability"; "spatial capture-recapture" + "imagery" | me (you confirm) | nothing |
| R2 | **DONE 13 Dec: GO.** (`code/02_overlap_check.py` -> `results/overlap_check.txt`, `overlap_per_tile.csv`). Every one of the 89 marked tiles is also seen in 4-21 other photos of the same flight (median 9 surely, 12 probably). Every flight day has median 4-49 other photos per spot. Was: **Check overlap on the USDA drive (go/no-go).** For one flight day: how many photos cover the same spot, plus the EXIF (GPS, altitude, gimbal angles, time) | me | **you attach the Seagate drive** (read-only, nothing deleted or changed) |
| R3 | **DONE 13 Dec**: 77/89 tiles have ≥2 views, ground error 2–3 px (`results/register_summary.txt`). Was: Register neighbouring photos to the ground (GPS + OpenCV feature matching); measure σ_r | me | R2 |
| R4 | **DONE 14 Dec**: flowers matched along the camera-to-camera parallax line (shift k·b, k≈0.05); found in 85–93% of own tiles but only ~38% of other photos, falling with camera baseline (`results/yolo2_views/summary.txt`). Was: Run YOLO2 on all overlapping photos around our 90 marked tiles | me (Colab or Mac) | R2 |
| R5 | **READY 14 Dec**: tool + guide in `marking/` (17 tiles, 115 photos, YOLO2 pre-marks; selftest PASS). Was: Mark ~20 ground patches in every photo that covers them (YOLO2 pre-marks, you correct) | **you**, about 2–3 hours | R4 |
| R6 | **T1 proved + first simulation 14 Dec** (`05_theorem_T1.md`, `code/07_simulate.py`); **T2, T3 proved 14 Dec** (`theory/T2_T3_identifiability_and_matching.pdf`, checks `code/11_T2_check.py`, `10_T3_numbers.py`); full model without marks: `code/08_candidates.py`, `09_fit_model.py` (`results/full_model/counts.txt`: needs the R5 anchor; not yet better than YOLO2 per tile). Was: Simulation study + derive T1–T3 | me with you; check with Prof. Kim | none |
| R7 | Fit the model, compare methods 1–3 | me | R5 |
| R8 | T4, T5 proofs; write-up | you + me; Prof. Kim reviews | R6, R7 |

**Ask Prof. Kim or USDA**
- Is there any *field (ground) count* of flowers for our plots and dates?
- Are there flights on **consecutive days**? A cotton flower is white on the day it opens and turns pink within about 24 hours (Xu et al. 2018). So white flowers today should appear as pink flowers tomorrow at the same spots. That is a second, independent "recapture" between colours, and it could be a strong extension. Our current dates (19, 22, 25 Aug) are 3 days apart, so they cannot be used for this. The drive has 9.16.25 (multispectral camera only, raw/multi) and 9.17.25 (RGB): consecutive, but different cameras; 7.29/7.31 and 8.6/8.8 are 2 days apart.

---

## 7. Side result we keep, as a lemma or appendix

**NMS as stochastic thinning**
- Greedy NMS on score-ordered detections is a thinning of a point pattern: delete a point if a higher-scored kept point is within distance r.
- That is the Matérn hard-core construction (Matérn 1986, *Spatial Variation*, Lecture Notes in Statistics 36, Springer); the greedy "kept point" version is Matérn's type III.
- My searches found no paper that analyses detector NMS this way.

**What follows**
- Combined with the box-to-distance formula r = s(1−t)/(1+t), it gives the expected fraction of real objects that NMS removes.
- For a Poisson pattern with density λ, type-II thinning keeps a fraction (1 − e^{−λπr²})/(λπr²), so it removes about λπr²/2 for small λπr².
- For our field: λ = 308 / (90 × 900 × 600 px²) and r = 8.7 px, so λπr² = 0.0015. That predicts about 0.2 flowers lost out of 308, which agrees with the data (0).
- This lemma explains *when* NMS matters (dense scenes) and *why* it does not for us.

---

## 8. Risks, stated honestly

1. **Correlated hiding.** A flower under a leaf may be hidden in all photos, so the count stays too low. This is handled by the per-flower effect u_x, by using views at different angles, and by T5 (reporting a lower bound when needed).
2. **Too little overlap** in the USDA flights. R2 decides this; if overlap is poor, the plan must change.
3. **Wind** moves plants between photos, which increases σ_r. We measure it in R3, and T3 tells us whether it is acceptable.
4. **False detections plus uncertain identity** can make the likelihood flat (Royle & Link 2006). Mitigation: use the score marks, and use K ≥ 3 views where possible.
5. **Novelty must be confirmed** (R1). If someone has done this exactly, we shift the contribution to the theory (T2–T5) or to the two-day white→pink model.

**This is not a quick win.** A realistic first result (simulation + T1–T3 + one field day) needs a few months, not weeks. It is the kind of contribution that can go to a statistics or applied-mathematics journal, rather than only a conference.
