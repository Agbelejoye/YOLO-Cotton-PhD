# R1. Novelty check

Done 14 Dec 2026.
- Web searches, eight queries.
- The closest papers were opened and their authors and venues checked. Abstracts were read, not full texts.
- A Google Scholar pass by you is still worth doing before submission, because Scholar indexes things the web search may miss.

## Verdict

**Still novel, but the claim must be narrower than in `02_research_direction.md`.**
- I found no paper that treats the overlapping photos of **one mapping flight** as capture occasions for an **automatic image detector**, with the matching done by **image geometry**, and estimates the objects missed in every photo, with theorems.
- Two pieces of our plan already exist in ecology, and we must cite them:
  - putting detector confidence scores into the likelihood;
  - correcting automated drone counts for misses and false boxes.

## The closest papers (all checked to exist)

| Paper | What it does | Overlap with us | What it does NOT do |
|---|---|---|---|
| **Wang, Ye, Borchers (2024)**, "Towards automated animal density estimation with acoustic spatial capture-recapture", *Biometrics* 80(3); arXiv 2308.12859 | Acoustic SCR. Machine-learning detector **confidence scores enter the likelihood** as a mixture of true and false, with species as a latent variable. Ignoring false positives gave about 17% bias. | **Our "score marks f₁/f₀" idea is theirs**, for sound | Sound, not images. Matching is by microphone arrays, not by image geometry or parallax. No identifiability theorems (simulation only, from the abstract). |
| **Petersma et al. (2023)**, "Accommodating false positives within acoustic spatial capture-recapture…", arXiv 2207.09343 (JABES 2024) | Bowhead whale calls. Drops detections heard by only one sensor and conditions on ≥2 sensors to remove false positives. | The false-positive problem; "seen by ≥2" as a protection | Sound; no detector scores; no images |
| **Corcoran, Denman, Hamilton (2020)**, "New technologies in the mix: Assessing N-mixture models for abundance estimation using automated detection data from drone surveys", *Ecology and Evolution*, doi 10.1002/ece3.6522 | Koalas, thermal drone, automated detector. A **modified Horvitz–Thompson estimator corrects for missed, false and duplicate detections**. N-mixture models did poorly. | **Closest in setting**: drone + automatic detector + count correction | They **avoided overlapping images** (flight lines spaced apart), so there is no recapture across photos. The correction is calibrated by regression against ground truth. No theorems. |
| **Brack et al. (2023)**, *Methods in Ecology and Evolution*, doi 10.1111/2041-210X.14054 | N-mixture models for repeated drone surveys (marsh deer), images read by people | Repeated drone counts with imperfect detection | People, not a detector; repeated surveys, not one flight's overlap |
| **Schulte, Surmann, Meine (2026)**, "Counting What Matters…", arXiv 2611.21076 (IEEE SSRR 2026) | YOLO on overlapping mapping photos, then **merging duplicate detections** (3-D positions + DINOv3 appearance) | Same data situation as ours | Only removes duplicates; no estimate of unseen objects; no uncertainty |
| Xu et al. (2018) cotton; Stein et al. (2016) mango; Liu et al. (2019) fruit; weecology "DoubleCounting" code | Remove duplicates across views | Same | Same gap |
| Stein et al. (2016) mango | Two views saw only 64% of the fruit; uses a calibrated ratio | Shows hidden fruit is a real problem | The ratio must be calibrated against harvest counts |
| **Royle (2004)**, "N-mixture models…", *Biometrics* 60(1):108–115 | Repeated counts → abundance with detection probability | The classic statement that a single count confounds N and p | Not images |

## What we can honestly claim

1. **Setting.** The repeated looks come from the overlap *within one flight*, read by an automatic detector, with **matching by image geometry**: ground homography plus the parallax line, k·b. None of the papers above does this.
2. **Theory for detectors.**
   - T2: identifiability with detector false boxes and uncertain matching.
   - T3: a matching-error bound that uses the parallax geometry.
   - T4: thresholding a detector's score loses information.

   The ecology papers give simulations; we give proofs.
3. **Joint colour.** White and pink as a latent class, with a confusion matrix across views. This parallels Wang et al.'s latent species, but for images.
4. **A field test** against YOLO and against duplicate removal (Xu / Schulte style).

**What we must not claim:** being the first to use detector scores in a capture–recapture likelihood (Wang et al. 2024), or the first to correct drone detector counts for misses and false boxes (Corcoran et al. 2020).
