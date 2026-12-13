> NOTE 13 Dec 2026: these were first ideas. After reading the papers, the point/density model and the NMS
> formula turned out to be already published or minor, and our own data shows NMS is not what loses flowers.
> The current direction is in 02_research_direction.md. Kept here for the record.

# Ideas for our own algorithm (first draft, 2026-12-03 — to be revised after the reading)

## What YOLO does, in one line
Split the image into a grid; every cell predicts P(object), P(class | object) and a box; train with a sum of
classification + box losses; remove duplicate boxes with non-maximum suppression (NMS).

## Parts that look weak or only heuristic for our flowers
1. Boxes. Our flowers are ~21 px and nearly all the same size; our marks are points. We had to INVENT 26 px boxes
   so YOLO could train. The box regression (CIoU + DFL losses) mostly learns a constant size.
2. NMS. Two boxes are merged if their overlap (IoU) passes a threshold t. For two equal squares of side s,
   shifted by d along one axis, IoU = (s - d) / (s + d), so they are merged when d < s (1 - t) / (1 + t).
   With s = 26 px and t = 0.5 this is about 8.7 px: two touching flowers closer than that become one.
   This can be written and proved exactly, and it links the threshold to the flower size.
3. Small objects. YOLOv1 says itself that it struggles with small objects in groups — exactly our case.
4. The count is never modelled: YOLO counts by thresholding and counting boxes; there is no estimate of
   uncertainty.

## Candidate: points instead of boxes (a spatial point-process model)
- Model each colour c (white, pink) as a spatial Poisson point process with intensity lambda_c(x) over the image.
- A small network (or our colour features + a small CNN) predicts lambda_c on the pixel grid.
- Training uses the marked POINTS directly (no invented boxes): maximise the point-process log-likelihood
  sum_i log lambda_c(x_i) - integral of lambda_c, or a heatmap loss with a Gaussian of the flower radius.
- Detection = local maxima of lambda_c at least r apart (r from the flower size) -> replaces NMS with a rule
  that has a clear meaning.
- Count = integral of lambda_c (expected count) with a variance -> counts with uncertainty, which connects
  directly to the overlapping-frame (capture-recapture) idea for whole-field counting.
- Keeps what we learned: the interpretable colour channels (LR probabilities) can be inputs, and the
  extra machine-labelled crops can be reused.

## What could be proved / shown
- The NMS merge distance above, and when it removes real neighbouring flowers.
- That for fixed-size objects box regression adds nothing beyond the centre (compare YOLO with and without it).
- That the integrated intensity is an unbiased count under the model, with a variance formula.

## Comparison
Same 40 old tiles for choices, same test tiles (and new tiles later), same 30 px one-to-one matching,
against YOLO2 (white + pink), RECOMMENDED and the others.
