> **Superseded 18 Dec 2026 by `../theory/theory.pdf`** (formal statements and proofs). Correction: below it says neither misses nor false boxes can be estimated from one photo. Only the number of misses is shown to be impossible; false boxes may be estimable if the scores separate them.

# Theorem T1: one photo cannot identify the count

Written 14 Dec 2026. The numerical check is `code/07_simulate.py`, with output in `results/simulation_T1.txt`.

## What T1 says, in plain words

From one photo you only ever see *found flowers + false boxes*.
- "Many flowers, hard to find" and "few flowers, easy to find" produce **exactly the same photos, statistically**.
- So no method that uses one photo can know which world it is in. This holds even with perfect knowledge of YOLO's scores and false-box rate.
- Only extra information can separate the two worlds: another photo of the same flowers, or a calibration against ground truth.

T1 is the image version of something ecologists know for single counts (Royle 2004). It is short, and **it is not the main result**. Its job is to show, as a precise statement, that *YOLO's count problem cannot be fixed inside one image*. That motivates everything else.

## Set-up

- Region A of the field (a plot), with area |A|.
- **Flowers:** the positions X form a Poisson point process on A with intensity λ(x). So N(A) ~ Poisson(Λ), with Λ = ∫_A λ.
  - This is the standard model for scattered objects, and it fits our data: flowers are never closer than 15 px, with a median gap of 130 px.
- **One photo** covers A. Each flower at x is found independently with probability p(x) ∈ (0, 1].
  - "Found" means YOLO puts a box on it (at any cut-off, or at a fixed one).
- **False boxes:** a Poisson process with intensity μ(x), independent of the flowers.
- **Marks:** each box carries a score and class s, with density f₁(s) for a real flower and f₀(s) for a false box.
- **Data:** D = the set of (location, mark) of all boxes in the photo.

## Theorem T1

(a) D is a Poisson process on A × S with intensity

  ρ(x, s) = λ(x) p(x) f₁(s) + μ(x) f₀(s).

So the law of D depends on (λ, p) **only through the product λ·p**.

(b) For any c > 1, the worlds (λ, p) and (cλ, p/c) give the same law of D, whenever p/c is a valid probability.

So no estimator T(D) of the count can be unbiased for both worlds, and no estimator can be consistent for Λ, even with infinitely many plots each photographed once. This holds even when f₀, f₁ and μ are known exactly.

**Proof.**
1. Keeping each point of a Poisson process independently with probability p(x) gives a Poisson process with intensity λ(x)p(x). This is the thinning (colouring) theorem; Kingman, *Poisson Processes*, Oxford 1993, ch. 5.
2. Attaching independent marks with density f₁ gives a Poisson process on A × S with intensity λ p f₁. This is the marking theorem, same reference.
3. The false boxes form an independent Poisson process with intensity μ f₀. The union (superposition) of independent Poisson processes is Poisson with the sum of the intensities. This gives ρ.
4. A Poisson process's law is fixed by its intensity, which proves (a).
5. For (b): λp = (cλ)(p/c), so ρ is the same and the law of D is the same.
6. Suppose T were unbiased in both worlds. Then E[T] = Λ in the first and E[T] = cΛ in the second. But the two expectations are taken under the same law, so they are equal, which gives Λ = cΛ: a contradiction.
7. Consistency fails for the same reason: with any number of plots each seen once, the two worlds give the same law for all the data, so T can converge to only one limit. ∎

## A version with a fixed number of flowers

Suppose the number of flowers N is fixed but unknown, p ∈ (0, 1] is unknown, and Y ~ Binomial(N, p) is the number found.

**Claim:** no function g(Y) satisfies E[g(Y)] = N for every N ≥ 1 and every p ∈ (0, 1].

**Proof.**
1. E_p[g(Y)] = Σ_y g(y) C(N, y) pʸ(1 − p)^{N−y} is a polynomial in p.
2. If it equals N for all p ∈ (0, 1], then letting p → 0 gives g(0) = N.
3. This must hold for N = 1 and for N = 2 at the same time, which is impossible. ∎

## What this means for the YOLO count

**Corollary (bias of a thresholded count).** Let C_τ be the number of boxes with score above τ. Then

  E[C_τ] − N = − Σᵢ (1 − p_i(τ)) + M_τ,

where:
- the first term is the **misses** (negative);
- M_τ = ∫_A μ_τ is the expected number of **false boxes** (positive).

- The two terms can cancel by chance. On our 50 test tiles, YOLO2 had 27 misses and 27 false boxes, giving a total of 159 for 159.
- But by T1 neither term can be estimated from one photo, so the cancellation cannot be checked or relied on in another field or on another day.

## The contrast: two photos do identify N (simplest case)

**Proposition.** Take K = 2 independent photos with the same p, known matching, and no false boxes. Among flowers seen at least once, the share seen in both is

  r = p² / (1 − (1 − p)²) = p / (2 − p),

which strictly increases in p. So p = 2r / (1 + r) is identified, and N̂ = n_seen / (1 − (1 − p̂)²).

This is the Lincoln–Petersen idea. Our estimator (Huggins conditional likelihood, p depending on camera distance) is the general form.

## What the simulation shows (`results/simulation_T1.txt`)

- **World A** (6 flowers per tile, p 0.8) and **world B** (8 flowers per tile, p 0.6) were each run on 2000 tiles.
  - **One photo:** both give a count mean of 5.32. A KS test gives p = 0.61, so the two cannot be told apart, as T1 says.
  - **Three photos:** the estimates are 5.98 and 8.08 flowers per tile (true 5.98 and 8.06). The proposition at work.
- **A field like ours:** 158 flowers, with real photo patterns and the detection model fitted on our data; 500 repeats.

| | YOLO2, one photo | Seen in ≥1 photo (Xu style) | Capture–recapture (ours) |
|---|---|---|---|
| All flowers equally visible: bias / RMSE | −10.1% / 17.6 | −7.0% / 11.4 | **+0.1% / 4.2**; 95% interval contains the truth 92% of the time |
| Some flowers hard to see from every angle (σ_u = 1) | −13.5% / 22.8 | −11.2% / 18.2 | **−4.8% / 9.1**; interval contains the truth only 46% of the time |

- The second row is the honest weak point.
  - When some flowers are hidden from *every* angle, the simple estimator is still best, but slightly low, and its interval is overconfident.
  - That is why the model needs the per-flower term u_x and theorem T5.
- The 92% coverage, instead of 95%, is because the interval does not yet include the uncertainty in the fitted a and b. The delta method fixes that.
