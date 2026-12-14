#!/usr/bin/env python3
#===================================================
# 07_simulate.py  -  step R6: simulation with KNOWN truth, set up from our real data
#
#   RUN:  /usr/bin/python3 new_algorithm/code/07_simulate.py
#
#   PART 1 - Theorem T1 (one photo cannot identify the count), shown numerically:
#     tiles with N_t ~ Poisson(lam) flowers, each found with probability p, plus false boxes ~ Poisson(mu).
#     Two different worlds with the same lam*p:  A (lam 6, p 0.80)  and  B (lam 8, p 0.60).
#     One photo per tile: the counts of A and B have the SAME distribution (KS test), so no method can tell 6 from 8.
#     Three photos per tile: the capture histories separate them (Huggins estimate recovers 6 and 8).
#   PART 2 - the estimators on a field like ours (500 repeats):
#     N = 158 flowers; every flower keeps the photo pattern of a REAL marked flower (its own tile + the camera
#     distances of its other photos, from results/yolo2_views/captures.csv);  p = logistic(a + b*baseline + u),
#     a, b = values fitted on our data (06), u ~ N(0, sigma_u) = flower-to-flower differences (hiding);
#     false boxes in the own photo ~ Poisson(0.17 N) (YOLO2 test: 27 false for 159 flowers).
#     Estimators:  1 YOLO2 count in one photo (true + false boxes)   2 seen in >= 1 photo (Xu 2018 style)
#                  3 capture-recapture (Huggins + Horvitz-Thompson, logistic in baseline), with 95% interval
#     Association is KNOWN here and false boxes in the other photos are left out (they are step 08/09's job).
#   Writes new_algorithm/results/simulation_T1.txt
#===================================================
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import ks_2samp

WORK = "/Users/mac/Documents/Cotton-PhD-Work"
rng = np.random.default_rng(1)
out = []
def say(s=""): print(s); out.append(s)
lg = lambda x: 1 / (1 + np.exp(-x))

def huggins(Y, Z, M):
    # Y, Z, M: flowers x photos (detected 0/1, baseline in 1000 px, 1 = photo exists). Only flowers seen >= 1 enter.
    s = (Y * M).sum(1) > 0; Y, Z, M = Y[s], Z[s], M[s]
    def nll(th):
        p = np.clip(lg(th[0] + th[1] * Z), 1e-9, 1 - 1e-9)
        ll = (M * (Y * np.log(p) + (1 - Y) * np.log(1 - p))).sum(1)
        P = 1 - np.prod(np.where(M > 0, 1 - p, 1.0), axis=1)
        return -(ll - np.log(np.clip(P, 1e-12, 1))).sum()
    th = minimize(nll, [0.0, 0.0], method="BFGS").x
    P = 1 - np.prod(np.where(M > 0, 1 - lg(th[0] + th[1] * Z), 1.0), axis=1)
    return float(np.sum(1 / P)), float(np.sqrt(np.sum((1 - P) / P ** 2))), th

# ---------------- PART 1: T1 ----------------
say("PART 1. Theorem T1: one photo cannot tell the count; several photos can")
T, K, mu = 2000, 3, 0.5
for name, lam, p in [("A", 6, 0.80), ("B", 8, 0.60)]:
    N = rng.poisson(lam, T)
    Y1 = rng.binomial(N, p) + rng.poisson(mu, T)                       # one photo: true found + false boxes
    globals()["one_" + name] = Y1
    # three photos of the same flowers (no false boxes here: association known)
    rows = [rng.random((n, K)) < p for n in N]
    Y = np.vstack([r for r in rows if len(r)]).astype(float)
    Nh, se, th = huggins(Y, np.zeros_like(Y), np.ones_like(Y))
    say("  world %s: lam %d, p %.2f, lam*p %.1f | one-photo count mean %.2f var %.2f | 3 photos: N per tile estimated %.2f (true %.2f)"
        % (name, lam, p, lam * p, Y1.mean(), Y1.var(), Nh / T, N.mean()))
say("  one-photo counts A vs B: KS test p-value %.2f  (same distribution -> cannot be told apart)" % ks_2samp(one_A, one_B).pvalue)

# ---------------- PART 2: estimators on a field like ours ----------------
c = pd.read_csv(os.path.join(WORK, "new_algorithm/results/yolo2_views/captures.csv"))
c = c[(c.status != "out") & c.tileset.str.startswith("new")].copy()
c["fid"] = c.tileset + "_" + c.tile.astype(str) + "_" + c.flower.astype(str)
pat = [G.sort_values("photo", key=lambda s: s != "SELF").baseline_px.values / 1000.0 for _, G in c.groupby("fid")]
Kmax = max(len(z) for z in pat)
Zall = np.zeros((len(pat), Kmax)); Mall = np.zeros((len(pat), Kmax))
for i, z in enumerate(pat): Zall[i, :len(z)] = z; Mall[i, :len(z)] = 1          # column 0 = own photo (baseline 0)
a, b, N, REP = 0.98, -0.69, 158, 500
say("")
say("PART 2. Field like ours: N = %d, p = logistic(%.2f %+.2f*baseline + u), real photo patterns, %d repeats" % (N, a, b, REP))
for su in [0.0, 1.0]:
    R = []
    for r in range(REP):
        idx = rng.integers(0, len(pat), N); Z, M = Zall[idx], Mall[idx]
        u = rng.normal(0, su, N)[:, None]
        Y = ((rng.random(Z.shape) < lg(a + b * Z + u)) * M).astype(float)
        one = Y[:, 0].sum() + rng.poisson(0.17 * N)
        seen = ((Y * M).sum(1) > 0).sum()
        Nh, se, _ = huggins(Y, Z, M)
        R.append((one, seen, Nh, abs(Nh - N) <= 1.96 * se))
    R = np.array(R, float)
    say("  flower-to-flower spread sigma_u = %.1f%s" % (su, "  (some flowers hard to see from every angle)" if su else ""))
    for j, nm in enumerate(["1 YOLO2 one photo (true+false)", "2 seen in >=1 photo (Xu)", "3 capture-recapture (ours)"]):
        say("    %-32s mean %6.1f  bias %+6.1f%%  RMSE %5.1f" % (nm, R[:, j].mean(), 100 * (R[:, j].mean() - N) / N, np.sqrt(((R[:, j] - N) ** 2).mean())))
    say("    95%% interval of ours contains the truth in %.0f%% of repeats" % (100 * R[:, 3].mean()))
say("")
say("Reading: with equal flowers, ours is unbiased with honest intervals. With hidden-from-everywhere flowers (sigma_u 1),")
say("ours is still far better than 1 and 2 but slightly low and the interval too narrow -> the u_x term and theorem T5 are needed.")
say("Coverage 92% (not 95%) at sigma_u 0: the interval leaves out the uncertainty in a, b (delta method still to add).")
say("Caution: logistic(0.98) = 0.73 for the own photo, but YOLO2 really finds 85% there, so estimator 1 is more")
say("pessimistic here than in reality (on the test tiles its 27 misses and 27 false boxes happened to cancel).")
open(os.path.join(WORK, "new_algorithm/results/simulation_T1.txt"), "w").write("\n".join(out) + "\n")
