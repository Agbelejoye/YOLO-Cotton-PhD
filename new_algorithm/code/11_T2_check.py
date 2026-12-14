#!/usr/bin/env python3
#===================================================
# 11_T2_check.py  -  numerical check of theorem T2 (new_algorithm/theory/T2_T3_identifiability_and_matching.pdf)
#   RUN:  /usr/bin/python3 new_algorithm/code/11_T2_check.py
#   (a) K = 2, no scores: two different worlds with the same Poisson means -> same data, different counts
#   (b) K = 3 with false boxes: p_k = m_h' / (m_h + m_h'), Lambda = m_h / pi(h) from histories with >= 2 detections
#   (c) K = 2 with scores: f1 from candidates seen twice, R_k from inf g_k / f1 (anchor bin where f0 = 0)
#   Writes new_algorithm/results/T2_check.txt
#===================================================
import itertools, numpy as np
rng = np.random.default_rng(7); out = []
def say(s): print(s); out.append(s)
def histories(Lam, p, M, rep):
    K = len(p); H = list(itertools.product([0, 1], repeat=K))[1:]
    pi = {h: np.prod([pk if hk else 1 - pk for pk, hk in zip(p, h)]) for h in H}
    n = {h: rng.poisson(Lam * pi[h] + (M[h.index(1)] if sum(h) == 1 else 0), rep) for h in H}
    return n
# (a)
L1, p1, M1 = 150, (0.6, 0.5), (20, 20)
c = 1.2; L2 = c * L1; p2 = (p1[0] / np.sqrt(c), p1[1] / np.sqrt(c))
M2 = (L1 * p1[0] * (1 - p1[1]) + M1[0] - L2 * p2[0] * (1 - p2[1]), L1 * p1[1] * (1 - p1[0]) + M1[1] - L2 * p2[1] * (1 - p2[0]))
say("(a) K=2, no scores: world 1 Lambda %d p %s M %s  vs  world 2 Lambda %d p (%.3f, %.3f) M (%.1f, %.1f)" % (L1, p1, M1, L2, *p2, *M2))
for nm, L, p in [("1", L1, p1), ("2", L2, p2)]:
    say("    world %s means: m12 %.2f" % (nm, L * p[0] * p[1]))
say("    m_e1, m_e2 equal by construction -> identical data law, counts 150 vs 180 cannot be told apart")
# (b)
Lam, p, M = 150, (0.7, 0.5, 0.4), (30, 40, 40)
n = histories(Lam, p, M, 5000)
m = {h: v.astype(float) for h, v in n.items()}
ph = [m[(1, 1, 1)] / (m[(0, 1, 1)] + m[(1, 1, 1)]), m[(1, 1, 1)] / (m[(1, 0, 1)] + m[(1, 1, 1)]), m[(1, 1, 1)] / (m[(1, 1, 0)] + m[(1, 1, 1)])]
ok = (m[(0, 1, 1)] + m[(1, 1, 1)] > 0)
Lh = (m[(1, 1, 0)] + m[(1, 0, 1)] + m[(0, 1, 1)] + m[(1, 1, 1)]) / (1 - sum(np.prod([ph[k] if hk else 1 - ph[k] for k, hk in enumerate(h)], 0) for h in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)]))
say("(b) K=3 with false boxes (Lambda %d, p %s, false %s): per-run estimate median %.1f, mean of p-hat %s;"
    % (Lam, p, M, np.median(Lh), np.round([np.mean(x) for x in ph], 3)))
naive = sum(m[h] for h in m)
say("    naive 'every candidate' count: mean %.1f  (false boxes inflate it)" % naive.mean())
# (c)
Lam, p, M = 150, (0.6, 0.5), (40, 40)
f1 = np.array([0.05, 0.15, 0.3, 0.5]); f0 = np.array([0.6, 0.3, 0.1, 0.0])      # last score bin: no false boxes (anchor)
est = []
for r in range(3000):
    N = rng.poisson(Lam); Y = rng.random((N, 2)) < p
    both = Y.all(1); s1 = Y[:, 0] & ~Y[:, 1]; s2 = Y[:, 1] & ~Y[:, 0]
    sc = lambda k: np.bincount(rng.choice(4, k, p=f1), minlength=4)
    fb = lambda k: np.bincount(rng.choice(4, k, p=f0), minlength=4)
    m12 = both.sum(); g1 = sc(s1.sum()) + fb(rng.poisson(M[0])); g2 = sc(s2.sum()) + fb(rng.poisson(M[1]))
    f1h = sc(2 * m12) / max(2 * m12, 1)                          # marks of the doubles -> f1
    R1 = g1[3] / f1h[3] if f1h[3] > 0 else np.nan; R2 = g2[3] / f1h[3] if f1h[3] > 0 else np.nan
    if m12 == 0: continue
    q2 = m12 / (R1 + m12); q1 = m12 / (R2 + m12)                 # p2 = m12/(R1+m12), p1 = m12/(R2+m12)
    est.append(m12 / (q1 * q2))
say("(c) K=2 with scores (Lambda %d, p %s, false %s): estimate median %.1f, mean %.1f" % (Lam, p, M, np.median(est), np.nanmean(est)))
open("/Users/mac/Documents/Cotton-PhD-Work/new_algorithm/results/T2_check.txt", "w").write("\n".join(out) + "\n")
