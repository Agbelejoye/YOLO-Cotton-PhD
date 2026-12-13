#!/usr/bin/env python3
#===================================================
# 40_xu2018.py  (another journal's method on OUR images: Xu et al. 2018, Frontiers in Plant Science 8:2235,
#                "Aerial images and convolutional neural network for cotton bloom detection")
#
#   RUN:  .venv/bin/python scripts/40_xu2018.py check    (step 1: is it working? old tiles only)
#         .venv/bin/python scripts/40_xu2018.py test     (step 2: train on all 40 old tiles, run ONCE on the 50 new tiles)
#
#   Their method (no code or weights were published, so it is rebuilt from the paper):
#     1. CIELAB L channel, divided by its maximum; keep pixels with L >= 0.75 (bright objects)
#     2. remove objects smaller than 15 pixels
#     3. objects closer than one flower diameter (20 px in their images) are combined into one
#     4. a 36 x 36 patch around the centre of every object goes to a small CNN:
#        input, 2 convolution layers, 2 max-pooling layers, 2 fully connected layers -> bloom / non-bloom
#     5. trained 20 epochs, learning rate 0.01 divided by 10 every 10 epochs, batch 256, regularisation 0.01,
#        equal numbers of bloom and non-bloom patches
#   Their images: 15 m height, 2.2-3.2 mm per pixel, flower ~20 px. Ours: 10 m, ~2.3 mm, flower ~21 px,
#   so every size is used exactly as published.
#   NOT in the paper's text (only in its Figure 3), so chosen here: 5x5 convolutions with 32 and 64 filters,
#   2x2 pooling, 128 hidden units, ReLU, SGD momentum 0.9, flips/rotations of the bloom patches
#   (we have ~100 marked white flowers, they had ~9000).
#   Like the paper, it finds WHITE blooms only (bloom = a white mark; pink marks are non-bloom).
#   Training uses only the OLD 40 tiles (22 + 25 Aug). The 50 new tiles are never used for any choice.
#   TWO VERSIONS:
#     "published": L >= 0.75 exactly as the paper.
#     "adapted"  : L >= 0.90. Reason (found in step 1 on the OLD tiles): ~25% of our tiles is bright soil / sunlit leaf
#                  above 0.75, so the 20 px joining glues flowers into big patches (only 33 of 96 old white marks get a
#                  candidate). 0.90 is the threshold that reaches the most old white marks (80 / 96; tried 0.75-0.97).
#                  Everything else stays as published.
#   Writes results/xu2018/<version>/<set>/<tile>.csv (x,y,prob) and results/xu2018/check.txt, time.txt, pictures
#===================================================
import os, sys, glob, time, csv
import numpy as np
import cv2
import torch, torch.nn as nn
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import RESULTS, OLD_PROJECT

TS = os.path.join(RESULTS, "test_set")
OUT = os.path.join(RESULTS, "xu2018"); os.makedirs(OUT, exist_ok=True)
MIN_PX, DIAM, PATCH = 15, 20, 36                 # as published
VERSIONS = {"published": 0.75, "adapted": 0.90} # L threshold
LABEL_PX, MATCH_PX = 15, 30                       # a candidate is a bloom if a white mark is within 15 px; scoring as all other methods
torch.set_num_threads(1)                          # one core, like every other time we report

#--- step 1-3: candidate bright objects ---
def candidates(bgr, thr):
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    bright = (L / max(L.max(), 1) >= thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= MIN_PX]).astype(np.uint8)
    # objects whose gap is < 20 px share one component after growing each by 10 px
    grown = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DIAM + 1, DIAM + 1)))
    n, lab = cv2.connectedComponents(grown, connectivity=8)
    ys, xs = np.nonzero(keep)                          # centre of the bright pixels of each combined object (one pass)
    k = lab[ys, xs]; m = np.bincount(k, minlength=n)
    sx, sy = np.bincount(k, xs, n), np.bincount(k, ys, n)
    return [(float(sx[i] / m[i]), float(sy[i] / m[i])) for i in range(1, n) if m[i]]

def patches(bgr, pts):
    h = PATCH // 2
    pad = cv2.copyMakeBorder(bgr, h, h, h, h, cv2.BORDER_REFLECT)
    P = [pad[int(round(y)):int(round(y)) + PATCH, int(round(x)):int(round(x)) + PATCH] for x, y in pts]
    return np.float32(P)[..., ::-1].copy() / 255.0 if P else np.zeros((0, PATCH, PATCH, 3), np.float32)   # RGB, 0-1

#--- step 4: the 7-layer CNN ---
class XuCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Linear(64 * 9 * 9, 128), nn.ReLU(), nn.Linear(128, 2))
    def forward(self, x):
        return self.f(x)

def prob(model, P):
    if len(P) == 0:
        return np.zeros(0)
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(P).permute(0, 3, 1, 2)), 1)[:, 1].numpy()

#--- the marked tiles ---
def load_set(s):
    T = []
    for lab in sorted(glob.glob(os.path.join(TS, s, "labels", "*.csv"))):
        name = os.path.basename(lab)[:-4]
        g = [(float(r[0]), float(r[1]), r[2]) for r in csv.reader(open(lab)) if r and r[0] != "x"]
        T.append(dict(name=name, bgr=cv2.imread(os.path.join(TS, s, name + ".png")), gt=g))
    return T

def training_patches(T, thr):
    X, y = [], []
    for t in T:
        c = candidates(t["bgr"], thr); W = [q[:2] for q in t["gt"] if q[2] == "white"]
        for x0, y0 in c:
            y.append(int(any(np.hypot(x0 - a, y0 - b) <= LABEL_PX for a, b in W)))
        X.append(patches(t["bgr"], c))
    return np.concatenate(X), np.array(y)

def train(T, thr, seed=0):
    X, y = training_patches(T, thr)
    pos = X[y == 1]
    pos = np.concatenate([np.rot90(np.flip(pos, 2) if f else pos, k, (1, 2)) for f in (0, 1) for k in range(4)])  # 8 flips/rotations
    neg = X[y == 0]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = XuCNN()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, 10, 0.1)
    for ep in range(20):
        n = min(len(pos), len(neg))                         # equal numbers of bloom and non-bloom
        Xe = np.concatenate([pos[rng.choice(len(pos), n, False)], neg[rng.choice(len(neg), n, False)]])
        ye = np.r_[np.ones(n), np.zeros(n)].astype(np.int64)
        o = rng.permutation(len(ye))
        Xt = torch.tensor(Xe[o]).permute(0, 3, 1, 2); yt = torch.tensor(ye[o])
        for i in range(0, len(yt), 256):
            opt.zero_grad(); loss = nn.functional.cross_entropy(model(Xt[i:i + 256]), yt[i:i + 256]); loss.backward(); opt.step()
        sched.step()
    model.eval()
    return model, int((y == 1).sum()), int((y == 0).sum())

def detect(model, bgr, thr):
    c = candidates(bgr, thr); p = prob(model, patches(bgr, c))
    return [(x, y, q) for (x, y), q in zip(c, p)]

def score(T, D, thr=0.5):                                # white flowers, one-to-one within 30 px
    n = m = h = 0
    for t, d in zip(T, D):
        g = [q[:2] for q in t["gt"] if q[2] == "white"]; p = [q[:2] for q in d if q[2] >= thr]
        n += len(g); m += len(p)
        if g and p:
            M = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); r, c = linear_sum_assignment(M); h += int((M[r, c] <= MATCH_PX).sum())
    return n, m, h, h / max(n, 1), h / max(m, 1), 2 * h / max(n + m, 1)

def reach(T, thr):                                          # how many white / pink marks have ANY candidate within 30 px
    out = {}
    for cls in ("white", "pink"):
        n = k = 0
        for t in T:
            c = candidates(t["bgr"], thr)
            for a, b, q in t["gt"]:
                if q == cls:
                    n += 1; k += any(np.hypot(a - x, b - y) <= MATCH_PX for x, y in c)
        out[cls] = (k, n)
    return out

def ring(t, d, path, thr=0.5):
    im = t["bgr"].copy()
    for a, b, q in t["gt"]:
        cv2.circle(im, (int(a), int(b)), 4, (0, 255, 255) if q == "white" else (255, 0, 255), -1)        # marks: dots
    for x, y, p in d:
        cv2.circle(im, (int(x), int(y)), 18, (0, 255, 0) if p >= thr else (0, 0, 255), 2)               # green ring = bloom, red = rejected candidate
    cv2.imwrite(path, im)

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "check"
    OLD = {"8.22.25": load_set("8.22.25"), "8.25.25": load_set("8.25.25")}
    if step == "check":
        lines = ["Xu 2018 rebuilt -- CHECK on the OLD 40 tiles only (train on one day, score on the other)"]
        for ver, thr in VERSIONS.items():
            lines += ["", "=== %s (L >= %.2f) ===" % (ver, thr)]
            for s, T in OLD.items():
                r = reach(T, thr); nc = sum(len(candidates(t["bgr"], thr)) for t in T)
                lines.append("%s: %d candidates in %d tiles; a candidate within 30 px of %d/%d white marks and %d/%d pink marks"
                             % (s, nc, len(T), r["white"][0], r["white"][1], r["pink"][0], r["pink"][1]))
            for tr, te in (("8.22.25", "8.25.25"), ("8.25.25", "8.22.25")):
                F = []
                for seed in range(3):
                    model, npos, nneg = train(OLD[tr], thr, seed)
                    D = [detect(model, t["bgr"], thr) for t in OLD[te]]
                    n, m, h, R, P, F1 = score(OLD[te], D); F.append(F1)
                    lines.append("train %s (%d bloom / %d non-bloom patches) -> score %s, seed %d: white real %d found %d correct %d  R %.3f P %.3f F1 %.3f"
                                 % (tr, npos, nneg, te, seed, n, m, h, R, P, F1))
                    if seed == 0:
                        pd = os.path.join(OUT, "check_pictures", ver, "train_%s_on_%s" % (tr, te)); os.makedirs(pd, exist_ok=True)
                        for t, d in zip(OLD[te], D):
                            ring(t, d, os.path.join(pd, t["name"] + ".jpg"))
                lines.append("   mean F1 over 3 seeds %.3f (spread %.3f-%.3f)" % (np.mean(F), min(F), max(F)))
        open(os.path.join(OUT, "check.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
    else:
        lines = []
        for ver, thr in VERSIONS.items():
            model, npos, nneg = train(OLD["8.22.25"] + OLD["8.25.25"], thr, 0)
            torch.save(model.state_dict(), os.path.join(OUT, "xu_cnn_%s_old40.pt" % ver))
            print("%s: trained on all 40 old tiles: %d bloom / %d non-bloom patches" % (ver, npos, nneg))
            for s in ("new_8.19.25", "new_8.22.25", "new_8.25.25", "8.22.25", "8.25.25"):
                T = OLD.get(s) or load_set(s); d_out = os.path.join(OUT, ver, s); os.makedirs(d_out, exist_ok=True)
                for t in T:
                    with open(os.path.join(d_out, t["name"] + ".csv"), "w") as fh:
                        fh.write("x,y,prob\n")
                        for x, y, p in detect(model, t["bgr"], thr):
                            fh.write("%.1f,%.1f,%.4f\n" % (x, y, p))
                print("  ", s, len(T), "tiles written")
            # time on whole 8192 x 6144 images (one core), one per day
            for day, fn in (("day_08-19", "S1038807.JPG"), ("day_08-22", "S1039581.JPG"), ("day_08-25", "S1040917.JPG")):
                bgr = cv2.imread(os.path.join(OLD_PROJECT, "IMAGES/by_day", day, fn))
                t0 = time.perf_counter(); d = detect(model, bgr, thr); sec = time.perf_counter() - t0
                lines.append("%s,%s,%s,%d,%d,%.1f" % (ver, day, fn, len(d), sum(p >= 0.5 for *_, p in d), sec))
        open(os.path.join(OUT, "time.csv"), "w").write("version,day,image,candidates,blooms,seconds\n" + "\n".join(lines) + "\n"); print("\n".join(lines))
