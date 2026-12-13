#!/usr/bin/env python3
#===================================================
# 43_petti_wscount.py  (another journal's method on OUR tiles: Petti & Li 2022, Computers and Electronics in
#                       Agriculture 194:106734, "Weakly-supervised learning to automatically count cotton flowers
#                       from aerial imagery")
#
#   RUN:  .venv/bin/python scripts/43_petti_wscount.py speed    (time one training step)
#         .venv/bin/python scripts/43_petti_wscount.py train    (their drone data; checks on their own test sessions)
#         .venv/bin/python scripts/43_petti_wscount.py ours     (counts on our 90 marked tiles -> results/petti/)
#
#   Their code (github.com/UGA-BSAIL/aerial_flower_counting, branch feature/ws-count, TensorFlow 2.5) is rebuilt
#   here in PyTorch, layer by layer, with the settings of conf/categorical/model_training/parameters.yml:
#     input   : 432 x 576 patch (their 3456 x 4608 frames x 0.125), each patch standardised (mean 0, sd 1)
#     backbone: conv 64, conv 64, max-pool, dense blocks 8 / 16 / 24 / 16 layers (growth 12, bottleneck 4x),
#               transitions (BN, 1x1 conv to half the channels + ReLU, max-pool); a dense block passes on only
#               its LAST layer's output (as their DenseBlock.call)
#     neck    : BN-ReLU-conv(3 maps, 128 x 128 kernel, 'same'), twice, then 1x1 conv to 1 map (their
#               _bn_relu_conv(3, 128) = 3 filters of size 128). The kernel is larger than the 27 x 36 map, so only
#               its central (2H-1) x (2W-1) part can ever touch the map: we use exactly that part (same output).
#     heads   : PAC = "is there a flower?" = sigmoid(mean of the PAC map) at 3 scales (whole, 4 quarters, 16);
#               COUNT = mean of a count map, own neck per scale
#     losses  : focal(alpha 0.75, gamma 2) on PAC vs the patch's YES/NO label (the ONLY label: weak supervision)
#               + 0.4 x focal(PAC, sigmoid(8 count - 4)) per scale ("combined BCE")
#               + 0.004 x (sum of 4 sub-counts - parent count)^2 ("scale consistency")
#     training: SGD Nesterov, momentum 0.9, cosine restarts from 0.005, batch 8
#     counting: an image is cut into 432 x 576 patches (zero padding at the edge, as their 'SAME' extraction);
#               count = sum of the patch counts
#   Data: their Dryad drone sessions (YOLO boxes -> YES/NO per patch). Train = active_1-4, 6-9; their validation =
#   2016-08-26, active_5; their test = 2018-08-22, 2018-09-21. Tractor sessions (flower0x) left out (ground).
#   Our tiles are NEVER used for training. It counts flowers (no white / pink classes).
#   REDUCED BUDGET: they trained 35 epochs on a GPU; this Mac has no GPU, so training is capped (see TRAIN_MIN).
#===================================================
import os, sys, glob, time, csv, math
import numpy as np
import cv2
import torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import RESULTS, DRYAD

OUT = os.path.join(RESULTS, "petti"); os.makedirs(OUT, exist_ok=True)
PH, PW = 432, 576
TRAIN_S = ["active_%d" % i for i in (1, 2, 3, 4, 6, 7, 8, 9)]
VAL_S, TEST_S = ["2016-08-26", "active_5"], ["2018-08-22", "2018-09-21"]
TRAIN_MIN = float(os.environ.get("TRAIN_MIN", 240))      # training time cap, minutes
torch.set_num_threads(8)

#--- the network ---
def brc(cin, cout, k):                                   # BN - ReLU - conv ('same')
    return nn.Sequential(nn.BatchNorm2d(cin), nn.ReLU(), nn.Conv2d(cin, cout, k, padding=k // 2))

class Composite(nn.Module):                              # bottleneck 1x1 (4 x growth) then 3x3 (growth)
    def __init__(self, cin, g=12):
        super().__init__(); self.a = brc(cin, 4 * g, 1); self.b = brc(4 * g, g, 3)
    def forward(self, x):
        return self.b(self.a(x))

class DenseBlock(nn.Module):
    def __init__(self, cin, n, g=12):
        super().__init__(); self.L = nn.ModuleList([Composite(cin + i * g, g) for i in range(n)])
    def forward(self, x):
        feats = [x]
        for l in self.L:
            out = l(torch.cat(feats, 1)); feats.append(out)
        return out                                       # only the last layer's output (as their code)

class Transition(nn.Module):
    def __init__(self, cin):
        super().__init__(); self.bn = nn.BatchNorm2d(cin); self.c = nn.Conv2d(cin, cin // 2, 1)
    def forward(self, x):
        return Fn.max_pool2d(Fn.relu(self.c(self.bn(x))), 2)

class BigConv(nn.Module):                                # conv with a 128 x 128 kernel, 'same' padding
    def __init__(self, cin, cout, K=128):
        super().__init__(); self.bn = nn.BatchNorm2d(cin); self.K = K
        self.w = nn.Parameter(torch.randn(cout, cin, K, K) * math.sqrt(2.0 / (cin * K * K)) * 8); self.b = nn.Parameter(torch.zeros(cout))
    def forward(self, x):
        H, W = x.shape[2:]; c = self.K // 2                     # TF 'same' for even K: output pixel i sees input i-63 .. i+64
        w = self.w[:, :, max(c - (H - 1), 0):c + H, max(c - (W - 1), 0):c + W]   # the part that can touch the map
        top, left = min(H - 1, c), min(W - 1, c); bottom, right = w.shape[2] - 1 - top, w.shape[3] - 1 - left
        return Fn.conv2d(Fn.pad(Fn.relu(self.bn(x)), (left, right, top, bottom)), w, self.b)

def neck(cin):
    return nn.Sequential(BigConv(cin, 3), BigConv(3, 3), nn.Conv2d(3, 1, 1))

def quarters(x):                                          # their sub-patches: scale 0.5, stride 0.5, VALID
    H, W = x.shape[2] // 2, x.shape[3] // 2
    return torch.cat([x[:, :, i * H:(i + 1) * H, j * W:(j + 1) * W] for i in range(2) for j in range(2)], 0)

def regroup(t, n):                                        # quarters() stacks quarter-major: back to image-major order
    return t.view(4, n, *t.shape[1:]).transpose(0, 1).reshape(4 * n, *t.shape[1:])

class WSCount(nn.Module):
    def __init__(self, scales=3):
        super().__init__()
        self.stem = nn.Sequential(brc(3, 64, 3), brc(64, 64, 3), nn.MaxPool2d(2))
        self.body = nn.Sequential(DenseBlock(64, 8), Transition(12), DenseBlock(6, 16), Transition(12),
                                  DenseBlock(6, 24), Transition(12), DenseBlock(6, 16))
        self.pac_neck = neck(12); self.count_necks = nn.ModuleList([neck(12) for _ in range(scales)]); self.S = scales
    def forward(self, x):
        f = self.body(self.stem(x)); a = self.pac_neck(f); n = x.shape[0]
        pac, cnt = [], []
        for s in range(self.S):
            pac.append(torch.sigmoid(a.mean((1, 2, 3)))); cnt.append(self.count_necks[s](f).mean((1, 2, 3)))
            if s < self.S - 1:
                a, f = regroup(quarters(a), n), regroup(quarters(f), n); n *= 4
        return pac, cnt

def focal(y_true, y_pred, alpha=0.75, gamma=2.0):        # their FocalLoss (y_true > 0.5 = positive)
    pos = y_true > 0.5
    pt = torch.where(pos, y_pred, 1 - y_pred).clamp(min=1e-4)
    at = torch.where(pos, torch.full_like(pt, alpha), torch.full_like(pt, 1 - alpha))
    return at * -(1 - pt) ** gamma * torch.log(pt)

def losses(pac, cnt, label):
    l_pac = focal(label, pac[0]).mean()
    B = label.shape[0]; comb = 0; cons = 0; k = 1
    for p, c in zip(pac, cnt):
        comb = comb + focal(p, torch.sigmoid(c * 8 - 4)).view(B, k).mean(1); k *= 4   # PAC output is the target (only its YES/NO side is used)
    k = 1
    for big, small in zip(cnt, cnt[1:]):
        cons = cons + (big.view(B, k).sum(1) - small.view(B, 4 * k).sum(1)) ** 2; k *= 4
    return l_pac + 0.4 * comb.mean() + 0.004 * cons.mean(), l_pac

def standardise(P):                                       # tf.image.per_image_standardization
    P = P.astype(np.float32); m = P.mean((1, 2, 3), keepdims=True); s = np.maximum(P.std((1, 2, 3), keepdims=True), 1 / np.sqrt(P[0].size))
    return torch.tensor((P - m) / s).permute(0, 3, 1, 2)

#--- data: patches of their drone images with a YES/NO flower label (read from disk when needed) ---
def grid(bgr):                                            # non-overlapping 432 x 576 patches, zero padding ('SAME')
    H, W = bgr.shape[:2]; nh, nw = -(-H // PH), -(-W // PW)
    pad = np.zeros((nh * PH, nw * PW, 3), np.uint8); pad[:H, :W] = bgr[:, :, ::-1]
    return [(i * PH, j * PW, pad[i * PH:(i + 1) * PH, j * PW:(j + 1) * PW]) for i in range(nh) for j in range(nw)]

def images(s):
    return sorted(f for f in glob.glob(os.path.join(DRYAD, s, "images", "*")) if f.lower().endswith((".jpg", ".png")))

def boxes(im, W, H):                                      # flower centres in pixels
    lab = os.path.join(os.path.dirname(os.path.dirname(im)), "labels", os.path.splitext(os.path.basename(im))[0] + ".txt")
    return np.array([list(map(float, l.split()[1:3])) for l in open(lab) if l.strip()]).reshape(-1, 2) * [W, H] if os.path.exists(lab) else np.zeros((0, 2))

def index(sessions):                                      # (image, patch number, YES/NO, flowers in patch)
    out = []
    for s in sessions:
        for im in images(s):
            H, W = cv2.imread(im).shape[:2]; B = boxes(im, W, H); nh, nw = -(-H // PH), -(-W // PW)
            for i in range(nh):
                for j in range(nw):
                    k = int(((B[:, 0] >= j * PW) & (B[:, 0] < (j + 1) * PW) & (B[:, 1] >= i * PH) & (B[:, 1] < (i + 1) * PH)).sum())
                    out.append((im, i * nw + j, float(k > 0), k))
    return out

def load(items):
    cache = {}
    P = []
    for im, n, _, _ in items:
        if im not in cache:
            cache[im] = grid(cv2.imread(im))
        P.append(cache[im][n][2])
    return np.stack(P)

DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

def count_patches(model, P, bs=8):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(P), bs):
            out.append(model(standardise(P[i:i + bs]).to(DEV))[1][0].cpu().numpy())
    return np.concatenate(out)

def count_report(model, sessions):                        # per IMAGE: true flowers vs summed patch counts
    lines = []
    for s in sessions:
        T, Q, ok = [], [], []
        for im in images(s):
            bgr = cv2.imread(im); H, W = bgr.shape[:2]; B = boxes(im, W, H); G = grid(bgr)
            c = count_patches(model, np.stack([p for _, _, p in G]))
            k = [int(((B[:, 0] >= x0) & (B[:, 0] < x0 + PW) & (B[:, 1] >= y0) & (B[:, 1] < y0 + PH)).sum()) for y0, x0, _ in G]
            T.append(len(B)); Q.append(float(c.sum())); ok += [(a > 0.5) == (b > 0) for a, b in zip(c, k)]
        t, q = np.array(T), np.array(Q)
        r2 = np.corrcoef(t, q)[0, 1] ** 2 if t.std() > 0 and q.std() > 0 else float("nan")
        lines.append("%-11s %3d images: real %4d counted %7.1f  MAE %.2f  R2 %.3f   (patch YES/NO from count > 0.5: %.3f correct)"
                     % (s, len(t), t.sum(), q.sum(), np.abs(q - t).mean(), r2, np.mean(ok)))
    return lines

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "speed"
    if step == "speed":
        m = WSCount().to(DEV); opt = torch.optim.SGD(m.parameters(), lr=0.005, momentum=0.9, nesterov=True)
        x = torch.randn(8, 3, PH, PW).to(DEV); y = torch.tensor([1., 0, 1, 0, 1, 0, 0, 1]).to(DEV)
        print("device", DEV, " parameters: %.2f M" % (sum(p.numel() for p in m.parameters()) / 1e6))
        for i in range(3):
            t0 = time.time(); opt.zero_grad(); L, _ = losses(*m(x), y); L.backward(); opt.step(); print("train step (batch 8): %.1f s, loss %.3f" % (time.time() - t0, L.item()))
    elif step == "train":
        IDX = index(TRAIN_S)
        print("device %s: %d training patches, %d with flowers" % (DEV, len(IDX), sum(r[2] for r in IDX)), flush=True)
        m = WSCount().to(DEV); opt = torch.optim.SGD(m.parameters(), lr=0.005, momentum=0.9, nesterov=True)
        steps_per_epoch = len(IDX) // 8; t_start = time.time(); rng = np.random.default_rng(0); step_i = 0; ep = 0
        est = None; MAX_EP = 35                                              # their 35 epochs, or the time cap
        while ep < MAX_EP:
            m.train(); o = rng.permutation(len(IDX)); run = []
            for i in range(0, len(o) - 7, 8):
                b = [IDX[j] for j in o[i:i + 8]]
                # cosine schedule from 0.005 (their first period is 10270 steps; shortened to the steps we can afford)
                if est is None and step_i == 20:
                    est = min(int(TRAIN_MIN * 60 / ((time.time() - t_start) / 20)), 10270)
                period = est or 10 ** 9
                lr = 5e-6 + 0.5 * (0.005 - 5e-6) * (1 + math.cos(math.pi * (step_i % period) / period))
                for g in opt.param_groups:
                    g["lr"] = lr
                xb = load(b); fl = rng.integers(0, 2, 2)                    # flips (orientation means nothing from above)
                if fl[0]: xb = xb[:, ::-1]
                if fl[1]: xb = xb[:, :, ::-1]
                yb = torch.tensor([r[2] for r in b], dtype=torch.float32).to(DEV)
                opt.zero_grad(); L, lp = losses(*m(standardise(np.ascontiguousarray(xb)).to(DEV)), yb); L.backward(); opt.step()
                run.append(lp.item()); step_i += 1
                if step_i % 25 == 0:
                    print("epoch %d step %d  lr %.5f  PAC loss %.4f  (%.0f min)" % (ep, step_i, lr, np.mean(run[-25:]), (time.time() - t_start) / 60), flush=True)
                    torch.save(m.state_dict(), os.path.join(OUT, "wscount.pt"))
                if time.time() - t_start > TRAIN_MIN * 60:
                    break
            ep += 1
            torch.save(m.state_dict(), os.path.join(OUT, "wscount.pt"))
            if time.time() - t_start > TRAIN_MIN * 60:
                break
        lines = ["device %s, trained %.0f min, %d steps = %.2f epochs of %d patches (they trained 35 epochs)"
                 % (DEV, (time.time() - t_start) / 60, step_i, step_i / steps_per_epoch, len(IDX))]
        lines += count_report(m, VAL_S + TEST_S)
        open(os.path.join(OUT, "check.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
    else:
        m = WSCount(); m.load_state_dict(torch.load(os.path.join(OUT, "wscount.pt"), map_location="cpu")); m = m.to(DEV).eval()
        TS = os.path.join(RESULTS, "test_set")
        with open(os.path.join(OUT, "counts.csv"), "w") as fh:
            w = csv.writer(fh); w.writerow(["set", "tile", "real_any", "real_white", "real_pink", "counted", "seconds"])
            torch.set_num_threads(1)
            for s in ("new_8.19.25", "new_8.22.25", "new_8.25.25", "8.22.25", "8.25.25"):
                for lab in sorted(glob.glob(os.path.join(TS, s, "labels", "*.csv"))):
                    name = os.path.basename(lab)[:-4]; g = [r for r in csv.reader(open(lab)) if r and r[0] != "x"]
                    bgr = cv2.imread(os.path.join(TS, s, name + ".png"))
                    t0 = time.perf_counter(); P = np.stack([p for _, _, p in grid(bgr)]); c = float(count_patches(m, P).sum()); sec = time.perf_counter() - t0
                    w.writerow([s, name, len(g), sum(r[2] == "white" for r in g), sum(r[2] == "pink" for r in g), "%.2f" % c, "%.2f" % sec])
                print(s, "done", flush=True)
