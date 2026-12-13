# 45_yolo2_colab.py  -> written into the Colab notebook 45_yolo2_colab.ipynb (one notebook cell per cell marker below)
# YOLO for BOTH white and pink flowers, fine-tuned from the published Dryad YOLOv8m (white-only) weights.
# Fair design (as every other method): every choice is made on the 40 OLD tiles only
#   (train on 22 Aug old tiles -> score 25 Aug old tiles, and the reverse), then frozen,
#   then ONE final model is trained on all 40 old tiles and run ONCE on the 50 test images.
#   The test marks are NOT here: the test tiles are scored on the Mac (46_yolo2_score.py).
# Choices tried: training data {hand-marked tiles only, + machine-labelled extra crops} x image size {512, 896},
#   and the confidence cut-off for white and for pink separately.
#   Score used to choose: mean of white F1 and pink F1 (pink weighs as much as white), averaged over the two directions.
# %%
from google.colab import drive
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/cotton_yolo2'
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'ultralytics==8.4.189'], check=False)
import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - set Runtime > Change runtime type > T4 GPU')
# %%
import os, glob, json, csv, shutil, zipfile, time
import numpy as np
from scipy.optimize import linear_sum_assignment
W = '/content/w'
if not os.path.exists(W + '/data'):
    os.makedirs(W, exist_ok=True)
    with open('/content/pack.tar', 'wb') as out:                       # the package came in 9 MB pieces (Drive upload limit)
        for part in sorted(glob.glob(ROOT + '/pack.part*')):
            out.write(open(part, 'rb').read())
    import tarfile, hashlib
    print('package sha256', hashlib.sha256(open('/content/pack.tar', 'rb').read()).hexdigest())
    tarfile.open('/content/pack.tar').extractall(W)
print({d: len(os.listdir(W + '/data/' + d + '/images')) for d in ('hand', 'extra', 'test')})
OUT = ROOT + '/results'; os.makedirs(OUT, exist_ok=True)
TW, TH, MATCH = 900, 600, 30
EPOCHS = 60
VARIANTS = [('hand', 512), ('hand', 896), ('hand+extra', 512), ('hand+extra', 896)]
CUTS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]
HAND = sorted(glob.glob(W + '/data/hand/images/*.jpg'))
EXTRA = sorted(glob.glob(W + '/data/extra/images/*.jpg'))
DAY = {'22': [p for p in HAND if '/old8.22.25_' in p], '25': [p for p in HAND if '/old8.25.25_' in p]}
print('old tiles 22 Aug', len(DAY['22']), ' 25 Aug', len(DAY['25']), ' extra crops', len(EXTRA))

def marks(img):                                   # hand marks back as points (x, y, class)
    L = img.replace('/images/', '/labels/')[:-4] + '.txt'
    return [(float(a) * TW, float(b) * TH, 'white' if c == '0' else 'pink') for c, a, b, *_ in (l.split() for l in open(L) if l.strip())]

def hits(g, p):                                   # one-to-one matching within 30 px (as 08_evaluate.py)
    if not g or not p: return 0
    D = np.linalg.norm(np.array(g)[:, None] - np.array(p)[None], axis=2); r, c = linear_sum_assignment(D)
    return int((D[r, c] <= MATCH).sum())

def f1(tiles, preds, cw, cp):                     # pooled F1 for white, pink and any flower
    S = {k: [0, 0, 0] for k in ('white', 'pink', 'any')}
    for t in tiles:
        g = marks(t); p = [d for d in preds.get(os.path.basename(t), []) if d[3] >= (cw if d[2] == 'white' else cp)]
        for k in S:
            gg = [x[:2] for x in g if k == 'any' or x[2] == k]; pp = [x[:2] for x in p if k == 'any' or x[2] == k]
            S[k][0] += len(gg); S[k][1] += len(pp); S[k][2] += hits(gg, pp)
    return {k: (2 * h / (a + n) if a + n else 0.0) for k, (a, n, h) in S.items()}

def train(name, imgs, imgsz):
    from ultralytics import YOLO
    lst = W + '/' + name + '_train.txt'
    open(lst, 'w').write('\n'.join(imgs) + '\n')
    yml = W + '/' + name + '.yaml'
    open(yml, 'w').write('path: %s\ntrain: %s\nval: %s\nnames:\n  0: white\n  1: pink\n' % (W, lst, lst))
    m = YOLO(W + '/start_weights.pt')
    ep = EPOCHS if len(imgs) <= 400 else 30        # (set during the run, before any result: Colab's 2 CPUs make an epoch slow;
                                                   #  sets with the extra crops have 3x more images per epoch, so 30 epochs = more steps than 60 on hand tiles)
    m.train(data=yml, epochs=ep, imgsz=imgsz, batch=16, seed=0, deterministic=True, val=False, plots=False,
            flipud=0.5, fliplr=0.5, project=W + '/runs', name=name, exist_ok=True, workers=2, verbose=False)
    return YOLO(W + '/runs/' + name + '/weights/last.pt')

def predict(model, imgs, imgsz):                  # every box down to conf 0.05, one class per spot (class-agnostic NMS)
    P = {}
    for i in range(0, len(imgs), 16):
        for r in model.predict(imgs[i:i + 16], imgsz=imgsz, conf=0.05, iou=0.5, agnostic_nms=True, max_det=300, verbose=False):
            P[os.path.basename(r.path)] = [((x1 + x2) / 2, (y1 + y2) / 2, 'white' if int(c) == 0 else 'pink', float(q))
                                           for (x1, y1, x2, y2), c, q in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    return P

def hand_list(tiles):                             # hand tiles repeated 8x so each epoch has enough steps
    return tiles * 8
# %%
# ---- STEP 1: choose on the old tiles only (train one old day, score the other, both ways) ----
rows, OOF = [], {}
t0 = time.time()
for data, sz in VARIANTS:
    preds = {}
    for tr, te in (('22', '25'), ('25', '22')):
        imgs = hand_list(DAY[tr]) + (EXTRA if data == 'hand+extra' else [])
        name = 'fold%s_%s_%d' % (tr, data.replace('+', '_'), sz)
        if not os.path.exists(OUT + '/' + name + '.json'):
            P = predict(train(name, imgs, sz), DAY[te], sz)
            json.dump(P, open(OUT + '/' + name + '.json', 'w'))
        preds[te] = json.load(open(OUT + '/' + name + '.json'))
        print(name, 'done  (%.0f min)' % ((time.time() - t0) / 60), flush=True)
    OOF[(data, sz)] = preds
    for cw in CUTS:
        for cp in CUTS:
            a = f1(DAY['25'], preds['25'], cw, cp); b = f1(DAY['22'], preds['22'], cw, cp)
            rows.append(dict(data=data, imgsz=sz, cut_white=cw, cut_pink=cp,
                             F1w_25=a['white'], F1p_25=a['pink'], F1all_25=a['any'], F1w_22=b['white'], F1p_22=b['pink'], F1all_22=b['any'],
                             score=float(np.mean([a['white'], a['pink'], b['white'], b['pink']]))))
best = max(rows, key=lambda r: r['score'])        # max() keeps the first of equal values
with open(OUT + '/choose_all.csv', 'w') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
FROZEN = dict(data=best['data'], imgsz=best['imgsz'], cut_white=best['cut_white'], cut_pink=best['cut_pink'], old_tile_score=round(best['score'], 3),
              note='Chosen on the OLD 40 tiles only (train one day, score the other), before the test images were used.')
json.dump(FROZEN, open(OUT + '/YOLO2_FROZEN.json', 'w'), indent=1)
print('CHOSEN:', FROZEN)
for data, sz in VARIANTS:
    b = max([r for r in rows if r['data'] == data and r['imgsz'] == sz], key=lambda r: r['score'])
    print('%-11s %4d  best cuts w %.2f p %.2f | 25 Aug: white %.3f pink %.3f all %.3f | 22 Aug: white %.3f pink %.3f all %.3f | score %.3f'
          % (data, sz, b['cut_white'], b['cut_pink'], b['F1w_25'], b['F1p_25'], b['F1all_25'], b['F1w_22'], b['F1p_22'], b['F1all_22'], b['score']))
# %%
# ---- STEP 2: ONE final model with the frozen choice, trained on all 40 old tiles, run once on the test images ----
F = json.load(open(OUT + '/YOLO2_FROZEN.json'))
imgs = hand_list(DAY['22'] + DAY['25']) + (EXTRA if F['data'] == 'hand+extra' else [])
final = train('final', imgs, F['imgsz'])
TEST = sorted(glob.glob(W + '/data/test/images/*.jpg'))
P = predict(final, TEST, F['imgsz'])
with open(OUT + '/test_preds.csv', 'w') as fh:
    fh.write('image,x,y,class,conf\n')
    for k, L in sorted(P.items()):
        for x, y, c, q in L: fh.write('%s,%.1f,%.1f,%s,%.4f\n' % (k, x, y, c, q))
with open(OUT + '/oof_preds_chosen.csv', 'w') as fh:            # out-of-fold predictions on the old tiles (for choosing combinations on the Mac)
    fh.write('image,x,y,class,conf\n')
    for d in ('22', '25'):
        for k, L in sorted(json.load(open(OUT + '/fold%s_%s_%d.json' % ('25' if d == '22' else '22', F['data'].replace('+', '_'), F['imgsz']))).items()):
            for x, y, c, q in L: fh.write('%s,%.1f,%.1f,%s,%.4f\n' % (k, x, y, c, q))
shutil.copy(W + '/runs/final/weights/last.pt', OUT + '/yolo2_final.pt')
import time as _t
t1 = _t.time(); final.predict(TEST[:10], imgsz=F['imgsz'], conf=0.05, agnostic_nms=True, verbose=False); g = (_t.time() - t1) / 10
open(OUT + '/DONE.txt', 'w').write('finished; GPU seconds per 900x600 tile %.3f\n' % g)
print('ALL DONE - results in', OUT)
