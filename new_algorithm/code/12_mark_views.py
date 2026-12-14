#!/usr/bin/env python3
#===================================================
# 12_mark_views.py  -  step R5: YOU mark every flower in the OTHER photos of 17 unseen tiles (validation truth)
#
#   RUN:  .venv/bin/python new_algorithm/code/12_mark_views.py           (continues where you stopped)
#         .venv/bin/python new_algorithm/code/12_mark_views.py selftest  (my automatic test; marks nothing)
#
#   What you see:  LEFT  = one other photo of the tile, lined up with the tile (the photo to mark)
#                  RIGHT = the tile's own photo with YOUR earlier marks (for reference only)
#   On the LEFT, YOLO2's boxes are already marked (dashed circles). Grey + = ROUGHLY where your earlier marks should be (can be ~50 px off; mark what you SEE).
#   Correct them with the MOUSE (left panel only):
#       click on a circle      = remove it   (YOLO2 wrong, or not a flower)
#       LEFT click elsewhere   = add a WHITE flower        RIGHT click (two-finger / ctrl+click) = add a PINK flower
#       a wrong colour: click it away, then add it again with the right button
#   Keys:  n = save and go to the NEXT photo      x = save and stop (continue later by running again)
#   The zoom/pan buttons of the window work; switch them off again before clicking marks.
#   Count only flowers ON the plant, in the part of the photo that is not black.
#   Saved to new_algorithm/marking/labels/<tileset>/tile_XX/<photo>.csv  (x, y, class, source = yolo2 / you)
#   The list of photos to mark is new_algorithm/marking/plan.csv (made on the first run, never changed after).
#===================================================
import os, sys, csv
import numpy as np
import pandas as pd
import matplotlib
SELFTEST = len(sys.argv) > 1 and sys.argv[1] == "selftest"
if SELFTEST: matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backend_bases import MouseEvent, KeyEvent
import cv2

WORK = "/Users/mac/Documents/Cotton-PhD-Work"
NA = os.path.join(WORK, "new_algorithm", "results")
MK = os.path.join(WORK, "new_algorithm", "marking")
LAB = os.path.join(MK, "labels") if not SELFTEST else os.path.join(MK, "_selftest")
CUT = {"white": 0.4, "pink": 0.6}
COLOR = {"white": "yellow", "pink": "magenta"}
for k in list(plt.rcParams):
    if k.startswith("keymap."): plt.rcParams[k] = []

# ---- the plan: 17 unseen tiles with >= 3 other photos and >= 2 marked flowers; at most 8 other photos per tile
plan_f = os.path.join(MK, "plan.csv")
if not os.path.exists(plan_f):
    os.makedirs(MK, exist_ok=True)
    v = pd.read_csv(os.path.join(NA, "views.csv")); v = v[(v.status == "ok") & v.tileset.str.startswith("new")]
    rows = []
    for (ts, t), G in v.groupby(["tileset", "tile"]):
        tr = pd.read_csv(os.path.join(WORK, "results/test_set", ts, "tiles.csv")).set_index("tile").loc[t]
        name = "tile_%02d_%s" % (t, tr.image[:-4])
        nflow = len(pd.read_csv(os.path.join(WORK, "results/test_set", ts, "labels", name + ".csv")))
        if len(G) < 3 or nflow < 2: continue
        G = G.sort_values("centre_dist_m")
        pick = G if len(G) <= 8 else G.iloc[np.unique(np.linspace(0, len(G) - 1, 8).round().astype(int))]
        rows += [(ts, t, name, ph) for ph in pick.other_photo]
    pd.DataFrame(rows, columns=["tileset", "tile", "name", "photo"]).to_csv(plan_f, index=False)
plan = pd.read_csv(plan_f)
det = pd.read_csv(os.path.join(NA, "yolo2_views", "detections.csv"))
kst = pd.read_csv(os.path.join(NA, "yolo2_views", "kstar.csv")).set_index(["tileset", "tile", "photo"])
views = pd.read_csv(os.path.join(NA, "views.csv")).set_index(["tileset", "tile", "other_photo"])
W, H = 8192, 6144

def hint_shift(ts, t, ph, x0, y0):
    Ht = np.array(list(map(float, views.loc[(ts, t, ph)].H_tile_to_other.split()))).reshape(3, 3)
    c = np.linalg.inv(Ht) @ [W / 2, H / 2, 1]
    return kst.loc[(ts, t, ph)].k_used * (np.array([W / 2 - x0, H / 2 - y0]) - c[:2] / c[2])

def save(path, marks):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("x,y,class,source\n")
        for x, y, c, s in marks: fh.write("%.1f,%.1f,%s,%s\n" % (x, y, c, s))

def mark_one(row, n_done, n_all, events=None):
    ts, t, name, ph = row["tileset"], int(row["tile"]), row["name"], row["photo"]
    out = os.path.join(LAB, ts, "tile_%02d" % t, ph[:-4] + ".csv")
    d = os.path.join(NA, "views", ts, name)
    img = cv2.cvtColor(cv2.imread(os.path.join(d, ph)), cv2.COLOR_BGR2RGB)
    own = cv2.cvtColor(cv2.imread(os.path.join(d, "SELF_" + name.split("_", 2)[2] + ".JPG")), cv2.COLOR_BGR2RGB)
    tr = pd.read_csv(os.path.join(WORK, "results/test_set", ts, "tiles.csv")).set_index("tile").loc[t]
    hand = pd.read_csv(os.path.join(WORK, "results/test_set", ts, "labels", name + ".csv"))
    D = det[(det.tileset == ts) & (det.tile == t) & (det.photo == ph)]
    marks = [(r.x, r.y, r["class"], "yolo2") for _, r in D.iterrows() if r.conf >= CUT[r["class"]]]
    shift = hint_shift(ts, t, ph, int(tr.x0), int(tr.y0))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(20, 7.5), gridspec_kw={"width_ratios": [3, 2]})
    ax.imshow(img); ax.set_axis_off(); ax2.imshow(own); ax2.set_axis_off()
    for _, m in hand.iterrows():
        ax2.add_patch(plt.Circle((m.x, m.y), 15, fill=False, color=COLOR[m["class"]], lw=2))
        ax.plot(m.x + shift[0], m.y + shift[1], "+", color="0.85", ms=12, mew=1.5)
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    ax2.set_title("own photo (reference): your earlier marks", fontsize=11)
    state = {"saved": False, "stop": False}

    def redraw():
        for a in list(ax.patches): a.remove()
        for x, y, c, s in marks:
            ax.add_patch(plt.Circle((x, y), 15, fill=False, color=COLOR[c], lw=2, ls="--" if s == "yolo2" else "-"))
        nw = sum(m[2] == "white" for m in marks)
        ax.set_title("[%d/%d] %s tile %d  photo %s    white %d  pink %d\nclick circle=remove  LEFT=white  RIGHT=pink   n=next  x=stop"
                     % (n_done + 1, n_all, ts, t, ph, nw, len(marks) - nw), fontsize=11)
        fig.canvas.draw_idle()

    def on_click(ev):
        tb = getattr(fig.canvas, "toolbar", None)
        if ev.inaxes != ax or ev.xdata is None or (tb is not None and tb.mode): return
        for i, (x, y, c, s) in enumerate(marks):
            if (x - ev.xdata) ** 2 + (y - ev.ydata) ** 2 < 15 ** 2: marks.pop(i); redraw(); return
        if ev.button == 1 and ev.key != "control": marks.append((ev.xdata, ev.ydata, "white", "you"))
        elif ev.button == 3 or ev.key == "control": marks.append((ev.xdata, ev.ydata, "pink", "you"))
        redraw()

    def on_key(ev):
        if ev.key in ("n", "x"):
            save(out, marks); state["saved"] = True; state["stop"] = ev.key == "x"; plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw(); plt.tight_layout()
    if events is None: plt.show()
    else:                                                    # selftest: replay fake mouse / key events
        fig.canvas.draw()
        for e in events:
            if e[0] == "click":
                px, py = ax.transData.transform((e[1], e[2]))
                fig.canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", fig.canvas, px, py, button=e[3]))
            else:
                fig.canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", fig.canvas, e[1]))
    return state, marks, out

if SELFTEST:
    row = plan.iloc[0]
    D = det[(det.tileset == row.tileset) & (det.tile == row.tile) & (det.photo == row.photo)]
    pre = [r for _, r in D.iterrows() if r.conf >= CUT[r["class"]]]
    ev = []
    if pre: ev.append(("click", pre[0].x, pre[0].y, 1))                       # remove a YOLO2 mark
    ev += [("click", 100.0, 100.0, 1), ("click", 300.0, 200.0, 3), ("key", "n")]  # add white, add pink, save
    state, marks, out = mark_one(row, 0, len(plan), events=ev)
    got = pd.read_csv(out)
    ok = state["saved"] and len(got) == len(pre) - (1 if pre else 0) + 2 and (got.source == "you").sum() == 2 \
         and set(got[got.source == "you"]["class"]) == {"white", "pink"}
    print("plan: %d photos of %d tiles  |  selftest: YOLO2 pre-marks %d, after remove 1 + add white + add pink -> saved %d rows (%s)  %s"
          % (len(plan), plan.groupby(["tileset", "tile"]).ngroups, len(pre), len(got), ", ".join(got["class"] + "/" + got.source), "PASS" if ok else "FAIL"))
    import shutil; shutil.rmtree(LAB)
    sys.exit(0 if ok else 1)

done = 0
for i, row in plan.iterrows():
    out = os.path.join(LAB, row.tileset, "tile_%02d" % int(row.tile), row.photo[:-4] + ".csv")
    if os.path.exists(out): done += 1; continue
    state, marks, _ = mark_one(row, i, len(plan))
    if not state["saved"]:
        print("window closed without pressing n -> this photo was NOT saved (it will be shown again)"); break
    done += 1
    print("%s tile %s %s: %d white, %d pink" % (row.tileset, row.tile, row.photo, sum(m[2] == "white" for m in marks), sum(m[2] == "pink" for m in marks)))
    if state["stop"]: break
print("%d of %d photos marked" % (done, len(plan)))
