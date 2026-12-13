#!/usr/bin/env python3
#===================================================
# 06_annotate_points.py  (Mark every real flower in the test tiles: the ground truth)
#
#   RUN:  .venv/bin/python scripts/06_annotate_points.py 8.25.25
#
#   A window opens with one tile (shown 2x bigger). Mark flowers with the MOUSE:
#       LEFT click            = white flower
#       RIGHT click           = pink flower   (Mac trackpad: two-finger click, or ctrl+click)
#       click on a mark again = remove it
#   Keys:  n = save this tile, go to the NEXT one      x = save and stop (continue later)
#   (Matplotlib's own key shortcuts are switched off, so keys cannot move or close the window.)
#   The title always shows how many white / pink you have marked.
#   A tile is only saved when you press n (or x); a tile with NO flowers: just press n.
#   Count only flowers ON the plant.
#   Marks are saved to results/test_set/<date>/labels/<tile>.csv  (x, y, class)
#===================================================
import os, sys, glob
import cv2
import matplotlib
from matplotlib import pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PARS import *

for k in list(plt.rcParams):                       # switch off ALL default key shortcuts
    if k.startswith("keymap."):
        plt.rcParams[k] = []

date = sys.argv[1] if len(sys.argv) > 1 else "8.25.25"
folder = os.path.join(RESULTS, "test_set", date)
lab_dir = os.path.join(folder, "labels"); os.makedirs(lab_dir, exist_ok=True)
tiles = sorted(glob.glob(os.path.join(folder, "tile_*.png")))
COLOR = {"white": "yellow", "pink": "magenta"}

def save(path, marks):
    with open(path, "w") as fh:
        fh.write("x,y,class\n")
        for x, y, c in marks:
            fh.write("%.1f,%.1f,%s\n" % (x, y, c))

stop = False
for t in tiles:
    lab = os.path.join(lab_dir, os.path.basename(t)[:-4] + ".csv")
    if os.path.exists(lab):
        continue                                   # already done
    img = cv2.cvtColor(cv2.imread(t), cv2.COLOR_BGR2RGB)
    marks = []; state = {"saved": False}
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.imshow(img, interpolation="nearest"); ax.set_axis_off()

    def redraw():
        for a in list(ax.patches):
            a.remove()
        for x, y, c in marks:
            ax.add_patch(plt.Circle((x, y), 15, fill=False, color=COLOR[c], lw=2))
        nw = sum(1 for m in marks if m[2] == "white")
        ax.set_title("%s    white %d   pink %d     LEFT=white  RIGHT=pink  click mark=remove   n=next  x=stop"
                     % (os.path.basename(t), nw, len(marks) - nw), fontsize=12)
        fig.canvas.draw_idle()

    def on_click(ev):
        if ev.inaxes != ax or ev.xdata is None or fig.canvas.toolbar.mode:   # ignore clicks while zoom/pan is on
            return
        for i, (x, y, c) in enumerate(marks):      # clicking an existing mark removes it
            if (x - ev.xdata) ** 2 + (y - ev.ydata) ** 2 < 15 ** 2:
                marks.pop(i); redraw(); return
        if ev.button == 1:
            marks.append((ev.xdata, ev.ydata, "white"))
        elif ev.button == 3 or (ev.button == 1 and ev.key == "control"):
            marks.append((ev.xdata, ev.ydata, "pink"))
        redraw()

    def on_key(ev):
        global stop
        if ev.key in ("n", "x"):
            save(lab, marks); state["saved"] = True
            stop = ev.key == "x"
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw(); plt.tight_layout(); plt.show()
    if not state["saved"]:
        print("%s: window closed without pressing n -> NOT saved (will be shown again)" % os.path.basename(t))
        break
    print("%s: %d white, %d pink" % (os.path.basename(t), sum(m[2] == "white" for m in marks), sum(m[2] == "pink" for m in marks)))
    if stop:
        break
print("%d of %d tiles labelled for %s" % (len(glob.glob(os.path.join(lab_dir, "*.csv"))), len(tiles), date))
