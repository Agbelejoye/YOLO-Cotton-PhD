# Marking for validation (step R5): what to do, and why

## Why this marking is needed

Your earlier marks cover only each tile's **own** photo. For the new method we need the truth in the **other** photos too, for three reasons:

1. **Real truth.** A flower hidden in the own photo but visible in another one is now counted. So far it was missing from the truth.
2. **The anchor.** Theorem T2(c) and our test show that the model can only tell "hard-to-see real flower" from "false box" if it is shown some checked examples. Your corrections are those examples.
   - Using your old marks as a stand-in, the count on unseen tiles went from 128 (no anchor) to 154 (anchor), against 158 true.
3. **A fair test.** The model is fitted with your labels from some tiles and tested on the others, as we did for YOLO2.

## What you mark

- **17 unseen tiles** (19 Aug: 9, 22 Aug: 3, 25 Aug: 5), each with at least 3 other photos and 2 flowers.
- **115 photos in all**, at most 8 per tile, from near and far camera positions. The list is in `plan.csv`.
- **Time:** about 1 minute per photo, so 2 hours or a little more. You can stop at any time with **x** and continue later.

## How

```bash
cd /Users/mac/Documents/Cotton-PhD-Work && .venv/bin/python new_algorithm/code/12_mark_views.py
```

`what_you_will_see.png` in this folder shows the window.

| You see | Meaning |
|---|---|
| Left panel | One other photo of the tile, lined up with the tile. **Mark this one.** |
| Right panel | The tile's own photo with your earlier marks, for reference only. |
| Dashed circle | A YOLO2 box, already marked for you. Yellow = white, magenta = pink. |
| Solid circle | A flower you added. |
| Grey + | Roughly where your earlier marks should be. It can be about 50 px off, so mark what you **see**. |

| Action | Does |
|---|---|
| Click on a circle | Removes it: YOLO2 was wrong, or it is not a flower |
| Left click | Adds a **white** flower |
| Right click (two-finger, or ctrl+click) | Adds a **pink** flower |
| Wrong colour | Click it away, then add it again with the right button |
| **n** | Save, then the next photo |
| **x** | Save and stop; run the command again to continue |

The zoom and pan buttons work. Switch them off before clicking marks.

## Rules (the same as your first marking)

- Mark only flowers **on the plant**, open or closing, white or pink.
- Do not mark the black part, where the other photo has no picture.
- If a flower is cut by the edge, mark it if its centre is inside.
- If you are unsure whether something is a flower, leave it unmarked and continue. Consistency matters more than speed.
- **Expect to remove many YOLO2 circles.** In the other photos, YOLO2 puts about 2–3 false boxes per photo; that is part of what we measure.

## Where the result goes

- `labels/<tileset>/tile_XX/<photo>.csv`, with columns x, y, class and source (`yolo2` = kept from YOLO2, `you` = added).
- The next script, which I write once you have marked, uses these files to:
  1. fit the model with labels from some tiles and count the others;
  2. score all methods against the full truth.

## Checked before giving this to you

`12_mark_views.py selftest` opens a photo and replays clicks: remove one YOLO2 mark, add a white, add a pink, press n. The saved file was correct, and the test result was PASS.
