// Builds results/report/Results_count_xu_petti_2026-11-23.docx
// Data: report_data.json (made from results/report/count_per_tile.csv + count_error.csv, test tiles only)
// RUN:  NODE_PATH=<folder with docx> node build_2026-11-23.js report_data.json out.docx
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
        AlignmentType, HeadingLevel, BorderStyle, LevelFormat, Footer, PageNumber, PageOrientation } = require("docx");
const D = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const OUTF = process.argv[3];
const get = (g, m, c) => D[g + "|" + m + "|" + c];

const REC = "RECOMMENDED: pink gate 0.8 + YOLO 0.25";
// [key in the results files, name in this report, what it is]
const GROUPS = [
  ["A. LR + YOLO-512 combined (whites from both, pinks from one classifier)", [
    [REC, "LR (pink gate 0.8) + YOLO-512 whites (conf 0.25)  [RECOMMENDED]",
     "LR pixel classifier, a pink kept only if P(pink) >= 0.8; plus YOLOv8m (512 px) white boxes with conf >= 0.25 that are more than 15 px from an LR flower."],
    ["NEW rules + YOLO (chosen)", "LR (pink gate 0.8) + YOLO-512 whites (conf 0.15)",
     "Same as above with YOLO conf >= 0.15 (the setting first chosen on the old tiles)."],
    ["Hybrid + NB pink (Tsum 0.8, secondary)", "LR + YOLO-512 whites, NB pinks",
     "Whites: LR (gate 0.6) + YOLO-512 (conf 0.25). Pinks: all replaced by Naive Bayes pinks (P(pink)+P(white) >= 0.8)."],
    ["Hybrid + SVM-LinearFast pink (Tw 0.4/Tp 0.6, secondary)", "LR + YOLO-512 whites, linear-SVM pinks",
     "Whites as above. Pinks from the linear SVM (P(white) >= 0.4 / P(pink) >= 0.6)."],
    ["Hybrid + QDA pink (Tsum 0.7)", "LR + YOLO-512 whites, QDA pinks",
     "Whites as above. Pinks from QDA (P(pink)+P(white) >= 0.7); the pink rule first chosen on the old tiles."],
    ["Hybrid + MLP pink (Tsum 0.8, secondary)", "LR + YOLO-512 whites, MLP pinks",
     "Whites as above. Pinks from the MLP neural network (sum >= 0.8)."],
    ["Hybrid + RF pink (Tsum 0.8, secondary)", "LR + YOLO-512 whites, RF pinks",
     "Whites as above. Pinks from the random forest (sum >= 0.8)."],
    ["Hybrid: ours + YOLO 512", "LR (gate 0.6) + YOLO-512 whites (conf 0.25)",
     "The earlier 'hybrid': LR with the 0.6 gate for both colours, plus YOLO-512 white boxes (conf 0.25, > 15 px away)."]]],
  ["B. LR alone (no YOLO)", [
    ["Ours (current) LR 0.6", "LR alone (gate 0.6), current pipeline",
     "Logistic regression on pixel colour, P(pink)+P(white) >= 0.6, then the clean-up stages."],
    ["NEW rules, ours only", "LR alone (pink gate 0.8)", "As above, a pink kept only if P(pink) >= 0.8."],
    ["Ours + QDA pink (Tsum 0.7)", "LR whites + QDA pinks", "Whites from LR (gate 0.6); pinks from QDA (sum >= 0.7)."]]],
  ["C. Other classifiers alone (same pipeline, classifier swapped, each tuned)", [
    ["RF tuned", "RF alone (tuned)", "Random forest, 50 trees; sum >= 0.8."],
    ["QDA tuned", "QDA alone (tuned)", "Quadratic discriminant, reg 0.5; P(white) >= 0.9 or P(pink) >= 0.6."],
    ["MLP tuned", "MLP alone (tuned)", "Neural network, 100 hidden units; 0.6 / 0.6."],
    ["NB tuned", "NB alone (tuned)", "Gaussian Naive Bayes; P(white) >= 0.9 or P(pink) >= 0.6."],
    ["SVM-LinearFast tuned", "Linear SVM alone (tuned)", "Linear SVM, C = 1; 0.6 / 0.6."],
    ["AdaBoost tuned", "AdaBoost alone (tuned)", "200 rounds, rate 0.1; sum >= 0.4."]]],
  ["D. YOLO alone (white flowers only)", [
    ["YOLO 512/0.10", "YOLOv8m alone, 512 px, conf 0.10", "Published Dryad weights, run at their training scale."],
    ["YOLO their exact 1376/0.5", "YOLOv8m alone, 1376 px, conf 0.5 (paper settings)", "Exactly as Adhikari et al. 2025 run it."]]],
  ["E. Xu et al. 2018 (bright spots + small CNN) and LR combined with it", [
    ["Xu 2018 published (white only)", "Xu 2018 as published (L >= 0.75)", "Paper method, trained on our old tiles."],
    ["Xu 2018 adapted (white only)", "Xu 2018 adapted (L >= 0.90)", "Brightness cut raised for our bright soil; trained on our old tiles."],
    ["Xu 2018 tuned (white only)", "Xu 2018 tuned (L >= 0.95, Dryad-trained)", "Fair tuning on the old tiles only (script 42); CNN trained on the Dryad drone flowers."],
    ["Ours + Xu (tuned) whites", "LR (gate 0.6) + Xu-tuned whites", "Like the earlier hybrid, Xu blooms instead of YOLO boxes."],
    ["Pink gate 0.8 + Xu (tuned)", "LR (pink gate 0.8) + Xu-tuned whites", "Like RECOMMENDED, Xu blooms instead of YOLO boxes."],
    ["Ours + Xu (adapted) whites", "LR (gate 0.6) + Xu-adapted whites", "As above with the adapted Xu."],
    ["Pink gate 0.8 + Xu (adapted)", "LR (pink gate 0.8) + Xu-adapted whites", "As above with the adapted Xu."]]]];
const NAME = {}; GROUPS.forEach(([, L]) => L.forEach(([k, n]) => NAME[k] = n));
const DAYS = [["All 3 days", "All three days combined (50 tiles)"], ["25 Aug", "25 August (15 tiles)"], ["22 Aug", "22 August (15 tiles)"],
              ["19 Aug", "19 August (20 tiles)"], ["22 + 25 Aug", "22 and 25 August together (30 tiles)"]];

// ---------- styling helpers ----------
const FONT = "Arial", HEAD = "1F4E79", GROUP = "D9E2F3", BEST = "C6EFCE", RECF = "FFF2CC";
const bd = { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" };
const borders = { top: bd, bottom: bd, left: bd, right: bd };
const t = (x, o = {}) => new TextRun({ text: x, font: FONT, size: 21, ...o });
const b = (x) => t(x, { bold: true });
const p = (parts, o = {}) => new Paragraph({ spacing: { after: 100 }, ...o, children: [].concat(parts).map(x => typeof x === "string" ? t(x) : x) });
const bullet = (parts) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 }, children: [].concat(parts).map(x => typeof x === "string" ? t(x) : x) });
const H1 = (x) => new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun(x)] });
const H1n = (x) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(x)] });
const H2 = (x) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(x)] });
function cell(text, w, o = {}) {
  return new TableCell({ width: { size: w, type: WidthType.DXA }, borders, columnSpan: o.span,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 30, bottom: 30, left: 60, right: 60 },
    children: [new Paragraph({ alignment: o.left ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(text), font: FONT, size: o.size || 16, bold: !!o.bold, color: o.color })] })] });
}
function table(widths, header, rows) {             // rows: {cells:[..], fill, group}
  const total = widths.reduce((a, c) => a + c, 0);
  const hr = new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], { fill: HEAD, color: "FFFFFF", bold: true })) });
  const body = rows.map(r => r.group
    ? new TableRow({ children: [cell(r.group, total, { span: widths.length, fill: GROUP, bold: true, left: true })] })
    : new TableRow({ children: r.cells.map((c, i) => cell(c, widths[i], { left: i === 0, fill: (r.best && r.best[i]) ? BEST : r.fill, bold: r.bold })) }));
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: [hr, ...body] });
}
const f3 = x => x == null ? "-" : Number(x).toFixed(3);
const f2 = x => x == null ? "-" : Number(x).toFixed(2);
const sg = x => (x >= 0 ? "+" : "") + Number(x).toFixed(3);
const pct = x => Math.round(100 * x) + "%";
const dash = (x, c) => (c === "pink" && x === 0) ? "-" : x;

// which methods have no pink (white-only) -> show "-" in pink columns
const WHITE_ONLY = k => /YOLO 512\/0.10|1376|Xu 2018/.test(k);

// best value per column among methods (higher F1 / lower MAE)
function bests(g, keys, spec) {               // spec: list of [class, field, "max"|"min"]
  return spec.map(([c, f, dir]) => {
    const v = keys.filter(k => !(c === "pink" && WHITE_ONLY(k))).map(k => get(g, k, c)[f]);
    return dir === "max" ? Math.max(...v) : Math.min(...v);
  });
}

// ---------- tables ----------
function mainTable(g) {      // all flowers, the full detail
  const W = [3200, 520, 640, 620, 560, 580, 560, 560, 560, 1150, 1300, 560, 580, 600];
  const H = ["Method (all flowers)", "Real", "Counted", "Correct", "False", "Missed", "Over-counted tiles", "Prec.", "Recall",
             "F1 [95% CI]", "F1 minus RECOMMENDED [95% CI]", "MAE per tile", "R²", "s / full image"];
  const rows = [];
  const allk = GROUPS.flatMap(([, L]) => L.map(x => x[0]));
  const [bF, bM, bR] = bests(g, allk, [["any", "F1", "max"], ["any", "MAE", "min"], ["any", "R2", "max"]]);
  GROUPS.forEach(([gn, L]) => {
    rows.push({ group: gn });
    L.forEach(([k, n]) => {
      const d = get(g, k, "any");
      const best = []; best[9] = d.F1 === bF; best[11] = d.MAE === bM; best[12] = d.R2 === bR;
      rows.push({ fill: k === REC ? RECF : undefined, best, cells: [n, d.real, d.counted, d.correct, d.false, d.missed, d.over + "/" + d.tiles,
        pct(d.P), pct(d.R), f3(d.F1) + " [" + f3(d.F1_lo) + ", " + f3(d.F1_hi) + "]",
        k === REC ? "reference" : sg(d.dREC) + " [" + sg(d.dREC_lo) + ", " + sg(d.dREC_hi) + "]",
        f2(d.MAE), f3(d.R2), d.sec == null ? "-" : Math.round(d.sec)] });
    });
  });
  return table(W, H, rows);
}
function classTable(g) {     // white and pink side by side
  const W = [3200, 600, 620, 560, 560, 600, 560, 560, 600, 620, 560, 560, 600, 560];
  const real = (c) => get(g, REC, c).real;
  const H = ["Method", "White counted (real " + real("white") + ")", "White correct", "White false", "White missed", "White F1", "White MAE", "White R²",
             "Pink counted (real " + real("pink") + ")", "Pink correct", "Pink false", "Pink missed", "Pink F1", "Pink MAE"];
  const allk = GROUPS.flatMap(([, L]) => L.map(x => x[0]));
  const B = bests(g, allk, [["white", "F1", "max"], ["white", "MAE", "min"], ["white", "R2", "max"], ["pink", "F1", "max"], ["pink", "MAE", "min"]]);
  const rows = [];
  GROUPS.forEach(([gn, L]) => {
    rows.push({ group: gn });
    L.forEach(([k, n]) => {
      const w = get(g, k, "white"), q = get(g, k, "pink"), no = WHITE_ONLY(k);
      const best = []; best[5] = w.F1 === B[0]; best[6] = w.MAE === B[1]; best[7] = w.R2 === B[2]; best[12] = !no && q.F1 === B[3]; best[13] = !no && q.MAE === B[4];
      rows.push({ fill: k === REC ? RECF : undefined, best, cells: [n, w.counted, w.correct, w.false, w.missed, f3(w.F1), f2(w.MAE), f3(w.R2),
        no ? "-" : q.counted, no ? "-" : q.correct, no ? "-" : q.false, no ? "-" : q.missed, no ? "no pink" : f3(q.F1), no ? "-" : f2(q.MAE)] });
    });
  });
  return table(W, H, rows);
}

// ---------- text ----------
const A = (k, c = "any", g = "All 3 days") => get(g, k, c);
const NB = "Hybrid + NB pink (Tsum 0.8, secondary)", SVM = "Hybrid + SVM-LinearFast pink (Tw 0.4/Tp 0.6, secondary)";
const HYB = "Hybrid: ours + YOLO 512", CUR = "Ours (current) LR 0.6", XT = "Xu 2018 tuned (white only)", Y512 = "YOLO 512/0.10";
const children = [];
children.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Cotton flower counting: results by day, count check, and published-method comparison")] }));
children.push(p([t("Ahmed Agbelejoye, supervised by Prof. Seongjai Kim, Department of Mathematics and Statistics, Mississippi State University. USDA Field 5 drone images. 23 November 2026.", { italics: true })]));

children.push(H1n("1. Summary"));
const r = A(REC), nb = A(NB);
[
  [b("Test set: "), t("50 new tiles marked by hand and never used for any choice: 19 Aug (20 tiles), 22 Aug (15), 25 Aug (15). They hold 159 flowers: " + A(REC, "white").real + " white and " + A(REC, "pink").real + " pink. Every setting was frozen on the 40 old tiles first.")],
  [b("Best method overall: "), t("LR + YOLO-512 whites with NB pinks (F1 " + f3(nb.F1) + ") and the RECOMMENDED LR (pink gate 0.8) + YOLO-512 whites (F1 " + f3(r.F1) + ") are tied: the difference is " + sg(nb.dREC) + " [" + sg(nb.dREC_lo) + ", " + sg(nb.dREC_hi) + "]. RECOMMENDED is faster (" + Math.round(r.sec) + " s against " + Math.round(nb.sec) + " s per full image), so it stays the recommended method.")],
  [b("Best count: "), t("LR + YOLO-512 whites with linear-SVM pinks has the lowest count error (MAE " + f2(A(SVM).MAE) + " flowers per tile), then NB pinks (" + f2(nb.MAE) + ") and RECOMMENDED (" + f2(r.MAE) + "). The intervals overlap.")],
  [b("Whites alone: "), t("YOLOv8m alone (512 px) is the best white counter (white F1 " + f3(A(Y512, "white").F1) + ", MAE " + f2(A(Y512, "white").MAE) + "). Every LR + YOLO combination over-counts whites (" + A(REC, "white").counted + " counted against " + A(REC, "white").real + " real), mostly on 19 Aug.")],
  [b("Pinks: "), t("only our pixel classifiers find pinks. NB and linear-SVM pinks give the fewest false pinks.")],
  [b("Xu et al. 2018, tuned fairly: "), t("close to our methods on 22 and 25 Aug (white F1 " + f3(A(XT, "white", "22 + 25 Aug").F1) + " against " + f3(A(REC, "white", "22 + 25 Aug").F1) + " for RECOMMENDED), but it fails on 19 Aug (white F1 " + f3(A(XT, "white", "19 Aug").F1) + "): only 9 of the 52 white flowers there pass its brightness step. It is the fastest method (about 1.3 s per image) and the most precise, but it misses most flowers.")],
  [b("Petti & Li 2022 (weakly supervised count): "), t("rebuilt from their code but NOT tested yet: on this laptop's CPU the training would take about 17 days, and the first run stopped when the battery ran out. It needs a GPU. It gives one count per image, with no positions and no white/pink split.")],
  [b("Fair counting check: "), t("no method can be credited with more flowers than are really there. A real flower is matched to at most one detection; across all 7,290 tile rows, correct never exceeds real (0 violations). Extra detections count as false.")],
].forEach(x => children.push(bullet(x)));

children.push(H1n("2. Methods and the names used here"));
children.push(p("LR = our logistic-regression pixel classifier (five classes: pink, white, leaf, soil, other) followed by the clean-up stages. YOLO-512 = the published YOLOv8m flower detector (Dryad weights) run at 512 px; it finds white flowers only. 'Gate' = the classifier probability a pixel needs to count as flower. In the combined methods a YOLO box is added only if it is more than 15 px from a flower already found."));
const MW = [3600, 5400, 1000];
const mrows = [];
GROUPS.forEach(([gn, L]) => { mrows.push({ group: gn }); L.forEach(([k, n, d]) => mrows.push({ fill: k === REC ? RECF : undefined, cells: [n, d, A(k).sec == null ? "-" : Math.round(A(k).sec)] })); });
children.push(table(MW, ["Name in this report", "What it does", "s / full image (1 core)"], mrows));
children.push(p([t("Note: 'LR + YOLO-512 whites, LR pinks (sum 0.8)' gave exactly the same detections as RECOMMENDED on every tile, so it is not listed separately.", { italics: true })], { spacing: { before: 100 } }));

children.push(H1n("3. How the results are scored"));
[
  [b("Matching: "), t("each hand mark is paired with at most one detection within 30 px (one-to-one, Hungarian matching). This is done separately for white (white marks against white detections), for pink, and for all flowers (colour ignored). Correct = matched pairs; False = counted minus correct; Missed = real minus correct.")],
  [b("Why over-counting cannot inflate a score: "), t("because the pairing is one-to-one, correct can never exceed the real number. If a plant has 200 flowers and a method reports 260, at most 200 are credited and at least 60 are false, which lowers precision, F1 and the count error. Checked on all 7,290 tile x method x class rows of the test and old tiles: correct > real 0 times, correct > counted 0 times, and real (all) = real white + real pink on every tile.")],
  [b("Over-counted tiles: "), t("the number of tiles where the method counted more flowers than the real number.")],
  [b("F1 "), t("= 2 x correct / (counted + real), pooled over the tiles; 95% interval by resampling tiles (2,000 times). 'F1 minus RECOMMENDED' is a paired difference on the same resampled tiles: if its interval excludes 0, the difference is real.")],
  [b("Count error: "), t("MAE = mean |counted - real| per tile; R² = squared correlation between counted and real per tile (as Xu 2018 and DeepFlower report).")],
  [b("Colours in the tables: "), t("yellow row = RECOMMENDED; green cell = best value in that column.")],
].forEach(x => children.push(bullet(x)));

DAYS.forEach(([g, title], i) => {
  children.push(H1((4 + i) + ". " + title));
  const a = A(REC, "any", g), w = A(REC, "white", g), q = A(REC, "pink", g);
  children.push(p([b("Real flowers: "), t(a.real + " (" + w.real + " white, " + q.real + " pink) in " + a.tiles + " tiles.")]));
  const all = GROUPS.flatMap(([, L]) => L.map(x => x[0]));
  const top = all.slice().sort((x, y) => A(y, "any", g).F1 - A(x, "any", g).F1).slice(0, 3);
  const wtop = all.slice().sort((x, y) => A(y, "white", g).F1 - A(x, "white", g).F1)[0];
  const ptop = all.filter(k => !WHITE_ONLY(k)).sort((x, y) => A(y, "pink", g).F1 - A(x, "pink", g).F1)[0];
  const mtop = all.slice().sort((x, y) => A(x, "any", g).MAE - A(y, "any", g).MAE)[0];
  children.push(bullet([b("Highest all-flower F1: "), t(top.map(k => NAME[k] + " " + f3(A(k, "any", g).F1)).join("; ") + ".")]));
  children.push(bullet([b("Lowest count error: "), t(NAME[mtop] + " (MAE " + f2(A(mtop, "any", g).MAE) + ").")]));
  children.push(bullet([b("Best white: "), t(NAME[wtop] + " (F1 " + f3(A(wtop, "white", g).F1) + ").  "), b("Best pink: "), t(NAME[ptop] + " (F1 " + f3(A(ptop, "pink", g).F1) + ").")]));
  children.push(bullet([b("RECOMMENDED here: "), t("counted " + a.counted + " for " + a.real + " real; " + a.correct + " correct, " + a.false + " false, " + a.missed + " missed; F1 " + f3(a.F1) + ".")]));
  children.push(H2("All flowers"));
  children.push(mainTable(g));
  children.push(H2("White and pink separately"));
  children.push(classTable(g));
});

// ---------- Xu ----------
children.push(H1("9. Xu et al. 2018: rebuild, fair tuning and why 19 August fails"));
children.push(p("Method (from the paper): turn the image into CIELAB, keep pixels whose lightness is at least a threshold times the brightest value, drop objects under 15 px, join objects closer than 20 px, cut a 36 x 36 patch around each, and let a small CNN (2 convolution, 2 pooling, 2 fully connected layers) say bloom or not. It finds white blooms only. Trained as published: 20 epochs, rate 0.01 divided by 10 every 10 epochs, batch 256, weight decay 0.01, balanced classes."));
children.push(p("Fair tuning (script 42): the same treatment our methods got. Every choice was made on the 40 old tiles only, by training on one old day and scoring the other in both directions. It was then frozen and run once on the 50 test tiles. Mean old-tile white F1 for each choice:"));
const TL = fs.readFileSync("/Users/mac/Documents/Cotton-PhD-Work/results/xu2018/tune_choose.log", "utf8").split("\n");
const grid = {};
TL.forEach(l => { const m = l.match(/^L ([\d.]+)\s+data (\w+)\s+cut ([\d.]+) : .* mean ([\d.]+)/); if (m) grid[m[1] + "|" + m[2] + "|" + m[3]] = +m[4]; });
const gw = [1500, 1700, 1000, 1000, 1000, 1000];
const grow = [];
["0.85", "0.90", "0.95"].forEach(L => [["old", "our old tiles"], ["dryad", "Dryad drone flowers"], ["both", "both"]].forEach(([d, dn]) => {
  const v = ["0.3", "0.5", "0.7", "0.9"].map(c => grid[L + "|" + d + "|" + c]);
  const best = []; v.forEach((x, i) => { if (x === 0.712) best[i + 2] = true; });
  grow.push({ best, cells: ["L >= " + L, dn, ...v.map(f3)] });
}));
children.push(table(gw, ["Brightness cut", "Training data", "CNN cut 0.3", "CNN cut 0.5", "CNN cut 0.7", "CNN cut 0.9"], grow));
children.push(p([b("Chosen: "), t("L >= 0.95, CNN trained on the Dryad drone flowers (the authors' group's own marked images, about 6,700 flowers, including 26 Aug 2016, one of Xu's survey dates), CNN cut 0.5 as in the paper. Old-tile F1 0.712 (published 0.10, adapted 0.51).")], { spacing: { before: 120 } }));
children.push(H2("Test results per day (white flowers)"));
const xk = [["Xu 2018 published (white only)"], ["Xu 2018 adapted (white only)"], [XT], [CUR], [Y512], [REC]];
const xg = ["25 Aug", "22 Aug", "19 Aug", "22 + 25 Aug", "All 3 days"];
const xrows = xk.map(([k]) => {
  const best = [];
  return { fill: k === REC ? RECF : undefined, cells: [NAME[k], ...xg.map(g => { const d = A(k, "white", g); return f3(d.F1) + " (" + d.correct + "/" + d.counted + ")"; })] };
});
children.push(table([3400, 1300, 1300, 1300, 1300, 1300], ["Method (white F1, correct/counted)", ...xg.map(g => g + " (real " + A(REC, "white", g).real + ")")], xrows));
children.push(H2("Why it fails on 19 August"));
children.push(p("Xu's first step keeps only the brightest pixels in each tile, and the CNN can only judge what that step passes on. The table shows how many hand-marked white flowers have a candidate within 30 px at each brightness cut, on the test tiles:"));
const reach = { "19 Aug": [[41, 52], [29, 52], [22, 52], [9, 52]], "22 Aug": [[1, 30], [23, 30], [26, 30], [25, 30]], "25 Aug": [[12, 22], [19, 22], [19, 22], [16, 22]] };
children.push(table([2000, 1600, 1600, 1600, 1600], ["Test day", "L >= 0.75 (published)", "L >= 0.85", "L >= 0.90 (adapted)", "L >= 0.95 (tuned)"],
  Object.entries(reach).map(([d, v]) => ({ cells: [d, ...v.map(([k, n]) => k + " / " + n)] }))));
children.push(p("On 19 Aug the white flowers are cream-coloured and are not among the brightest pixels, so a high cut loses them. A low cut reaches them, but then the bright soil on 22 Aug joins everything into large objects (1 of 30 reached at 0.75). No single brightness cut works on all three days. This is a limit of the method's first step, not of the tuning. 19 Aug was not among the tuning tiles, and changing the setting after seeing the test would not be fair, so it stays frozen.", { spacing: { before: 120 } }));
children.push(p([b("Verdict on Xu 2018: "), t("tuned fairly, it nearly matches our methods on 22 and 25 Aug, is very precise (" + A(XT, "white").false + " false out of " + A(XT, "white").counted + ") and very fast (about 1.3 s per full image), but it misses " + A(XT, "white").missed + " of " + A(XT, "white").real + " white flowers over the three days and has no pinks. It does not beat any of our combined methods. Report it as the published aerial baseline in its three versions.")]));

// ---------- Petti ----------
children.push(H1n("10. Petti & Li 2022: weakly supervised counting (not yet tested)"));
[
  [b("What it is: "), t("a DenseNet-style network trained only on whether each 432 x 576 image patch contains a flower or not (yes/no labels; no positions, no counts). A second branch learns a count map whose total over a patch must agree with its four quarters. The image count is the sum. Labelling is much cheaper than marking every flower.")],
  [b("How it was rebuilt: "), t("the paper text could not be downloaded (publisher blocks it), so the network, losses and training schedule were copied from the authors' public code into PyTorch (script 43), and trained on the same Dryad drone images (11,104 patches, 2,940 with flowers).")],
  [b("Why there is no result yet: "), t("one training step takes about 31 s on this laptop's CPU, about 12 hours per epoch, and the authors train 35 epochs (about 17 days). The first run stopped after 25 steps when the battery ran out (20 Nov) and the Mac slept, so that model is not usable and no verdict is given.")],
  [b("How it fits our work: "), t("it gives one number per image or tile, with no flower positions and no white/pink split. So it can only be compared on count error (MAE, R² against all flowers or whites), not on F1, and it cannot show rings in the picture view.")],
  [b("Next step: "), t("run the same script on a free Google Colab GPU (the script already uses a GPU when one is present); the full schedule should then take a few hours, using only the public Dryad data. Its tile counts will then be added to the count-error tables.")],
].forEach(x => children.push(bullet(x)));

// ---------- conclusions ----------
children.push(H1n("11. Conclusions and recommendation"));
[
  [b("Keep RECOMMENDED: "), t("LR (pink gate 0.8) + YOLO-512 whites (conf 0.25). It is tied for best F1 on all three days (" + f3(r.F1) + "), has one of the lowest count errors (MAE " + f2(r.MAE) + ") and is faster than the NB/SVM pink versions.")],
  [b("Strong alternatives: "), t("LR + YOLO-512 whites with NB pinks (F1 " + f3(nb.F1) + ", MAE " + f2(nb.MAE) + ") or with linear-SVM pinks (MAE " + f2(A(SVM).MAE) + ", fewest over-counted tiles among the combined methods: " + A(SVM).over + "/50). The differences from RECOMMENDED are within the noise.")],
  [b("Clearly worse than RECOMMENDED (interval excludes 0): "), t("LR alone (gate 0.6) " + sg(A(CUR).dREC) + ", the earlier LR + YOLO-512 (gate 0.6) " + sg(A(HYB).dREC) + ", YOLO alone " + sg(A(Y512).dREC) + ", every classifier alone except RF, and every Xu version.")],
  [b("Where the errors are: "), t("19 Aug is the hardest day for every method (pale cream whites). The combined methods over-count whites there because YOLO adds false whites; " + "YOLO alone counts whites best. A next test, chosen on the old tiles first: YOLO-512 whites + LR or NB pinks.")],
  [b("Total counts alone are not enough: "), t("LR (pink gate 0.8) + Xu-tuned whites counts " + A("Pink gate 0.8 + Xu (tuned)").counted + " against " + A("Pink gate 0.8 + Xu (tuned)").real + " real, almost exact, but " + A("Pink gate 0.8 + Xu (tuned)").false + " of those are false and " + A("Pink gate 0.8 + Xu (tuned)").missed + " real flowers are missed. Methods must be judged on correct, false and missed, as in these tables.")],
].forEach(x => children.push(bullet(x)));
children.push(H2("Files"));
["scripts/40_xu2018.py (Xu rebuild), 42_xu_tune.py (fair tuning), 41_count_error.py (counts and count error), 43_petti_wscount.py (Petti & Li rebuild)",
 "results/report/count_error.csv (count error per method, day and colour); count_per_tile.csv (real, counted, correct per tile)",
 "results/xu2018/XU_FROZEN.txt (tuning grid and chosen setting); tune_choose.log; time.csv"].forEach(x => children.push(bullet(x)));

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { size: 36, bold: true, color: HEAD, font: FONT }, paragraph: { spacing: { after: 120 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 28, bold: true, color: HEAD, font: FONT }, paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 23, bold: true, color: HEAD, font: FONT }, paragraph: { spacing: { before: 200, after: 100 }, outlineLevel: 1 } }] },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840, orientation: PageOrientation.LANDSCAPE }, margin: { top: 900, bottom: 900, left: 800, right: 800 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16 })] })] }) },
    children }]
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUTF, buf); console.log("written", OUTF); });
