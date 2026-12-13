// Builds the editable Word report from results/report/scores.csv + paired.csv + test_set/rules_time.csv
const fs = require("fs");
const D = require("docx");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
        AlignmentType, HeadingLevel, BorderStyle, LevelFormat, PageOrientation, Footer, PageNumber } = D;
const R = "/Users/mac/Documents/Cotton-PhD-Work/results/";
const OUTF = process.argv[2];

function csv(f) {                       // small CSV reader (handles quoted commas)
  const lines = fs.readFileSync(f, "utf8").trim().split(/\r?\n/);
  const split = l => { const o = []; let cur = "", q = false;
    for (const ch of l) { if (ch === '"') q = !q; else if (ch === "," && !q) { o.push(cur); cur = ""; } else cur += ch; }
    o.push(cur); return o; };
  const h = split(lines[0]);
  return lines.slice(1).map(l => { const v = split(l); const o = {}; h.forEach((k, i) => o[k] = v[i]); return o; });
}
const S = csv(R + "report/scores.csv").concat(csv(R + "report/variant_scores.csv")), PR = csv(R + "report/paired.csv").concat(csv(R + "report/variant_paired.csv")), RT = csv(R + "test_set/rules_time.csv");
const get = (tiles, g, m, c) => S.find(r => r.tiles === tiles && r.group === g && r.method === m && r.class === c);
const pair = (tiles, g, m, c) => PR.find(r => r.tiles === tiles && r.group === g && r.method === m && r.class === c);

// methods shown, in groups, with a short readable name
const METHODS = [
  ["Combined (ours + YOLO)", [
    ["Pink gate 0.8 + YOLO 0.25 (variant)", "RECOMMENDED: pink gate 0.8 + YOLO 0.25"],
    ["NEW rules + YOLO (chosen)", "Pink gate 0.8 + YOLO 0.15 (pre-chosen)"],
    ["Hybrid + QDA pink (Tsum 0.7)", "Hybrid + QDA pink"],
    ["Hybrid + NB pink (Tsum 0.8, secondary)", "Hybrid + NB pink"],
    ["Hybrid + MLP pink (Tsum 0.8, secondary)", "Hybrid + MLP pink"],
    ["Hybrid + LR pink (Tsum 0.8, secondary)", "Hybrid + LR pink"],
    ["Hybrid + RF pink (Tsum 0.8, secondary)", "Hybrid + RF pink"],
    ["Hybrid + SVM-LinearFast pink (Tw 0.4/Tp 0.6, secondary)", "Hybrid + SVM pink"],
    ["Hybrid: ours + YOLO 512", "Current hybrid (reference)"]]],
  ["Ours alone (no YOLO)", [
    ["NEW rules, ours only", "NEW rules, ours only"],
    ["Ours + QDA pink (Tsum 0.7)", "Ours + QDA pink"],
    ["Ours (current) LR 0.6", "Ours current (LR 0.6)"]]],
  ["Single methods", [
    ["RF tuned", "Random forest"], ["QDA tuned", "QDA"], ["MLP tuned", "MLP"], ["NB tuned", "Naive Bayes"],
    ["SVM-LinearFast tuned", "Linear SVM"], ["AdaBoost tuned", "AdaBoost"],
    ["YOLO 512/0.10", "YOLO 512 (white only)"], ["YOLO their exact 1376/0.5", "YOLO, paper settings"]]]];

const FONT = "Arial", BEST = "C6EFCE", BETTER = "E2F0D9", WORSE = "FBE2D5", HEAD = "1F4E79", GROUP = "D9E2F3";
const border = { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" };
const borders = { top: border, bottom: border, left: border, right: border };
const p = (text, o = {}) => new Paragraph({ spacing: { after: 100 }, ...o.para, children: [].concat(text).map(t => typeof t === "string" ? new TextRun({ text: t, font: FONT, size: o.size || 21, ...o.run }) : t) });
const b = (t) => new TextRun({ text: t, bold: true, font: FONT, size: 21 });
const t = (x) => new TextRun({ text: x, font: FONT, size: 21 });
const bullet = (parts) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 }, children: [].concat(parts).map(x => typeof x === "string" ? t(x) : x) });
const H1 = (x) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(x)] });
const H2 = (x) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(x)] });
const H3 = (x) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(x)] });
function cell(text, w, o = {}) {
  return new TableCell({ width: { size: w, type: WidthType.DXA }, borders, columnSpan: o.span,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 70, right: 70 },
    children: [new Paragraph({ alignment: o.left ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text, font: FONT, size: o.size || 17, bold: !!o.bold, color: o.color })] })] });
}
const f3 = x => Number(x).toFixed(3);

// main table for one group: method | all F1 [CI] | white F1 | pink F1 | pink TP/FP/FN | vs current hybrid (all) | time
function mainTable(tiles, g) {
  const W = [2900, 1500, 900, 900, 1150, 1500, 1100];   // total 9950
  const TW = W.reduce((a, c) => a + c, 0);
  const rows = [new TableRow({ tableHeader: true, children: ["Method", "All flowers F1 [95% CI]", "White F1", "Pink F1", "Pink TP / FP / FN", "All F1 vs current hybrid [95% CI]", "Time per full image (s)"]
    .map((h, i) => cell(h, W[i], { bold: true, fill: HEAD, color: "FFFFFF" })) })];
  // best per column among all methods (time: lowest among those with all-F1 >= current hybrid)
  const all = METHODS.flatMap(x => x[1]).map(([m]) => m);
  const bestOf = c => Math.max(...all.map(m => Number(get(tiles, g, m, c).F1)));
  const BA = bestOf("any"), BW = bestOf("white"), BP = bestOf("pink");
  const ref = k => Number(get(tiles, g, "Hybrid: ours + YOLO 512", k).F1);
  for (const [gname, list] of METHODS) {
    rows.push(new TableRow({ children: [cell(gname, TW, { span: 7, bold: true, fill: GROUP, left: true })] }));
    for (const [m, name] of list) {
      const a = get(tiles, g, m, "any"), w = get(tiles, g, m, "white"), pk = get(tiles, g, m, "pink");
      const pr = pair(tiles, g, m, "any");
      const shade = (v, best, r) => Number(v) === best ? BEST : (Number(v) > r + 1e-9 ? BETTER : (Number(v) < r - 1e-9 ? WORSE : undefined));
      const isRef = m === "Hybrid: ours + YOLO 512", chosen = m === "Pink gate 0.8 + YOLO 0.25 (variant)";
      const yoloOnly = m.startsWith("YOLO");
      rows.push(new TableRow({ children: [
        cell(name, W[0], { left: true, bold: chosen }),
        cell(`${f3(a.F1)} [${f3(a.F1_lo)}, ${f3(a.F1_hi)}]`, W[1], { fill: isRef ? undefined : shade(a.F1, BA, ref("any")), bold: Number(a.F1) === BA }),
        cell(f3(w.F1), W[2], { fill: isRef ? undefined : shade(w.F1, BW, ref("white")), bold: Number(w.F1) === BW }),
        cell(yoloOnly ? "–" : f3(pk.F1), W[3], { fill: isRef || yoloOnly ? undefined : shade(pk.F1, BP, ref("pink")), bold: !yoloOnly && Number(pk.F1) === BP }),
        cell(yoloOnly ? "–" : `${pk.TP} / ${pk.FP} / ${pk.FN}`, W[4]),
        cell(isRef ? "reference" : `${pr.diff_vs_current_hybrid} [${pr.lo}, ${pr.hi}]`, W[5],
             { bold: !isRef && Number(pr.lo) > 0, fill: !isRef && Number(pr.lo) > 0 ? BETTER : (!isRef && Number(pr.hi) < 0 ? WORSE : undefined) }),
        cell(Number(a.s_per_full_image).toFixed(0), W[6]) ] }));
    }
  }
  return new Table({ width: { size: TW, type: WidthType.DXA }, columnWidths: W, rows });
}

// short text: who wins in this group
function summary(tiles, g) {
  const all = METHODS.flatMap(x => x[1]);
  const top = (c, skipYolo) => all.filter(([m]) => !(skipYolo && m.startsWith("YOLO")))
      .map(([m, n]) => [n, Number(get(tiles, g, m, c).F1), Number(get(tiles, g, m, "any").s_per_full_image)]).sort((x, y) => y[1] - x[1] || x[2] - y[2]);
  const ref = Object.fromEntries(CLs.map(c => [c, get(tiles, g, "Hybrid: ours + YOLO 512", c)]));
  const A = top("any"), Wt = top("white"), P = top("pink", true);
  const out = [
    bullet([b("Real flowers: "), t(`${ref.any.real} (${ref.white.real} white, ${ref.pink.real} pink). Current hybrid: all ${f3(ref.any.F1)}, white ${f3(ref.white.F1)}, pink ${f3(ref.pink.F1)}, ${Number(ref.any.s_per_full_image).toFixed(0)} s.`)]),
    bullet([b("Highest all-flower F1: "), t(`${A[0][0]} ${A[0][1].toFixed(3)} (${A[0][2].toFixed(0)} s); then ${A[1][0]} ${A[1][1].toFixed(3)} (${A[1][2].toFixed(0)} s); ${A[2][0]} ${A[2][1].toFixed(3)} (${A[2][2].toFixed(0)} s).`)]),
    bullet([b("Highest white F1: "), t(tie(Wt) + "  "), b("Highest pink F1: "), t(tie(P))]) ];
  for (const [m, label] of [["Pink gate 0.8 + YOLO 0.25 (variant)", "Recommended (pink gate 0.8 + YOLO 0.25) vs current hybrid: "], ["NEW rules + YOLO (chosen)", "Pre-chosen (pink gate 0.8 + YOLO 0.15) vs current hybrid: "]]) {
    const nw = Object.fromEntries(CLs.map(c => [c, get(tiles, g, m, c)]));
    const pa = Object.fromEntries(CLs.map(c => [c, pair(tiles, g, m, c)]));
    out.push(bullet([b(label), t(`all ${f3(ref.any.F1)} → ${f3(nw.any.F1)} (${pa.any.diff_vs_current_hybrid} [${pa.any.lo}, ${pa.any.hi}]), ` +
      `white ${f3(ref.white.F1)} → ${f3(nw.white.F1)}, pink ${f3(ref.pink.F1)} → ${f3(nw.pink.F1)} (${pa.pink.diff_vs_current_hybrid} [${pa.pink.lo}, ${pa.pink.hi}]). ` +
      `False pinks ${ref.pink.FP} → ${nw.pink.FP}; real pinks found ${ref.pink.TP} → ${nw.pink.TP}; false whites ${ref.white.FP} → ${nw.white.FP}. Same time (${Number(nw.any.s_per_full_image).toFixed(0)} s).`)]));
  }
  return out;
}
const CLs = ["any", "white", "pink"];
function tie(L) {            // "X 0.913." or "0.913, shared by N methods (X, Y, ...)."
  const top = L.filter(r => r[1] === L[0][1]).map(r => r[0]);
  return top.length === 1 ? `${top[0]} ${L[0][1].toFixed(3)}.` : `${L[0][1].toFixed(3)}, shared by ${top.length} methods (${top.slice(0, 3).join("; ")}${top.length > 3 ? "; …" : ""}).`;
}

function timeTable(days) {   // real full images, one core (33)
  const W = [1500, 1700, 1700, 1500, 1500, 2050];
  const hdr = ["Day", "Rules", "Classify (colour look-up)", "Cleanup", "Ours total", "Ours + YOLO 512 total"];
  const rows = [new TableRow({ tableHeader: true, children: hdr.map((h, i) => cell(h, W[i], { bold: true, fill: HEAD, color: "FFFFFF" })) })];
  for (const r of RT.filter(r => days.includes(r.day))) rows.push(new TableRow({ children: [
    cell(dname[r.day], W[0]), cell(r.rules === "NEW rules" ? "NEW rules" : "current rules", W[1]),
    cell(r.classify_s_colour_lookup + " s", W[2]), cell(r.cleanup_s + " s", W[3]), cell(r.total_s + " s", W[4], { bold: true }), cell(r.total_with_YOLO512_s + " s", W[5], { bold: true }) ] }));
  return new Table({ width: { size: W.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: W, rows });
}
const dname = { "8.19.25": "19 Aug", "8.22.25": "22 Aug", "8.25.25": "25 Aug" };
const legend = () => p([new TextRun({ text: "Shading: ", bold: true, font: FONT, size: 18 }),
  new TextRun({ text: "dark green = best in the column; light green = better than the current hybrid; orange = worse than the current hybrid. Bold CI in the comparison column = a real gain (interval above 0). Time = seconds per full 8192 × 6144 image on one core, as the program runs now (every pixel classified). TP = real pinks found, FP = false pinks, FN = pinks missed.", font: FONT, size: 18 })]);


// flower counts for one group: real vs counted, with correct / false / missed, white and pink
function countTable(tiles, g) {
  const W = [2700, 800, 700, 650, 700, 800, 700, 650, 700, 1000];   // 9400
  const TW = W.reduce((a, c) => a + c, 0);
  const rw = get(tiles, g, "Hybrid: ours + YOLO 512", "white"), rp = get(tiles, g, "Hybrid: ours + YOLO 512", "pink");
  const H = (x, i, o = {}) => cell(x, W[i], { bold: true, fill: HEAD, color: "FFFFFF", ...o });
  const rows = [
    new TableRow({ tableHeader: true, children: [H("Method", 0), cell(`WHITE (real ${rw.real})`, W[1] + W[2] + W[3] + W[4], { span: 4, bold: true, fill: "D9D9D9" }),
      cell(`PINK (real ${rp.real})`, W[5] + W[6] + W[7] + W[8], { span: 4, bold: true, fill: "F8CBAD" }), H(`Total counted (real ${Number(rw.real) + Number(rp.real)})`, 9)] }),
    new TableRow({ tableHeader: true, children: ["", "Counted", "Correct", "False", "Missed", "Counted", "Correct", "False", "Missed", ""].map((x, i) => H(x, i)) }) ];
  const tone = (n, real) => { const e = Math.abs(n - real) / Math.max(real, 1); return e <= 0.10 ? BEST : e <= 0.25 ? undefined : WORSE; };
  for (const [gname, list] of METHODS) {
    rows.push(new TableRow({ children: [cell(gname, TW, { span: 10, bold: true, fill: GROUP, left: true })] }));
    for (const [m, name] of list) {
      const w = get(tiles, g, m, "white"), pk = get(tiles, g, m, "pink"), yo = m.startsWith("YOLO");
      const tot = Number(w.predicted) + (yo ? 0 : Number(pk.predicted)), real = Number(w.real) + Number(pk.real);
      rows.push(new TableRow({ children: [cell(name, W[0], { left: true, bold: m.includes("variant") }),
        cell(w.predicted, W[1], { bold: true, fill: tone(+w.predicted, +w.real) }), cell(w.TP, W[2]), cell(w.FP, W[3]), cell(w.FN, W[4]),
        cell(yo ? "–" : pk.predicted, W[5], { bold: true, fill: yo ? undefined : tone(+pk.predicted, +pk.real) }), cell(yo ? "–" : pk.TP, W[6]), cell(yo ? "–" : pk.FP, W[7]), cell(yo ? pk.real : pk.FN, W[8]),
        cell(`${tot} (${tot >= real ? "+" : ""}${Math.round(100 * (tot - real) / real)}%)`, W[9], { fill: tone(tot, real) }) ] }));
    }
  }
  return new Table({ width: { size: TW, type: WidthType.DXA }, columnWidths: W, rows });
}
const countLegend = () => p([new TextRun({ text: "Counts: ", bold: true, font: FONT, size: 18 }),
  new TextRun({ text: "Counted = flowers the method reports; Correct = matched to a marked flower of the same colour; False = reported but not a marked flower of that colour; Missed = marked flowers it did not find. Counted = Correct + False, and Real = Correct + Missed. Green = count within 10% of the real number; orange = more than 25% off. A count can be close to the real number while being wrong in places (false and missed cancelling), so read it together with the Correct column.", font: FONT, size: 18 })]);

function section(title, tiles, g, intro, days) {
  const out = [H2(title)];
  if (intro) out.push(p(intro));
  out.push(H3("Who outperforms whom"), ...summary(tiles, g));
  out.push(H3("Flower counts: white and pink"), countTable(tiles, g), countLegend());
  out.push(H3("All methods (F1 and time)"), mainTable(tiles, g), legend());
  if (days) out.push(H3("Time on a real full image (measured, one core)"), timeTable(days),
    p("The colour look-up gives exactly the same detections as the current program; it only computes each probability once per distinct colour. The new rules cost nothing extra.", { size: 18 }));
  return out;
}

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Cotton flower counts: results by day")] }),
  p("Field 5, USDA UAV RGB images. 25 August, 22 August, the two days together, then 19 August and all three days.", { run: { italics: true } }),
  p("Ahmed Agbelejoye, Mississippi State University (supervisor: Prof. Seongjai Kim). Prepared 19 November 2026.", { size: 19 }),

  H1("1. What was tested"),
  bullet([b("Test tiles: "), t("50 new hand-marked tiles (19 Aug 20, 22 Aug 15, 25 Aug 15; 159 flowers: 104 white, 55 pink). Every setting was frozen before these tiles were scored, so these are the fair results.")]),
  bullet([b("Development tiles: "), t("the old 40 tiles of 22 and 25 Aug. All settings were chosen on these, so they are shown last, for reference only.")]),
  bullet([b("Score: "), t("F1 with one-to-one matching within 30 px; 95% intervals by bootstrap over tiles; the comparison column is a paired bootstrap against the current hybrid.")]),
  bullet([b("NEW rules (chosen on the old tiles): "), t("our logistic regression with the pink confidence gate raised from 0.6 to 0.8 (white stays 0.6), plus YOLO 512 boxes with confidence ≥ 0.15 that are not within 15 px of our detections. Nothing else changes.")]),
  bullet([b("Time: "), t("seconds per full 8192 × 6144 image on one core. Combined methods include every model they run (ours + YOLO + the extra pink classifier). For a group of days, the mean of the days.")]),

  H1("2. Results on the test tiles"),
  ...section("2.1  25 August", "test", "25 Aug", "15 tiles.", ["8.25.25"]),
  ...section("2.2  22 August", "test", "22 Aug", "15 tiles.", ["8.22.25"]),
  ...section("2.3  22 + 25 August together", "test", "22 + 25 Aug", "The 30 tiles of both days pooled (counts added, then F1).", ["8.22.25", "8.25.25"]),
  ...section("2.4  19 August", "test", "19 Aug", "20 tiles. This day was never used for any choice (no old tiles exist for it).", ["8.19.25"]),
  ...section("2.5  All three days", "test", "All 3 days", "All 50 test tiles.", null),

  H1("3. Development tiles (old 40 tiles, used to choose the settings)"),
  p("These numbers are optimistic for every tuned method because the settings were picked on them. They are here so the old and new results can be compared, not as evidence."),
  ...section("3.1  25 August (old tiles)", "dev", "25 Aug", null, null),
  ...section("3.2  22 August (old tiles)", "dev", "22 Aug", null, null),
  ...section("3.3  22 + 25 August together (old tiles)", "dev", "22 + 25 Aug", null, null),
];
module.exports = { children, D, p, b, t, bullet, H1, H2, H3, get, pair, f3, S, PR, FONT };
if (require.main === module) {
  const conclusions = require("./conclusions.js")(module.exports);
  const doc = new Document({
    creator: "Ahmed Agbelejoye", title: "Cotton flower counts: results by day",
    styles: { default: { document: { run: { font: FONT, size: 21 } } },
      paragraphStyles: [
        { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 40, bold: true, color: HEAD }, paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: HEAD }, paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "2E75B6" }, paragraph: { spacing: { before: 260, after: 100 }, keepNext: true, outlineLevel: 1 } },
        { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true, color: "404040" }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } }] },
    numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] }] },
    sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ["Page ", PageNumber.CURRENT], font: FONT, size: 16 })] })] }) },
      children: [...children.slice(0, 3), ...conclusions, ...children.slice(3)] }] });
  Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUTF, buf); console.log("wrote", OUTF); });
}
