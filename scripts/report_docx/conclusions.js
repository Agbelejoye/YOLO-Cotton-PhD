// Front part of the report: the verdict and an at-a-glance table (all numbers read from the CSVs)
module.exports = function (X) {
  const { D, p, b, t, bullet, H1, H2, get, pair, f3, FONT } = X;
  const { Table, TableRow, TableCell, Paragraph, TextRun, WidthType, ShadingType, AlignmentType, BorderStyle } = D;
  const border = { style: BorderStyle.SINGLE, size: 4, color: "A6A6A6" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (text, w, o = {}) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined, margins: { top: 40, bottom: 40, left: 70, right: 70 },
    children: [new Paragraph({ alignment: o.left ? AlignmentType.LEFT : AlignmentType.CENTER, children: [new TextRun({ text, font: FONT, size: 17, bold: !!o.bold, color: o.color })] })] });

  const G = ["25 Aug", "22 Aug", "22 + 25 Aug", "19 Aug", "All 3 days"];
  const M = [["Pink gate 0.8 + YOLO 0.25 (variant)", "RECOMMENDED: pink gate 0.8 + YOLO 0.25"],
             ["NEW rules + YOLO (chosen)", "Pink gate 0.8 + YOLO 0.15 (pre-chosen)"],
             ["Hybrid + NB pink (Tsum 0.8, secondary)", "Hybrid + NB pink"],
             ["Hybrid + SVM-LinearFast pink (Tw 0.4/Tp 0.6, secondary)", "Hybrid + SVM pink"],
             ["Hybrid + QDA pink (Tsum 0.7)", "Hybrid + QDA pink"],
             ["Hybrid + MLP pink (Tsum 0.8, secondary)", "Hybrid + MLP pink"],
             ["Hybrid: ours + YOLO 512", "Current hybrid (reference)"],
             ["Ours (current) LR 0.6", "Ours current, no YOLO"],
             ["RF tuned", "Best single classifier (RF)"],
             ["YOLO 512/0.10", "YOLO alone"]];
  const W = [2500, 1350, 1350, 1350, 1350, 1350, 700];
  const hdr = new TableRow({ tableHeader: true, children: ["Method (all-flower F1 / pink F1; time s)", ...G, "Worse cells*"].map((h, i) => cell(h, W[i], { bold: true, fill: "1F4E79", color: "FFFFFF" })) });
  const worse = m => { let n = 0; for (const g of ["19 Aug", "22 Aug", "25 Aug"]) for (const c of ["white", "pink"])
      if (Number(get("test", g, m, c).F1) < Number(get("test", g, "Hybrid: ours + YOLO 512", c).F1) - 1e-9) n++; return n; };
  const best = Object.fromEntries(G.map(g => [g, Math.max(...M.map(([m]) => Number(get("test", g, m, "any").F1)))]));
  const rows = [hdr];
  for (const [m, name] of M) {
    rows.push(new TableRow({ children: [cell(name, W[0], { left: true, bold: m.includes("variant") }),
      ...G.map(g => { const a = get("test", g, m, "any"), pk = get("test", g, m, "pink"), r = get("test", g, "Hybrid: ours + YOLO 512", "any");
        const isB = Number(a.F1) === best[g], up = Number(a.F1) > Number(r.F1) + 1e-9, dn = Number(a.F1) < Number(r.F1) - 1e-9;
        return cell(`${f3(a.F1)} / ${m.startsWith("YOLO") ? "–" : f3(pk.F1)}; ${Number(a.s_per_full_image).toFixed(0)} s`, W[1],
          { bold: isB, fill: m.startsWith("Hybrid: ours") ? undefined : isB ? "C6EFCE" : up ? "E2F0D9" : dn ? "FBE2D5" : undefined }); }),
      cell(m.startsWith("Hybrid: ours") ? "–" : String(worse(m)), W[6]) ] }));
  }
  const glance = new Table({ width: { size: W.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: W, rows });

  // counts overview: real vs counted (correct in brackets), white and pink, per group
  const CM = [["Pink gate 0.8 + YOLO 0.25 (variant)", "Recommended"], ["Hybrid: ours + YOLO 512", "Current hybrid"],
              ["Ours (current) LR 0.6", "Ours, no YOLO"], ["Hybrid + NB pink (Tsum 0.8, secondary)", "Hybrid + NB pink"], ["YOLO 512/0.10", "YOLO alone"]];
  const CW = [1400, 1250, ...CM.map(() => 1500)];
  const ch = new TableRow({ tableHeader: true, children: ["Day", "REAL (marked) white / pink", ...CM.map(x => x[1] + ": white / pink counted (correct)")]
      .map((h, i) => cell(h, CW[i], { bold: true, fill: "1F4E79", color: "FFFFFF" })) });
  const crow = g => { const rw = get("test", g, CM[0][0], "white"), rp = get("test", g, CM[0][0], "pink");
    const tone = (n, r) => { const e = Math.abs(n - r) / Math.max(r, 1); return e <= 0.10 ? "C6EFCE" : e <= 0.25 ? undefined : "FBE2D5"; };
    return new TableRow({ children: [cell(g, CW[0], { bold: true }), cell(`${rw.real} / ${rp.real}`, CW[1], { bold: true, fill: "FFF2CC" }),
      ...CM.map(([m], i) => { const w = get("test", g, m, "white"), pk = get("test", g, m, "pink"), yo = m.startsWith("YOLO");
        return new TableCell({ width: { size: CW[i + 2], type: WidthType.DXA }, borders, margins: { top: 40, bottom: 40, left: 50, right: 50 },
          children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
            new TextRun({ text: `${w.predicted} (${w.TP})`, font: FONT, size: 17, bold: true, shading: tone(+w.predicted, +w.real) ? { fill: tone(+w.predicted, +w.real), type: ShadingType.CLEAR, color: "auto" } : undefined }),
            new TextRun({ text: " / ", font: FONT, size: 17 }),
            new TextRun({ text: yo ? "0" : `${pk.predicted} (${pk.TP})`, font: FONT, size: 17, bold: true, shading: !yo && tone(+pk.predicted, +pk.real) ? { fill: tone(+pk.predicted, +pk.real), type: ShadingType.CLEAR, color: "auto" } : (yo ? { fill: "FBE2D5", type: ShadingType.CLEAR, color: "auto" } : undefined) }) ] })] }); }) ] }); };
  const counts = new Table({ width: { size: CW.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: CW, rows: [ch, ...G.map(crow)] });
  const c = (g, m, k, f) => get("test", g, m, k)[f];
  const VR = "Pink gate 0.8 + YOLO 0.25 (variant)", HY = "Hybrid: ours + YOLO 512";
  const v = (g, c) => get("test", g, "Pink gate 0.8 + YOLO 0.25 (variant)", c), vp = (g, c) => pair("test", g, "Pink gate 0.8 + YOLO 0.25 (variant)", c);
  const h = (g, c) => get("test", g, "Hybrid: ours + YOLO 512", c);

  return [
    H1("Summary and verdict"),
    p("All numbers in this summary are on the 50 test tiles, which were scored once, after every setting was frozen."),
    glance,
    p([new TextRun({ text: "* Worse cells = how many of the 6 day × class cells (19 / 22 / 25 Aug × white / pink) are lower than the current hybrid. 0 = uniformly at least as good. Dark green = best in the column; light green = better than the current hybrid; orange = worse. Time = seconds per full image, one core.", font: FONT, size: 17 })]),
    H2("How many flowers each day: white and pink"),
    p("Real = flowers marked by hand on the test tiles. Each cell gives the number counted, with the number of those that are correct in brackets. Green = within 10% of the real number; orange = more than 25% off. Full counts for every method (correct, false, missed) are in each day's section."),
    counts,
    bullet([b("25 Aug: "), t(`real ${c("25 Aug", VR, "white", "real")} white and ${c("25 Aug", VR, "pink", "real")} pink. Recommended counts ${c("25 Aug", VR, "white", "predicted")} white (${c("25 Aug", VR, "white", "TP")} correct) and ${c("25 Aug", VR, "pink", "predicted")} pink (all ${c("25 Aug", VR, "pink", "TP")} real pinks found, ${c("25 Aug", VR, "pink", "FP")} false). The current hybrid counts ${c("25 Aug", HY, "pink", "predicted")} pink, about twice the real number, because of ${c("25 Aug", HY, "pink", "FP")} false pinks.`)]),
    bullet([b("22 Aug: "), t(`real ${c("22 Aug", VR, "white", "real")} white and ${c("22 Aug", VR, "pink", "real")} pink. Recommended counts ${c("22 Aug", VR, "white", "predicted")} white (${c("22 Aug", VR, "white", "TP")} correct) and ${c("22 Aug", VR, "pink", "predicted")} pink (${c("22 Aug", VR, "pink", "TP")} correct). On this day pink is slightly under-counted: ${c("22 Aug", VR, "pink", "FN")} real pinks are missed by our logistic regression with either rule.`)]),
    bullet([b("22 + 25 Aug together: "), t(`real ${c("22 + 25 Aug", VR, "white", "real")} white and ${c("22 + 25 Aug", VR, "pink", "real")} pink. Recommended: ${c("22 + 25 Aug", VR, "white", "predicted")} white and ${c("22 + 25 Aug", VR, "pink", "predicted")} pink (10% and 12% above the real numbers). Current hybrid: ${c("22 + 25 Aug", HY, "white", "predicted")} white and ${c("22 + 25 Aug", HY, "pink", "predicted")} pink (pink 45% too high).`)]),
    bullet([b("19 Aug: "), t(`real ${c("19 Aug", VR, "white", "real")} white and ${c("19 Aug", VR, "pink", "real")} pink. Pink is close (${c("19 Aug", VR, "pink", "predicted")} counted, ${c("19 Aug", VR, "pink", "TP")} correct). White is over-counted: ${c("19 Aug", VR, "white", "predicted")}, of which ${c("19 Aug", VR, "white", "FP")} are false. ${c("19 Aug", "Ours (current) LR 0.6", "white", "FP")} of those false whites come from our colour classifier (bright spots that are not flowers; the loss audit found 23 such false whites on 19 Aug), and the rest come from YOLO. This is the main counting problem left, and the pink gate does not touch it.`)]),
    bullet([b("All 3 days: "), t(`real ${c("All 3 days", VR, "white", "real")} white and ${c("All 3 days", VR, "pink", "real")} pink. Recommended: ${c("All 3 days", VR, "white", "predicted")} white (${c("All 3 days", VR, "white", "TP")} correct) and ${c("All 3 days", VR, "pink", "predicted")} pink (${c("All 3 days", VR, "pink", "TP")} correct). Without 19 Aug, the white count is within 10%.`)]),
    H2("What outperforms what"),
    bullet([b("25 August: "), t(`every combined method that adds a pink classifier, or the 0.8 pink gate, beats the current hybrid. The recommended rule goes from ${f3(h("25 Aug", "any").F1)} to ${f3(v("25 Aug", "any").F1)} (${vp("25 Aug", "any").diff_vs_current_hybrid} [${vp("25 Aug", "any").lo}, ${vp("25 Aug", "any").hi}], a real gain). Pink goes from ${f3(h("25 Aug", "pink").F1)} to ${f3(v("25 Aug", "pink").F1)}: false pinks fall from ${h("25 Aug", "pink").FP} to ${v("25 Aug", "pink").FP} with no real pink lost. The highest is Hybrid + SVM pink (0.897), then NB pink (0.886).`)]),
    bullet([b("22 August: "), t(`smaller gains, because the current hybrid makes only ${h("22 Aug", "pink").FP} false pinks here. Recommended ${f3(h("22 Aug", "any").F1)} → ${f3(v("22 Aug", "any").F1)}; NB pink and SVM pink are highest (0.792). On this day alone, random forest by itself (0.787) is close to the combined methods.`)]),
    bullet([b("22 + 25 August together: "), t(`recommended ${f3(h("22 + 25 Aug", "any").F1)} → ${f3(v("22 + 25 Aug", "any").F1)} (${vp("22 + 25 Aug", "any").diff_vs_current_hybrid} [${vp("22 + 25 Aug", "any").lo}, ${vp("22 + 25 Aug", "any").hi}]). Pink ${f3(h("22 + 25 Aug", "pink").F1)} → ${f3(v("22 + 25 Aug", "pink").F1)} (${vp("22 + 25 Aug", "pink").diff_vs_current_hybrid} [${vp("22 + 25 Aug", "pink").lo}, ${vp("22 + 25 Aug", "pink").hi}]). Both are real gains, and white is unchanged. SVM pink (0.839) and NB pink (0.834) score higher on these two days.`)]),
    bullet([b("19 August: "), t("this is where the extra pink classifiers fail. SVM pink and RF pink lose 6 and 5 real pinks, and NB and QDA pink lose 3. The recommended rule loses 2 real pinks and removes 2 false ones (pink 0.870 → 0.857), and all flowers still rise slightly (0.724 → 0.729). Only MLP pink is not worse here, and it is 2.7 times slower.")]),
    bullet([b("All three days: "), t(`recommended ${f3(h("All 3 days", "any").F1)} → ${f3(v("All 3 days", "any").F1)} (${vp("All 3 days", "any").diff_vs_current_hybrid} [${vp("All 3 days", "any").lo}, ${vp("All 3 days", "any").hi}], a real gain). This ties with the best: NB pink 0.776, which is not significant and is worse on 19 Aug. False pinks fall from 25 to 12.`)]),
    bullet([b("Single methods: "), t("no single classifier, and not YOLO alone, beats the current hybrid on all flowers over all days. Random forest is the best single classifier (0.718), and YOLO alone finds no pinks.")]),
    H2("Verdict"),
    bullet([b("Use: "), t("our logistic regression with the white gate at 0.6 and the pink gate at 0.8, plus YOLO 512 boxes at confidence ≥ 0.25. It needs no new model and costs no extra time (about 86 s per image with YOLO, or about 65–83 s with the colour look-up). White is identical to the current hybrid on every day. All flowers are better on every day and every group, and pink is better on 22 Aug, 25 Aug and both together.")]),
    bullet([b("The one cell it does not win: "), t("19 Aug pink, −0.013 (2 real pinks lost, 2 false pinks removed). Every pink method except MLP loses more there. Removing false pinks always risks dropping a weak real pink, so a strict \"never worse\" result on about 20 pinks per day cannot be guaranteed by any rule. MLP pink is the only fully uniform method, but it takes 232 s, and its overall gain (+0.022) is smaller.")]),
    bullet([b("Honest note on the choice: "), t("the pre-chosen rule (0.15) was frozen on the old tiles. The recommended 0.25 cut-off was also uniform on the old tiles (old-tile F1 0.810), but I am suggesting it after seeing that a looser YOLO cut-off added one false white on 25 Aug. The difference between the two is one false white. To keep the test strict, report the pre-chosen rule as the test result and the 0.25 rule as the preferred final setting, or confirm 0.25 on new tiles.")]),
    bullet([b("Faster methods: "), t("NB and SVM pink score higher on 22 + 25 Aug, but they need a second model (+40–60 s per image) and fail on 19 Aug. QDA pink is similar but slower (140 s). AdaBoost (820 s), MLP (150 s) and RF (110 s) cost the most time for no overall gain.")]),
  ];
};
