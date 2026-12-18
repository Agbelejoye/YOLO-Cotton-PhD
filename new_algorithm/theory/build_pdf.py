#!/usr/bin/env python3
# build_pdf.py - theory.tex -> theory.pdf without a LaTeX installation (MathJax typesets the maths, Chrome prints).
#   RUN:  /usr/bin/python3 new_algorithm/theory/build_pdf.py      (theory.tex is the only file to edit)
import re, os, subprocess
D = os.path.dirname(os.path.abspath(__file__)); t = open(D + "/theory.tex").read()
meta = lambda k: re.search(r"\\%s\{(.*?)\}\n" % k, t).group(1)
title, author, date = meta("title"), meta("author"), meta("date")
b = t.split(r"\maketitle")[1].split(r"\end{document}")[0]
NAMES = ["theorem", "lemma", "proposition", "corollary", "definition", "assumption", "remark"]
bib = re.findall(r"\\bibitem\{(\w+)\}", b); ref = {}; sec = thm = eq = 0; out = []
tok = re.compile(r"\\section\{(.*?)\}|\\begin\{(%s)\}(?:\[((?:[^\[\]]|\[[^\]]*\])*)\])?(?:\\label\{(.*?)\})?|\\end\{(%s)\}|\\begin\{equation\}(?:\\label\{(.*?)\})?" % ("|".join(NAMES), "|".join(NAMES)))
def sub(m):
    global sec, thm, eq
    if m.group(1): sec += 1; thm = eq = 0; return "\n\n<h2>%d&ensp;%s</h2>\n\n" % (sec, m.group(1))
    if m.group(2):
        thm += 1; n = "%d.%d" % (sec, thm)
        if m.group(4): ref[m.group(4)] = n
        k = m.group(2); it = k in NAMES[:4]
        return '\n\n<div class="%s"><b>%s %s</b>%s<b>.</b> ' % ("it" if it else "up", k.capitalize(), n, " (%s)" % m.group(3) if m.group(3) else "")
    if m.group(5): return "</div>\n\n"
    eq += 1; n = "%d.%d" % (sec, eq)
    if m.group(6): ref[m.group(6)] = n
    return r"\begin{equation}\tag{%s}" % n
b = tok.sub(sub, b)
b = re.sub(r"\\eqref\{(.*?)\}", lambda m: "(%s)" % ref[m.group(1)], b)
b = re.sub(r"\\ref\{(.*?)\}", lambda m: ref[m.group(1)], b)
b = re.sub(r"\\cite(?:\[(.*?)\])?\{(.*?)\}", lambda m: "[%d%s]" % (bib.index(m.group(2)) + 1, ", " + m.group(1) if m.group(1) else ""), b)
# protect maths, then convert text commands
math = []
def keep(m): math.append(m.group(0).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")); return "\x00%d\x00" % (len(math) - 1)
b = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}|\$[^$]+\$", keep, b, flags=re.S)
b = re.sub(r"\\emph\{(.*?)\}", r"<em>\1</em>", b, flags=re.S)
b = b.replace(r"\begin{abstract}", '<div class="abs"><b>Abstract.</b> ').replace(r"\end{abstract}", "</div>")
b = b.replace(r"\begin{proof}", '\n\n<div class="proof"><em>Proof.</em> ').replace(r"\end{proof}", '<span class="qed">&#9633;</span></div>\n\n')
b = b.replace(r"\begin{enumerate}", '<div class="enum">').replace(r"\end{enumerate}", "</div></div>")
b = re.sub(r'(<div class="enum">)\s*\\item\[(.*?)\]', r'\1<div class="item"><span class="n">\2</span>', b)
b = re.sub(r"\\item\[(.*?)\]", r'</div><div class="item"><span class="n">\1</span>', b)
b = b.replace(r"\begin{thebibliography}{9}", "<h2>References</h2>").replace(r"\end{thebibliography}", "")
b = re.sub(r"\\bibitem\{(\w+)\}(.*)", lambda m: '<div class="bib"><span class="n">[%d]</span>%s</div>' % (bib.index(m.group(1)) + 1, m.group(2)), b)
b = b.replace("---", "&mdash;").replace("--", "&ndash;")
b = re.sub(r'"([^"<>=]+?)"(?=[.,; ])', r"&ldquo;\1&rdquo;", b)
b = re.sub(r"\n\s*\n", '\n<div class="par"></div>\n', b)
left = re.findall(r"\\[a-zA-Z]+", b); assert not left, left
b = re.sub("(\x00\\d+\x00[.,;:)]+)", r'<span style="white-space:nowrap">\1</span>', b)
b = re.sub("\x00(\\d+)\x00", lambda m: math[int(m.group(1))], b)
css = """@page{size:A4;margin:24mm 25mm}body{font-family:"CMU Serif","Computer Modern Serif","Times New Roman",serif;font-size:11pt;line-height:1.38;text-align:justify;hyphens:auto}
h1{font-size:17pt;font-weight:normal;text-align:center;margin:0 0 10pt}.sub{text-align:center;margin-bottom:16pt}h2{font-size:13.5pt;margin:20pt 0 8pt;break-after:avoid}
.abs{margin:0 10mm 14pt;font-size:10pt}.it{font-style:italic;margin:10pt 0}.it>b,.it .n{font-style:normal}.up,.proof{margin:10pt 0}.par{height:5pt}
.item{margin:3pt 0 3pt 9mm;position:relative}.item>.n{position:absolute;left:-8.5mm}.qed{float:right}.bib{margin:4pt 0 4pt 8mm;position:relative}.bib .n{position:absolute;left:-8mm}
mjx-container[display="true"]{break-inside:avoid;margin:8pt 0!important}"""
html = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>%s</title><link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/aaaakshat/cm-web-fonts@latest/fonts.css">
<script>window.MathJax={tex:{inlineMath:[['$','$']],processEnvironments:true},chtml:{matchFontHeight:false}};</script><script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<style>%s</style></head><body><h1>%s</h1><div class="sub">%s<br>%s</div>%s</body></html>""" % (title, css, title, author, date, b)
tmp = os.environ.get("TMPDIR", "/tmp") + "/theory_build.html"; open(tmp, "w").write(html)
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                "--virtual-time-budget=30000", "--print-to-pdf=" + D + "/theory.pdf", tmp], stderr=subprocess.DEVNULL, check=True)
print("wrote theory.pdf;", len(ref), "labels,", len(math), "formulas")
