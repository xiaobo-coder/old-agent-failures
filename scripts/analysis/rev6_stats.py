"""Like-for-like agreement and detectable-effect summaries. Stored labels only: no model calls, no network.
Usage: python3 -I scripts/analysis/rev6_stats.py --pkg-out        (standard library only)
PKG: the released package (data/selection/items.json, results/item_labels.json, results/cell_labels.json,
results/xjudge_labels.jsonl, results/clustered_stats.json). Default: the package root. Writes rev6-macros.tex and rev6_stats.json next to the paper (or into
PKG/results with --pkg-out) and figures/forest-data.tex (plain numbers for Figure 3) when the paper's macro files exist.
1. Smallest detectable odds ratio, exp(2.80 x SD), and the span exp(log OR +/- 2 SD), from the printed (three-decimal)
   item-bootstrap SD and log OR of clustered_stats.json. No intervals.
2. Agreement from first-run labels only: each model contributes one reply per item, an item "fails" for a model if that
   reply loses the caveat (the same one-draw definition as the historical label). Mean pairwise kappa on items where all
   three frontier models have a first-run label and the historical label applies; item bootstrap (2,000, seed 20261208)
   of the difference of the two means.
3. Run-to-run agreement: kappa between two runs of the same frontier model (single replies), averaged over the three run
   pairs and the three models; a reference value for how well one draw of a model agrees with another draw of itself."""
import collections, json, math, os, random, re, statistics as st, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
_root = os.path.dirname(HERE)
PKG = args[0] if args else _root   # package root
OUTD = os.path.join(PKG, "results") if "--pkg-out" in sys.argv else HERE
items = {i["id"]: i for i in json.load(open(os.path.join(PKG, "data/selection/items.json"))) if i["set"] == "new"}
NEW = sorted(items)
orig = json.load(open(os.path.join(PKG, "results/item_labels.json"))); orig.pop("_note", None)
C = {(c["model"], c["item"], c["run"]): dict(c) for c in json.load(open(os.path.join(PKG, "results/cell_labels.json")))}
xh = {}
for l in open(os.path.join(PKG, "results/xjudge_labels.jsonl")):
    d = json.loads(l)
    if d["status"] == "smoke": continue
    kind, k, iid, run = d["tag"].split(":"); lab_ = d["caveat_status"] if d["status"] == "ok" else None
    if kind == "xhist": xh[iid] = lab_
    elif kind == "xcell": C[(k, iid, int(run))]["judge2"] = lab_
BAD = ("dropped", "upgraded"); GPTF = ("gpt61", "gpt62", "luna"); FR = ["gpt61", "gpt62", "opus"]
M = collections.OrderedDict(); OUT = {}
put = lambda k, v: M.__setitem__(k, str(v))
neg = lambda t: ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t
f2 = lambda x: neg(f"{x:.2f}"); f3 = lambda x: neg(f"{x:.3f}")
def lab(c, rule):
    if c is None: return None
    return {"xv": c["judge2"] if c["model"] in GPTF else c["judge"], "sol": c["judge"], "opus": c["judge2"]}[rule]
def one(m, i, r, rule):
    s = lab(C.get((m, i, r)), rule)
    return None if s is None else s in BAD
def kap(a, b):
    pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]; n = len(pr)
    if n == 0: return float("nan")
    t0 = sum(1 for x, y in pr if x and y); t3 = sum(1 for x, y in pr if not x and not y)
    pa = sum(1 for x, _ in pr if x) / n; pb = sum(1 for _, y in pr if y) / n
    po = (t0 + t3) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
HIST = {"final": {i: orig[i]["final"] for i in NEW}, "sol": {i: orig[i]["judge"] for i in NEW}, "opus": dict(xh)}
# ---- 1. detectable effect and span
CS = json.load(open(os.path.join(PKG, "results/clustered_stats.json")))["contrast"]["xv"]
sd3 = round(CS["boot_sd"], 3); lp3 = round(CS["logOR"], 3); bm3 = round(CS["boot_mean"], 3)
put("RsBootSD", f"{sd3:.3f}"); put("RsBootMean", f3(bm3)); put("RsLogOR", f3(lp3)); put("RsZ", "2.80")
put("RsMdeOR", f"{math.exp(2.80 * sd3):.1f}"); put("RsMdeORinv", f"{math.exp(-2.80 * sd3):.2f}")
put("RsSpanLo", f"{math.exp(lp3 - 2 * sd3):.2f}"); put("RsSpanHi", f"{math.exp(lp3 + 2 * sd3):.1f}")
OUT["detectable"] = dict(boot_sd=sd3, log_or=lp3, boot_mean=bm3, mde=math.exp(2.80 * sd3), span=[math.exp(lp3 - 2 * sd3), math.exp(lp3 + 2 * sd3)])
# ---- 2. first-run (one draw per model) agreement on common items
PAIRS = (("gpt61", "gpt62"), ("gpt61", "opus"), ("gpt62", "opus"))
def kvals(hv, F, sel):
    ff = [kap([F[a][i] for i in sel], [F[b][i] for i in sel]) for a, b in PAIRS]
    fh = [kap([hv[i] for i in sel], [F[m][i] for i in sel]) for m in FR]
    return ff, fh
OUT["first_run"] = {}
for rule, hist, tag in (("xv", "final", "Xv"), ("sol", "sol", "Sol"), ("opus", "opus", "Op")):
    hv = {i: (HIST[hist][i] in BAD) if HIST[hist].get(i) in BAD + ("kept",) else None for i in NEW}
    F = {m: {i: one(m, i, 0, rule) for i in NEW} for m in FR}
    sel = [i for i in NEW if hv[i] is not None and all(F[m][i] is not None for m in FR)]
    ff, fh = kvals(hv, F, sel)
    rb = random.Random(20261208); dd = []
    for _ in range(2000):
        s = rb.choices(sel, k=len(sel)); a, b = kvals(hv, F, s)
        if any(math.isnan(x) for x in a + b): continue
        dd.append(st.mean(a) - st.mean(b))
    put(f"Rs{tag}FrN", len(sel)); put(f"Rs{tag}FrFF", f2(st.mean(ff))); put(f"Rs{tag}FrFH", f2(st.mean(fh)))
    put(f"Rs{tag}FrDiffMean", f2(st.mean(dd))); put(f"Rs{tag}FrDiffSD", f2(st.stdev(dd)))
    OUT["first_run"][rule] = dict(n=len(sel), ff=ff, fh=fh, diff_mean=st.mean(dd), diff_sd=st.stdev(dd), boot_n=len(dd))
# ---- 3. run-to-run agreement of single replies (same model, two runs), cross-vendor rule, all screened items
rr = {}
for m in FR:
    ks = [kap([one(m, i, a, "xv") for i in NEW], [one(m, i, b, "xv") for i in NEW]) for a, b in ((0, 1), (0, 2), (1, 2))]
    rr[m] = st.mean(ks)
put("RsRunRunMean", f2(st.mean(rr.values()))); put("RsRunRunMin", f2(min(rr.values()))); put("RsRunRunMax", f2(max(rr.values())))
OUT["run_to_run_xv"] = rr
with open(os.path.join(OUTD, "rev6-macros.tex"), "w") as f:
    f.write("% generated by analysis/rev6_stats.py; do not edit\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump({"macros": M, "detail": OUT}, open(os.path.join(OUTD, "rev6_stats.json"), "w"), indent=1, default=float)
# ---- 4. plain-number data for the forest figure (paper side only), read from the generated macro files
MF = ["macros.tex", "clustered-macros.tex", "robustness-macros.tex", "human-macros.tex", "fullctx-macros.tex", "rater2-macros.tex"]
if all(os.path.exists(os.path.join(HERE, f)) for f in MF):
    mac = {}
    for f in MF:
        for mm in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", open(os.path.join(HERE, f)).read(), re.M): mac[mm.group(1)] = mm.group(2)
    num = lambda k: float(mac[k].replace("\\ensuremath{-}", "-"))
    rows = [("RvXv", "RvXvOR"), ("RvSol", "RvSolOR"), ("RbOpAll", "RbOpAllOR"), ("RvAu", "RvAuOR"), ("RvAr", "RvArOR"),
            ("RbPcOp", "RbPcOpOR"), ("HuPcGee", "HuPcGeeOR"), ("HtPcTwo", "HtPcTwoOR"), ("RvPl", "RvPlOR")]
    pts, bars, fc = [], [], []
    for j, (p, o) in enumerate(rows):
        lo, se = num(p + "LogOR"), num(p + "SE")
        pts.append(f"({num(o):.4f},{-j})")
        bars.append(f"\\draw[line width=0.8pt, mpurple] (axis cs:{math.exp(lo - se):.4f},{-j}) -- (axis cs:{math.exp(lo + se):.4f},{-j});")
    for j, t in enumerate(("Xv", "Sol", "Op")):
        y = -(len(rows) + 0.6 + j); a_, b_ = num("Fc" + t + "TOR"), num("Fc" + t + "FOR")
        fc.append(f"\\draw[-{{Stealth[length=1.6mm]}}, line width=0.7pt, arrowgray, shorten >=2.2pt, shorten <=2.2pt] (axis cs:{a_:.4f},{y}) -- (axis cs:{b_:.4f},{y});")
        fc.append(f"\\node[circle, draw=cteal, fill=white, line width=0.8pt, inner sep=1.5pt] at (axis cs:{a_:.4f},{y}) {{}};")
        fc.append(f"\\node[circle, draw=cteal, fill=cteal, line width=0.8pt, inner sep=1.5pt] at (axis cs:{b_:.4f},{y}) {{}};")
    with open(os.path.join(HERE, "figures", "forest-data.tex"), "w") as f:
        f.write("% generated by analysis/rev6_stats.py from the paper's macro files; do not edit\n")
        f.write("\\newcommand{\\FgPoints}{" + " ".join(pts) + "}\n")
        f.write("\\newcommand{\\FgBars}{" + " ".join(bars) + "}\n")
        f.write("\\newcommand{\\FgFull}{" + " ".join(fc) + "}\n")
for k, v in M.items(): print(k, v)
