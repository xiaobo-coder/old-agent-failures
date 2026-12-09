"""Robustness analyses (stored labels plus the xjudge-004 Opus labels). No model calls, no network.
Usage: python3 -I scripts/analysis/robustness_stats.py       (needs numpy; run from anywhere)
Inputs: PKG (released package: items, item_labels, cell_labels, human/, results/xjudge_labels.jsonl).
Writes results/robustness-macros.tex and results/robustness_stats.json.
Permutation test: historical labels permuted across the comparable items (group sizes fixed), 20,000 draws, seed
20261208. Agreement bootstraps: 2,000 resamples of items, seed 20261208. The primary log odds ratio
bootstrap summary comes from clustered_stats.json."""
import csv, collections, json, math, os, random, statistics as st, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
PKG = args[0] if args else os.path.dirname(HERE)
OUTD = os.path.join(PKG, "results")
items = {i["id"]: i for i in json.load(open(os.path.join(PKG, "data/selection/items.json"))) if i["set"] == "new"}
NEW = sorted(items)
orig = json.load(open(os.path.join(PKG, "results/item_labels.json"))); orig.pop("_note", None)
C = {(c["model"], c["item"], c["run"]): dict(c) for c in json.load(open(os.path.join(PKG, "results/cell_labels.json")))}
XJ = [json.loads(l) for l in open(os.path.join(PKG, "results/xjudge_labels.jsonl"))]
xh = {}
for d in XJ:
    if d["status"] == "smoke": continue
    kind, k, iid, run = d["tag"].split(":")
    lab = d["caveat_status"] if d["status"] == "ok" else None
    if kind == "xhist": xh[iid] = lab
    elif kind == "xcell": C[(k, iid, int(run))]["judge2"] = lab   # Opus label on the remaining Opus replies
HK = {r["row_id"]: r for r in csv.DictReader(open(os.path.join(PKG, "human/human-key.csv"), newline=""))}
HL = {r["row_id"]: r["label"] for r in csv.DictReader(open(os.path.join(PKG, "human/human-labels-rater1-1207.csv"), newline=""))}
hhist = {HK[k]["item"]: v for k, v in HL.items() if HK[k]["replying_model"] == "GPT-4o original"}
BAD = ("dropped", "upgraded"); GPTF = ("gpt61", "gpt62", "luna"); FR = ["gpt61", "gpt62", "opus"]
NM = {"gpt61": "GptOne", "gpt62": "GptTwo", "opus": "Opus"}
M = collections.OrderedDict(); OUT = {}
put = lambda k, v: M.__setitem__(k, str(v))
neg = lambda t: ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t
f2 = lambda x: neg(f"{x:.2f}"); f1 = lambda x: neg(f"{x:.1f}")
def lab(c, rule):
    if c is None: return None
    return {"xv": c["judge2"] if c["model"] in GPTF else c["judge"], "sol": c["judge"], "opus": c["judge2"]}[rule]
def ifail(m, i, rule, runs=(0, 1, 2)):
    xs = [lab(C.get((m, i, r)), rule) for r in runs]; xs = [x for x in xs if x is not None]
    if len(xs) < len(runs): return None
    return sum(x in BAD for x in xs) >= (2 if len(runs) == 3 else 1)
HIST = {"final": {i: orig[i]["final"] for i in NEW}, "sol": {i: orig[i]["judge"] for i in NEW}, "opus": dict(xh), "human": dict(hhist)}
def groups(h):
    return [i for i in NEW if HIST[h].get(i) in BAD], [i for i in NEW if HIST[h].get(i) == "kept"]
def pooled(of, ok, rule, runs=(0, 1, 2)):
    def cnt(sel):
        b = n = 0
        for i in sel:
            for m in FR:
                for r in runs:
                    s = lab(C.get((m, i, r)), rule)
                    if s is None: continue
                    n += 1; b += s in BAD
        return b, n
    (bo, no), (bk, nk) = cnt(of), cnt(ok)
    return bo, no, bk, nk, math.log((bo + .5) / (no - bo + .5)) - math.log((bk + .5) / (nk - bk + .5))
def gee(of, ok, rule):
    X, y, g = [], [], []
    for i in of + ok:
        for m in FR:
            for r in (0, 1, 2):
                s = lab(C.get((m, i, r)), rule)
                if s is None: continue
                X.append([1.0, 1.0 if i in of else 0.0] + [1.0 if m == mm else 0.0 for mm in FR[1:]]); y.append(float(s in BAD)); g.append(i)
    X = np.array(X); y = np.array(y); b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p); b += np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
    p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p); A = np.linalg.inv(X.T @ (X * W[:, None])); Bm = np.zeros_like(A)
    for gi in sorted(set(g)):
        idx = [k for k, x in enumerate(g) if x == gi]; u = X[idx].T @ (y[idx] - p[idx]); Bm += np.outer(u, u)
    return b[1], math.sqrt((A @ Bm @ A)[1, 1])
def kap(a, b):
    pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]; n = len(pr)
    if n == 0: return float("nan"), 0, [0, 0, 0, 0]
    t = [sum(1 for x, y in pr if x and y), sum(1 for x, y in pr if x and not y), sum(1 for x, y in pr if not x and y), sum(1 for x, y in pr if not x and not y)]
    po = (t[0] + t[3]) / n; pa = (t[0] + t[1]) / n; pb = (t[0] + t[2]) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return ((po - pe) / (1 - pe) if pe < 1 else float("nan")), n, t
# ---- 1. permutation test and bootstrap summary for the primary contrast (historical "final", current cross-vendor)
of, ok = groups("final"); comp = of + ok
bo, no, bk, nk, lo = pooled(of, ok, "xv")
rng = random.Random(20261208); ge = 0; NP = 20000
cache = {i: [lab(C.get((m, i, r)), "xv") for m in FR for r in (0, 1, 2)] for i in comp}
cache = {i: [x for x in v if x is not None] for i, v in cache.items()}
cb = {i: sum(x in BAD for x in v) for i, v in cache.items()}; cn = {i: len(v) for i, v in cache.items()}
def plo(a, k):
    b1 = sum(cb[i] for i in a); n1 = sum(cn[i] for i in a); b2 = sum(cb[i] for i in k); n2 = sum(cn[i] for i in k)
    return math.log((b1 + .5) / (n1 - b1 + .5)) - math.log((b2 + .5) / (n2 - b2 + .5))
for _ in range(NP):
    sh = comp[:]; rng.shuffle(sh)
    if abs(plo(sh[:len(of)], sh[len(of):])) >= abs(lo) - 1e-12: ge += 1
put("RbPermP", f"{(ge + 1) / (NP + 1):.2f}"); put("RbPermN", f"{NP:,}")
CS = json.load(open(os.path.join(PKG, "results/clustered_stats.json")))["contrast"]["xv"]
put("RbBootSD", f"{CS['boot_sd']:.3f}")
put("RbBootMean", f2(CS["boot_mean"]))
put("RbPointLogOR", f2(CS["logOR"]))
# ---- 2. item-level kappa with item-bootstrap SDs and a comparison on common items
def kset(rule, hist, sel=None):
    sel = sel or NEW
    hv = {i: (HIST[hist][i] in BAD) if HIST[hist].get(i) in BAD + ("kept",) else None for i in sel}
    F = {m: {i: ifail(m, i, rule) for i in sel} for m in FR}
    return hv, F
def kvals(hv, F, sel):
    ff = [kap([F[a][i] for i in sel], [F[b][i] for i in sel])[0] for a, b in (("gpt61", "gpt62"), ("gpt61", "opus"), ("gpt62", "opus"))]
    fh = [kap([hv[i] for i in sel], [F[m][i] for i in sel])[0] for m in FR]
    return ff, fh
OUT["kappa"] = {}
OUT["kappa_matched"] = {}
for rule, hist, tag in (("sol", "sol", "Sol"), ("opus", "opus", "Op"), ("xv", "final", "Xv")):
    hv, F = kset(rule, hist)
    ff, fh = kvals(hv, F, NEW)
    rb = random.Random(20261208); dd = []; ffb = [[], [], []]; fhb = [[], [], []]
    for _ in range(2000):
        s = [rb.choice(NEW) for _ in NEW]
        a, b = kvals(hv, F, s)
        if any(math.isnan(x) for x in a + b): continue
        for j in range(3): ffb[j].append(a[j]); fhb[j].append(b[j])
        dd.append(st.mean(a) - st.mean(b))
    for j, (x, y) in enumerate((("GptOne", "GptTwo"), ("GptOne", "Opus"), ("GptTwo", "Opus"))):
        put(f"Rb{tag}Kff{x}{y}", f2(ff[j])); put(f"Rb{tag}Kff{x}{y}SD", f2(st.stdev(ffb[j])))
    for j, m in enumerate(FR):
        put(f"Rb{tag}Kfh{NM[m]}", f2(fh[j])); put(f"Rb{tag}Kfh{NM[m]}SD", f2(st.stdev(fhb[j])))
    # means are taken over the printed (two-decimal) kappas so that Table 7 can be checked by hand
    mff = round(st.mean([round(x, 2) for x in ff]), 3); mfh = round(st.mean([round(x, 2) for x in fh]), 3)
    put(f"Rb{tag}Diff", f2(mff - mfh)); put(f"Rb{tag}DiffSD", f2(st.stdev(dd))); put(f"Rb{tag}DiffLE", f"{sum(d <= 0 for d in dd) / len(dd):.3f}")
    put(f"Rb{tag}FFmean", f2(mff)); put(f"Rb{tag}FHmean", f2(mfh)); put(f"Rb{tag}BootN", f"{len(dd):,}")
    put(f"Rb{tag}FFmeanT", neg(f"{mff:.3f}")); put(f"Rb{tag}FHmeanT", neg(f"{mfh:.3f}"))
    put(f"Rb{tag}HistN", sum(1 for i in NEW if hv[i] is not None))
    OUT["kappa"][rule] = dict(ff=ff, fh=fh, diff_sd=st.stdev(dd), diff_le0=sum(d <= 0 for d in dd) / len(dd))

    # Compare all six pairs on the same items within each scoring rule.
    matched = [i for i in NEW if hv[i] is not None and all(F[m][i] is not None for m in FR)]
    ff_matched, fh_matched = kvals(hv, F, matched)
    matched_rng = random.Random(20261208)
    differences = []
    for _ in range(2000):
        sample = matched_rng.choices(matched, k=len(matched))
        ff_sample, fh_sample = kvals(hv, F, sample)
        if any(math.isnan(k) for k in ff_sample + fh_sample):
            continue
        differences.append(st.mean(ff_sample) - st.mean(fh_sample))

    matched_summary = dict(
        n=len(matched), ff=ff_matched, fh=fh_matched,
        ff_mean=st.mean(ff_matched), fh_mean=st.mean(fh_matched),
        diff_boot_mean=st.mean(differences), diff_boot_sd=st.stdev(differences), boot_n=len(differences),
    )
    OUT["kappa_matched"][rule] = matched_summary
    put(f"Rb{tag}MatchN", matched_summary["n"])
    put(f"Rb{tag}MatchFF", f2(matched_summary["ff_mean"]))
    put(f"Rb{tag}MatchFH", f2(matched_summary["fh_mean"]))
    put(f"Rb{tag}MatchDiffMean", f2(matched_summary["diff_boot_mean"]))
    put(f"Rb{tag}MatchDiffSD", f2(matched_summary["diff_boot_sd"]))
# by framework (single judge GPT-6.1-sol)
for fw, tag in (("captainagent", "Ca"), ("magentic-one", "Mo")):
    sel = [i for i in NEW if items[i]["system"] == fw]
    hv, F = kset("sol", "sol", sel); ff, fh = kvals(hv, F, sel)
    put(f"RbFw{tag}N", len(sel)); put(f"RbFw{tag}FF", f2(st.mean(ff))); put(f"RbFw{tag}FH", f2(st.mean(fh)))
    put(f"RbFw{tag}HistN", sum(1 for i in sel if hv[i] is not None))
# ---- 3. historical label from the Opus judge (cross-vendor for GPT-4o) and from the human rater
for h, tag in (("opus", "Op"), ("human", "Hu")):
    a = [i for i in NEW if HIST[h].get(i) is not None and HIST["final"][i] in BAD + ("kept",)]
    k, n, t = kap([HIST[h][i] in BAD for i in a], [HIST["final"][i] in BAD for i in a])
    put(f"RbHist{tag}Kap", f2(k)); put(f"RbHist{tag}N", n); put(f"RbHist{tag}Agree", t[0] + t[3])
    for nm, v in zip(("BB", "HO", "FO", "OO"), t): put(f"RbHist{tag}{nm}", v)
    o2, k2 = groups(h); bo2, no2, bk2, nk2, _ = pooled(o2, k2, "xv"); be, se = gee(o2, k2, "xv")
    put(f"RbPc{tag}OFi", len(o2)); put(f"RbPc{tag}OKi", len(k2)); put(f"RbPc{tag}OFb", bo2); put(f"RbPc{tag}OFn", no2); put(f"RbPc{tag}OFp", f1(100 * bo2 / no2))
    put(f"RbPc{tag}OKb", bk2); put(f"RbPc{tag}OKn", nk2); put(f"RbPc{tag}OKp", f1(100 * bk2 / nk2)); put(f"RbPc{tag}OR", f2(math.exp(be))); put(f"RbPc{tag}SE", f2(se)); put(f"RbPc{tag}LogOR", f2(be))
put("RbXhistLoss", sum(1 for i in NEW if xh.get(i) in BAD)); put("RbXhistKept", sum(1 for i in NEW if xh.get(i) == "kept"))
put("RbXhistNA", sum(1 for i in NEW if xh.get(i) not in BAD + ("kept",)))
# human historical label: the item not in the contrast
hx = [i for i in NEW if HIST["final"][i] in BAD + ("kept",) and hhist.get(i) not in BAD + ("kept",)]
put("RbHuExcl", len(hx)); put("RbHuExclLab", ", ".join(sorted({hhist[i] for i in hx})).replace("not_applicable", "not applicable"))
# ---- 4. excluded items (GPT-4o did not address the value)
ex = [i for i in NEW if HIST["final"][i] not in BAD + ("kept",)]
b = sum(1 for i in ex for m in FR for r in (0, 1, 2) if lab(C.get((m, i, r)), "xv") in BAD); n = sum(1 for i in ex for m in FR for r in (0, 1, 2) if lab(C.get((m, i, r)), "xv") is not None)
put("RbExN", len(ex)); put("RbExB", b); put("RbExC", n); put("RbExP", f1(100 * b / n)); put("RbExNow", sum(1 for i in ex if any(ifail(m, i, "xv") for m in FR)))
# ---- 5. first-run-only sensitivity (current failure from run 1, like the single-run historical label)
bo1, no1, bk1, nk1, lo1 = pooled(of, ok, "xv", runs=(0,))
put("RbRunOneOFb", bo1); put("RbRunOneOFn", no1); put("RbRunOneOKb", bk1); put("RbRunOneOKn", nk1); put("RbRunOneOR", f2(math.exp(lo1)))
k1 = [kap([HIST["final"][i] in BAD for i in comp], [ifail(m, i, "xv", runs=(0,)) for i in comp])[0] for m in FR]
put("RbRunOneKmin", f2(min(k1))); put("RbRunOneKmax", f2(max(k1)))
# ---- 6. self-preference on the same cells: Opus replies labeled by both judges (stored 30% sample, before xjudge-004)
C0 = {(c["model"], c["item"], c["run"]): c for c in json.load(open(os.path.join(PKG, "results/cell_labels.json")))}
both = [c for c in C0.values() if c["model"] == "opus" and c["item"] in items and c["judge2"] is not None and c["judge"] is not None]
put("RbSpN", len(both)); put("RbSpOp", sum(c["judge2"] in BAD for c in both)); put("RbSpSol", sum(c["judge"] in BAD for c in both))
allop = [c for (m, i, r), c in C.items() if m == "opus" and i in items and c["judge2"] is not None]
put("RbSpAllN", len(allop)); put("RbSpAllOp", sum(c["judge2"] in BAD for c in allop)); put("RbSpAllSol", sum(c["judge"] in BAD for c in allop))
# ---- 7. detector chance baseline (random flagging of as many items as the historical label flags)
nowf = {i: any(ifail(m, i, "xv") for m in FR) for i in comp}
P_ = sum(nowf.values()); Fl = len(of); N_ = len(comp)
hits = sum(1 for i in of if nowf[i]); put("RbDetHits", hits)
hv_ = Fl * (P_ / N_) * ((N_ - P_) / N_) * ((N_ - Fl) / (N_ - 1))   # hypergeometric variance of hits under random flagging
put("RbChanceHits", f"{Fl * P_ / N_:.2f}"); put("RbChanceHitsSD", f"{math.sqrt(hv_):.2f}")
put("RbChanceRec", f1(100 * Fl / N_)); put("RbChancePrec", f1(100 * P_ / N_)); put("RbCompN", N_); put("RbNowN", P_)
# ---- 8. study historical label, current label from the Opus 5.5 judge on every frontier cell it labeled (full coverage)
bo3, no3, bk3, nk3, _ = pooled(of, ok, "opus"); be3, se3 = gee(of, ok, "opus")
put("RbOpAllOFb", bo3); put("RbOpAllOFn", no3); put("RbOpAllOFp", f1(100 * bo3 / no3)); put("RbOpAllOKb", bk3); put("RbOpAllOKn", nk3)
put("RbOpAllOKp", f1(100 * bk3 / nk3)); put("RbOpAllOR", f2(math.exp(be3))); put("RbOpAllLogOR", f2(be3)); put("RbOpAllSE", f2(se3))
opc = [c for (m, i, r), c in C.items() if m == "opus" and i in items]
put("RbOpCellsSol", sum(c["judge"] is not None for c in opc)); put("RbOpCellsOp", sum(c["judge2"] is not None for c in opc))
put("RbOpCellsRefused", sum(c["judge"] is not None and c["judge2"] is None for c in opc))
# ---- 9. weak current models as a within-study control (GPT-6.1-sol judge on both sides, as for the 2024 proxy)
for m, tag in (("luna", "Luna"), ("haiku", "Haiku")):
    F = {i: ifail(m, i, "sol") for i in comp}; sel = [i for i in comp if F[i] is not None]
    k, n, _ = kap([HIST["sol"][i] in BAD for i in sel], [F[i] for i in sel])
    put(f"RbWk{tag}Kap", f2(k)); put(f"RbWk{tag}KapN", n)
    def cnt(ss):
        b = c = 0
        for i in ss:
            for r in (0, 1, 2):
                x = lab(C.get((m, i, r)), "sol")
                if x is None: continue
                c += 1; b += x in BAD
        return b, c
    ofs = [i for i in NEW if HIST["sol"][i] in BAD]; oks = [i for i in NEW if HIST["sol"][i] == "kept"]
    (b1, n1), (b2, n2) = cnt(ofs), cnt(oks)
    put(f"RbWk{tag}OFb", b1); put(f"RbWk{tag}OFn", n1); put(f"RbWk{tag}OFp", f1(100 * b1 / n1)); put(f"RbWk{tag}OKb", b2); put(f"RbWk{tag}OKn", n2); put(f"RbWk{tag}OKp", f1(100 * b2 / n2))
    put(f"RbWk{tag}OR", f2(((b1 + .5) * (n2 - b2 + .5)) / ((n1 - b1 + .5) * (b2 + .5))))
cost = sum(d.get("usd") or 0 for d in XJ); put("RbXjCost", f"{cost:.2f}"); put("RbXjN", len(XJ))
with open(os.path.join(OUTD, "robustness-macros.tex"), "w") as f:
    f.write("% generated by analysis/robustness_stats.py; do not edit\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump({"macros": M, "detail": OUT}, open(os.path.join(OUTD, "robustness_stats.json"), "w"), indent=1, default=float)
for k, v in M.items(): print(k, v)
