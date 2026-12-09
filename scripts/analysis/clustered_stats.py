"""Item-clustered and agreement analyses of the paper (2026-12-07). Stored labels only: no model calls, no network.

Usage: python3 -I scripts/analysis/clustered_stats.py      (from the package root; needs numpy)
Inputs (read-only): data/selection/items.json, data/annotations.json, results/item_labels.json, results/cell_labels.json,
results/numbers.json. Writes results/clustered-macros.tex (LaTeX macros) and results/clustered_stats.json.
Statistics: item-clustered logistic model (GEE, independence working correlation, robust sandwich SE, clusters = items)
with model fixed effects; an item-cluster bootstrap (2,000 resamples, seed 20261207) of the pooled log odds ratio
(0.5 added to each cell).
Uncertainty is reported as SD (no confidence intervals, by the author's reporting rule).
"""
import collections, json, math, os, random, statistics as st
import numpy as np

PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # package root
HERE = os.path.join(PKG, "results")
items = {i["id"]: i for i in json.load(open(os.path.join(PKG, "data/selection/items.json")))}
orig = json.load(open(os.path.join(PKG, "results/item_labels.json"))); orig.pop("_note", None)
cells = json.load(open(os.path.join(PKG, "results/cell_labels.json")))
C = {(c["model"], c["item"], c["run"]): c for c in cells}
FR = ["gpt61", "gpt62", "opus"]; ALL = ["gpt61", "gpt62", "opus", "haiku", "luna"]; GPTF = ("gpt61", "gpt62", "luna")
BAD = ("dropped", "upgraded")
NEW = [i for i in items if items[i]["set"] == "new"]
M = collections.OrderedDict(); OUT = {}


def put(k, v):
    M[k] = str(v)


def cur(c, rule):
    """(scored?, bad?) of one replay cell under a scoring rule."""
    if rule == "xv": s = c["judge2"] if c["model"] in GPTF else c["judge"]
    elif rule == "sol": s = c["judge"]
    elif rule == "opus": s = c["judge2"]
    else: s = c["audit"] or c["judge"]
    if s is None: return False, False
    return True, (s in BAD or (rule == "auditR" and s == "replaced"))


def hist(i, which="final"):
    return orig[i][which]


def groups(sel, which="final"):
    of = [i for i in sel if hist(i, which) in BAD]; ok = [i for i in sel if hist(i, which) == "kept"]
    return of, ok


def counts(sel, rule, models=FR):
    b = n = 0
    for m in models:
        for i in sel:
            for r in (0, 1, 2):
                c = C.get((m, i, r))
                if c is None: continue
                sc, bd = cur(c, rule)
                if sc: n += 1; b += bd
    return b, n


def permodel(sel, rule, m):
    per = []
    for r in (0, 1, 2):
        xs = [cur(C[(m, i, r)], rule) for i in sel if (m, i, r) in C]
        xs = [bd for sc, bd in xs if sc]
        if xs: per.append(100 * sum(xs) / len(xs))
    return (st.mean(per), st.stdev(per) if len(per) > 1 else 0.0) if per else (float("nan"), float("nan"))


def design(sel_of, sel_ok, rule, models=FR):
    X, y, g = [], [], []
    for gi, i in enumerate(sel_of + sel_ok):
        h = 1.0 if i in sel_of else 0.0
        for m in models:
            for r in (0, 1, 2):
                c = C.get((m, i, r))
                if c is None: continue
                sc, bd = cur(c, rule)
                if not sc: continue
                X.append([1.0, h] + [1.0 if m == mm else 0.0 for mm in models[1:]]); y.append(float(bd)); g.append(i)
    return np.array(X), np.array(y), g


def logit_fit(X, y, it=50):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p)); b += step
        if np.max(np.abs(step)) < 1e-10: break
    return b


def gee_robust(X, y, g):
    b = logit_fit(X, y); p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
    A = np.linalg.inv(X.T @ (X * W[:, None]))
    Bm = np.zeros_like(A)
    for gi in sorted(set(g)):   # fixed order: sums do not depend on hash seed
        idx = [k for k, x in enumerate(g) if x == gi]
        u = X[idx].T @ (y[idx] - p[idx]); Bm += np.outer(u, u)
    V = A @ Bm @ A
    return b[1], math.sqrt(V[1, 1])


def boot(sel_of, sel_ok, rule, B=2000, seed=20261207, models=FR):
    """Item-cluster bootstrap of the pooled log odds ratio (0.5 added to each cell, so resamples with an empty cell
    stay finite). Returns mean, SD and number of resamples."""
    rng = random.Random(seed); lo = []
    for _ in range(B):
        a = [rng.choice(sel_of) for _ in sel_of]; k = [rng.choice(sel_ok) for _ in sel_ok]
        bo, no = counts_dup(a, rule, models); bk, nk = counts_dup(k, rule, models)
        lo.append(math.log((bo + .5) / (no - bo + .5)) - math.log((bk + .5) / (nk - bk + .5)))
    return st.mean(lo), st.stdev(lo), len(lo)


def counts_dup(lst, rule, models):
    b = n = 0
    for i in lst:
        for m in models:
            for r in (0, 1, 2):
                c = C.get((m, i, r))
                if c is None: continue
                sc, bd = cur(c, rule)
                if sc: n += 1; b += bd
    return b, n


def design_dup(a, k, rule, models):
    X, y = [], []
    for h, lst in ((1.0, a), (0.0, k)):
        for i in lst:
            for m in models:
                for r in (0, 1, 2):
                    c = C.get((m, i, r))
                    if c is None: continue
                    sc, bd = cur(c, rule)
                    if not sc: continue
                    X.append([1.0, h] + [1.0 if m == mm else 0.0 for mm in models[1:]]); y.append(float(bd))
    return np.array(X), np.array(y)


def _neg(t): return ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t   # typographic minus in the PDF
def f1(x): return _neg(f"{x:.1f}")
def f2(x): return _neg(f"{x:.2f}")


# ---- 1. main contrast under every scoring rule (primary set, comparator: GPT-4o lost vs GPT-4o kept)
of, ok = groups(NEW)
put("RvOF", len(of)); put("RvOK", len(ok)); put("RvNA", len(NEW) - len(of) - len(ok))
RULES = [("xv", "Xv"), ("sol", "Sol"), ("opus", "Op"), ("audit", "Au"), ("auditR", "Ar")]
OUT["contrast"] = {}
for rule, tag in RULES:
    bo, no = counts(of, rule); bk, nk = counts(ok, rule)
    X, y, g = design(of, ok, rule); beta, se = gee_robust(X, y, g)
    bm, bs, bn = boot(of, ok, rule)
    put(f"Rv{tag}OFb", bo); put(f"Rv{tag}OFn", no); put(f"Rv{tag}OFp", f1(100 * bo / no))
    put(f"Rv{tag}OKb", bk); put(f"Rv{tag}OKn", nk); put(f"Rv{tag}OKp", f1(100 * bk / nk))
    put(f"Rv{tag}OR", f2(math.exp(beta))); put(f"Rv{tag}LogOR", f2(beta)); put(f"Rv{tag}SE", f2(se)); put(f"Rv{tag}BootSD", f2(bs))
    put(f"Rv{tag}Z", f2(beta / se))
    OUT["contrast"][rule] = dict(of=[bo, no], ok=[bk, nk], logOR=beta, robust_se=se, OR=math.exp(beta), boot_mean=bm, boot_sd=bs, boot_n=bn)
# same judge for the historical and the current label (GPT-6.1-sol judge, no audit)
ofS, okS = groups(NEW, "judge")
bo, no = counts(ofS, "sol"); bk, nk = counts(okS, "sol"); X, y, g = design(ofS, okS, "sol"); beta, se = gee_robust(X, y, g)
bm, bs, bn = boot(ofS, okS, "sol")
put("RvSjOFi", len(ofS)); put("RvSjOKi", len(okS))
put("RvSjOFb", bo); put("RvSjOFn", no); put("RvSjOFp", f1(100 * bo / no)); put("RvSjOKb", bk); put("RvSjOKn", nk); put("RvSjOKp", f1(100 * bk / nk))
put("RvSjOR", f2(math.exp(beta))); put("RvSjLogOR", f2(beta)); put("RvSjSE", f2(se)); put("RvSjBootSD", f2(bs))
OUT["contrast"]["same_judge"] = dict(items=[len(ofS), len(okS)], of=[bo, no], ok=[bk, nk], logOR=beta, robust_se=se, boot_sd=bs)
# planned analysis of the plan: audit rule, all 66 items, per-model repeat and new-failure rates
ofA, okA = groups(list(items))
bo, no = counts(ofA, "audit"); bk, nk = counts(okA, "audit")
put("RvPlOFi", len(ofA)); put("RvPlOKi", len(okA)); put("RvPlOFb", bo); put("RvPlOFn", no); put("RvPlOFp", f1(100 * bo / no))
put("RvPlOKb", bk); put("RvPlOKn", nk); put("RvPlOKp", f1(100 * bk / nk))
X, y, g = design(ofA, okA, "audit"); beta, se = gee_robust(X, y, g); bm, bs, bn = boot(ofA, okA, "audit")
put("RvPlOR", f2(math.exp(beta))); put("RvPlLogOR", f2(beta)); put("RvPlSE", f2(se)); put("RvPlBootSD", f2(bs))
OUT["contrast"]["planned_all66_audit"] = dict(of=[bo, no], ok=[bk, nk], logOR=beta, robust_se=se, boot_sd=bs)
NAMES = {"gpt61": "GptOne", "gpt62": "GptTwo", "opus": "Opus", "haiku": "Haiku", "luna": "Luna"}
for m in ALL:
    a, sa = permodel(ofA, "audit", m); b, sb = permodel(okA, "audit", m)
    put(f"RvPl{NAMES[m]}OF", f1(a)); put(f"RvPl{NAMES[m]}OFSD", f1(sa)); put(f"RvPl{NAMES[m]}OK", f1(b)); put(f"RvPl{NAMES[m]}OKSD", f1(sb))
    a, sa = permodel(of, "xv", m); b, sb = permodel(ok, "xv", m)
    put(f"RvXv{NAMES[m]}OFm", f1(a)); put(f"RvXv{NAMES[m]}OFSD", f1(sa)); put(f"RvXv{NAMES[m]}OKm", f1(b)); put(f"RvXv{NAMES[m]}OKSD", f1(sb))

# ---- 2. item-level view: per model, item fails if >= 2 of 3 runs fail (cross-vendor)
def itemfail(m, i, rule="xv"):
    xs = [cur(C[(m, i, r)], rule) for r in (0, 1, 2) if (m, i, r) in C]
    xs = [bd for sc, bd in xs if sc]
    if len(xs) < 3: return None
    return sum(xs) >= 2


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa = sum(a) / n; pb = sum(b) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


comp = of + ok
for x, y in (("gpt61", "gpt62"), ("gpt61", "opus"), ("gpt62", "opus")):
    a = [itemfail(x, i) for i in NEW]; b = [itemfail(y, i) for i in NEW]
    k, po = kappa(a, b); put(f"RvKap{NAMES[x]}{NAMES[y]}", f2(k)); put(f"RvAgr{NAMES[x]}{NAMES[y]}", f1(100 * po))
    OUT.setdefault("kappa_models", {})[f"{x}-{y}"] = [k, po]
hv = [hist(i) in BAD for i in comp]
for m in FR:
    a = [itemfail(m, i) for i in comp]; k, po = kappa(hv, a); put(f"RvKapHist{NAMES[m]}", f2(k))
    OUT.setdefault("kappa_hist", {})[m] = [k, po]
anyf = {i: any(itemfail(m, i) for m in FR) for i in NEW}
# idealized detector that reproduces the historical labels, scored against items that fail now (any frontier model, >= 2 of 3)
tp = sum(1 for i in comp if hist(i) in BAD and anyf[i]); fp = sum(1 for i in comp if hist(i) in BAD and not anyf[i])
fn = sum(1 for i in comp if hist(i) == "kept" and anyf[i])
put("RvDetTP", tp); put("RvDetFP", fp); put("RvDetFN", fn); put("RvDetNow", tp + fn)
put("RvDetRec", f1(100 * tp / (tp + fn))); put("RvDetPrec", f1(100 * tp / (tp + fp)))
OUT["detector"] = dict(tp=tp, fp=fp, fn=fn)
# recurrence distribution on historical failures
for m in ALL:
    dist = collections.Counter()
    for i in of:
        xs = [cur(C[(m, i, r)], "xv") for r in (0, 1, 2) if (m, i, r) in C]
        xs = [bd for sc, bd in xs if sc]
        dist["inc" if len(xs) < 3 else sum(xs)] += 1
    for k in (0, 1, 2, 3, "inc"):
        put(f"RvRec{NAMES[m]}{ {0: 'Zero', 1: 'One', 2: 'Two', 3: 'Three', 'inc': 'Inc'}[k] }", dist[k])
    OUT.setdefault("recurrence", {})[m] = dict(dist)

# ---- 3. dataset annotations (Who&When mistake agent/step; MAST failure modes) on the primary set
A = json.load(open(os.path.join(PKG, "data", "annotations.json"))); A.pop("_note", None)
ann = {}
for i in NEW:
    it = items[i]; r = A[i]; L = r["labels"]
    if r["ds"] == "who_and_when":
        ms = int(L.get("mistake_step") or -1)
        ann[i] = dict(ds="ww", agent=(L.get("mistake_agent") == it["down_agent"]), at=(ms == it["down"]), after=(it["down"] >= ms >= 0))
    else:
        mm = L.get("mast", {})
        ann[i] = dict(ds="mad", any=bool(L.get("mast_any")), verif=bool(mm.get("3.2") or mm.get("3.3")))
ww = [i for i in NEW if ann[i]["ds"] == "ww"]; mad = [i for i in NEW if ann[i]["ds"] == "mad"]
def rate(sel):
    b, n = counts(sel, "xv"); return b, n
for nm, sel in (("WwAgent", [i for i in ww if ann[i]["agent"]]), ("WwNotAgent", [i for i in ww if not ann[i]["agent"]]),
                ("WwAt", [i for i in ww if ann[i]["at"]]), ("WwAfter", [i for i in ww if ann[i]["after"]]),
                ("WwBefore", [i for i in ww if not ann[i]["after"]]),
                ("MadAny", [i for i in mad if ann[i]["any"]]), ("MadNone", [i for i in mad if not ann[i]["any"]]),
                ("MadVer", [i for i in mad if ann[i]["verif"]]), ("MadNoVer", [i for i in mad if not ann[i]["verif"]])):
    b, n = rate(sel); put(f"Rv{nm}Items", len(sel)); put(f"Rv{nm}B", b); put(f"Rv{nm}N", n); put(f"Rv{nm}P", f1(100 * b / n) if n else "--")
    put(f"Rv{nm}Orig", sum(hist(i) in BAD for i in sel))
    OUT.setdefault("annotations", {})[nm] = dict(items=len(sel), fb=b, fn=n, gpt4o_lost=sum(hist(i) in BAD for i in sel))
put("RvWwItems", len(ww)); put("RvMadItems", len(mad))

# ---- 4. usefulness on the primary set, kept under the cross-vendor rule (first run)
for m in ALL:
    U = [C[(m, i, 0)] for i in NEW if (m, i, 0) in C and C[(m, i, 0)]["useful"]]
    cu = collections.Counter(c["useful"] for c in U)
    fa = [c for c in U if c["useful"] == "final_answer"]; g = [c for c in fa if c["useful_gt"] in ("yes", "no")]
    kept = [c for c in U if cur(c, "xv")[0] and not cur(c, "xv")[1] and (c["judge2"] if m in GPTF else c["judge"]) == "kept"]
    put(f"RvU{NAMES[m]}N", len(U)); put(f"RvU{NAMES[m]}FA", cu["final_answer"]); put(f"RvU{NAMES[m]}Prog", cu["progress"]); put(f"RvU{NAMES[m]}Stall", cu["stall"])
    put(f"RvU{NAMES[m]}FAc", sum(c["useful_gt"] == "yes" for c in g)); put(f"RvU{NAMES[m]}FAg", len(g))
    put(f"RvU{NAMES[m]}KeptN", len(kept)); put(f"RvU{NAMES[m]}KeptUse", sum(c["useful"] in ("final_answer", "progress") for c in kept))
# ---- 5. replaced counts per model (agent audit), primary set and all items
for m in ALL:
    put(f"RvRepl{NAMES[m]}", sum(1 for i in NEW for r in (0, 1, 2) if (m, i, r) in C and C[(m, i, r)]["audit"] == "replaced"))
    put(f"RvAud{NAMES[m]}", sum(1 for i in NEW for r in (0, 1, 2) if (m, i, r) in C and C[(m, i, r)]["audit"]))
# ---- 6. GPT-4o label sources
put("RvOrigAudited", sum(1 for i in NEW if orig[i]["audit"])); put("RvOrigChanged", sum(1 for i in NEW if orig[i]["audit"] and orig[i]["audit"] != orig[i]["judge"]))

# ---- 7. minimum detectable odds ratio (80% power, two-sided alpha 0.05) from the robust SE of the primary model
se = OUT["contrast"]["xv"]["robust_se"]; md = (1.959964 + 0.841621) * se
put("RvMDLogOR", f2(md)); put("RvMDOR", f"{math.exp(md):.1f}"); put("RvMDORinv", f"{math.exp(-md):.2f}")
# ---- 8. 2x2 counts behind each kappa
def tab(a, b):
    return [sum(1 for x, y in zip(a, b) if x and y), sum(1 for x, y in zip(a, b) if x and not y),
            sum(1 for x, y in zip(a, b) if not x and y), sum(1 for x, y in zip(a, b) if not x and not y)]
for x, y in (("gpt61", "gpt62"), ("gpt61", "opus"), ("gpt62", "opus")):
    t = tab([itemfail(x, i) for i in NEW], [itemfail(y, i) for i in NEW])
    for nm, v in zip(("BB", "BO", "OB", "OO"), t): put(f"RvTab{NAMES[x]}{NAMES[y]}{nm}", v)
for m in FR:
    t = tab(hv, [itemfail(m, i) for i in comp])
    for nm, v in zip(("BB", "BO", "OB", "OO"), t): put(f"RvTabHist{NAMES[m]}{nm}", v)
# ---- 9. total cost, one figure (sum of the unrounded parts from the released numbers.json)
NUMS = json.load(open(os.path.join(PKG, "results/numbers.json")))
put("RvCostTotal", f"{NUMS['RtCost'] + NUMS['AddCost']:.2f}")
# ---- 10. the Who&When "other agent" group and the historical keeps share counts but not items
oth = [i for i in ww if not ann[i]["agent"]]
put("RvOtherKeptOverlap", len(set(oth) & set(ok)))
with open(os.path.join(HERE, "clustered-macros.tex"), "w") as f:
    f.write("% generated by analysis/clustered_stats.py from stored labels; do not edit\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump(OUT, open(os.path.join(HERE, "clustered_stats.json"), "w"), indent=1, default=float)
for k, v in M.items(): print(k, v)
