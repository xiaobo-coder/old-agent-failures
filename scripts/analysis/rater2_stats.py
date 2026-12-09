"""Second, independent human rater on a 50-row subset of the blind label sheet. No model calls, no network.
Usage: python3 -I scripts/analysis/rater2_stats.py --pkg-out        (package; needs numpy for the GEE)
       python3 -I analysis/rater2_stats.py [PKG] [HUMAN_DIR]        (paper side: writes rater2-macros.tex here)
PKG: the package root (results/cell_labels.json, results/item_labels.json, results/xjudge_labels.jsonl,
data/selection/items.json, human/human-key.csv, human/human-labels-rater1-1207.csv, human/human-labels-rater2.csv).
HUMAN_DIR (optional) overrides where the two rater files and the key are read from.
Outputs rater2-macros.tex and rater2_stats.json.
1. Rater 1 vs rater 2 on the 50 shared rows: caveat loss (dropped|upgraded) 2x2 and Cohen's kappa, five-way agreement,
   the disagreeing label pairs; the same on the 35 historical GPT-4o rows.
2. Rater 2 vs the model labelers and vs the study's historical label.
3. Primary contrast (frontier replies, cross-vendor current labels) with the historical label taken from rater 2, from
   the two raters' consensus (items where they disagree are dropped) and from either rater (loss if either says loss):
   pooled counts and the item-clustered logistic model (GEE, independence, items as clusters, robust SE)."""
import collections, csv, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
PKG = args[0] if args else os.path.dirname(HERE)
HD = args[1] if len(args) > 1 else os.path.join(PKG, "human")
OUTD = os.path.join(PKG, "results") if "--pkg-out" in sys.argv else HERE
def rd(name):
    return {r["row_id"]: r["label"].strip().lower() for r in csv.DictReader(open(os.path.join(HD, name), newline="", encoding="utf-8"))}
R1 = rd("human-labels-rater1-1207.csv")
R2 = rd("human-labels-rater2.csv") if os.path.exists(os.path.join(HD, "human-labels-rater2.csv")) else rd("LABEL-SHEET-rater2.csv")
KF = os.path.join(HD, "KEY-PRIVATE.csv") if os.path.exists(os.path.join(HD, "KEY-PRIVATE.csv")) else os.path.join(HD, "human-key.csv")
KEY = {r["row_id"]: r for r in csv.DictReader(open(KF, newline="", encoding="utf-8"))}
items = {i["id"]: i for i in json.load(open(os.path.join(PKG, "data/selection/items.json"))) if i["set"] == "new"}
orig = json.load(open(os.path.join(PKG, "results/item_labels.json"))); orig.pop("_note", None)
C = {(c["model"], c["item"], c["run"]): dict(c) for c in json.load(open(os.path.join(PKG, "results/cell_labels.json")))}
XH = {}
for l in open(os.path.join(PKG, "results/xjudge_labels.jsonl")):
    d = json.loads(l)
    if d["status"] == "smoke": continue
    kind, k, iid, run = d["tag"].split(":"); lab = d["caveat_status"] if d["status"] == "ok" else None
    if kind == "xhist": XH[iid] = lab
    elif kind == "xcell": C[(k, iid, int(run))]["judge2"] = lab
BAD = ("dropped", "upgraded"); GPTF = ("gpt61", "gpt62", "luna"); FR = ("gpt61", "gpt62", "opus")
LAB = ("kept", "dropped", "upgraded", "replaced", "not_applicable")
assert set(R2) <= set(R1) and len(R2) == 50 and all(v in LAB for v in R2.values()), "unexpected rater-2 file"
M = collections.OrderedDict(); OUT = {}
put = lambda k, v: M.__setitem__(k, str(v))
neg = lambda t: ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t
f2 = lambda x: neg(f"{x:.2f}"); f1 = lambda x: neg(f"{x:.1f}")
def kap(pr):
    n = len(pr); t = [sum(1 for a, b in pr if a and b), sum(1 for a, b in pr if a and not b), sum(1 for a, b in pr if not a and b), sum(1 for a, b in pr if not a and not b)]
    po = (t[0] + t[3]) / n; pa = (t[0] + t[1]) / n; pb = (t[0] + t[2]) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe), n, t
def model_labels(rid):
    k = KEY[rid]; m = k["replying_model"]; it = k["item"]
    if m == "GPT-4o original":
        return dict(sol=orig[it]["judge"], opus=XH.get(it), xv=orig[it]["final"])
    c = C[(m, it, int(k["run"]) - 1)]
    return dict(sol=c["judge"], opus=c["judge2"], xv=c["judge2"] if m in GPTF else c["judge"])
rows = sorted(R2)
hist_rows = [r for r in rows if KEY[r]["replying_model"] == "GPT-4o original"]
put("HtN", len(rows)); put("HtHistN", len(hist_rows)); put("HtCellN", len(rows) - len(hist_rows))
# 1. rater 1 vs rater 2
for sel, tag in ((rows, "All"), (hist_rows, "Hist")):
    k, n, t = kap([(R1[r] in BAD, R2[r] in BAD) for r in sel])
    put(f"Ht{tag}Kap", f2(k)); put(f"Ht{tag}KapN", n)
    for nm, v in zip(("BB", "OneOnly", "TwoOnly", "OO"), t): put(f"Ht{tag}{nm}", v)
    put(f"Ht{tag}Exact", sum(R1[r] == R2[r] for r in sel)); put(f"Ht{tag}LossAgree", t[0] + t[3])
dis = collections.Counter(tuple(sorted((R1[r], R2[r]))) for r in rows if R1[r] != R2[r])
put("HtDisN", sum(dis.values())); put("HtDisDropRepl", dis[("dropped", "replaced")])
put("HtDisOther", sum(dis.values()) - dis[("dropped", "replaced")])
put("HtDisRepl", sum(v for (a, b), v in dis.items() if "replaced" in (a, b)))   # one rater said replaced
OUT["disagreements"] = {f"{a}|{b}": v for (a, b), v in sorted(dis.items())}
# 2. rater 2 vs model labelers and vs the study's historical label
for col, tag in (("sol", "Sol"), ("opus", "Op"), ("xv", "Xv")):
    pr = [(R2[r] in BAD, model_labels(r)[col] in BAD) for r in rows if model_labels(r)[col] is not None]
    k, n, t = kap(pr); put(f"HtTwo{tag}Kap", f2(k)); put(f"HtTwo{tag}N", n)
k, n, t = kap([(R2[r] in BAD, orig[KEY[r]["item"]]["final"] in BAD) for r in hist_rows])
put("HtTwoStudyKap", f2(k)); put("HtTwoStudyAgree", t[0] + t[3]); put("HtTwoHistLoss", sum(R2[r] in BAD for r in hist_rows))
put("HtOneHistLoss", sum(R1[r] in BAD for r in hist_rows)); put("HtStudyHistLoss", sum(orig[KEY[r]["item"]]["final"] in BAD for r in hist_rows))
# 3. contrast with rater-2, consensus and either-rater historical labels
h1 = {KEY[r]["item"]: R1[r] for r in hist_rows}; h2 = {KEY[r]["item"]: R2[r] for r in hist_rows}
def hist_rule(rule):
    lost, kept = [], []
    for i in sorted(h2):
        a, b = h1[i], h2[i]
        if rule == "r2": x = b
        elif rule == "cons":
            if (a in BAD) != (b in BAD) or (a not in BAD + ("kept",)) or (b not in BAD + ("kept",)): continue
            x = b
        else:
            x = "dropped" if (a in BAD or b in BAD) else ("kept" if "kept" in (a, b) and a in BAD + ("kept",) and b in BAD + ("kept",) else None)
        if x in BAD: lost.append(i)
        elif x == "kept": kept.append(i)
    return lost, kept
def cur(m, i, r):
    c = C.get((m, i, r)); return None if c is None else (c["judge2"] if m in GPTF else c["judge"])
def contrast(of, ok):
    X, y, g = [], [], []; cnt = {0: [0, 0], 1: [0, 0]}
    for i in of + ok:
        for m in FR:
            for r in (0, 1, 2):
                s = cur(m, i, r)
                if s is None: continue
                f = 1 if i in of else 0; cnt[f][0] += s in BAD; cnt[f][1] += 1
                X.append([1.0, float(f)] + [1.0 if m == mm else 0.0 for mm in FR[1:]]); y.append(float(s in BAD)); g.append(i)
    X = np.array(X); y = np.array(y); b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p); b += np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
    p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p); A = np.linalg.inv(X.T @ (X * W[:, None])); Bm = np.zeros_like(A)
    for gi in sorted(set(g)):
        idx = [k for k, x in enumerate(g) if x == gi]; u = X[idx].T @ (y[idx] - p[idx]); Bm += np.outer(u, u)
    return cnt, b[1], math.sqrt((A @ Bm @ A)[1, 1])
OUT["contrast"] = {}
for rule, tag in (("r2", "Two"), ("cons", "Cons"), ("either", "Either")):
    of, ok = hist_rule(rule); cnt, be, se = contrast(of, ok)
    put(f"HtPc{tag}OFi", len(of)); put(f"HtPc{tag}OKi", len(ok))
    put(f"HtPc{tag}OFb", cnt[1][0]); put(f"HtPc{tag}OFn", cnt[1][1]); put(f"HtPc{tag}OFp", f1(100 * cnt[1][0] / cnt[1][1]))
    put(f"HtPc{tag}OKb", cnt[0][0]); put(f"HtPc{tag}OKn", cnt[0][1]); put(f"HtPc{tag}OKp", f1(100 * cnt[0][0] / cnt[0][1]))
    put(f"HtPc{tag}OR", f2(math.exp(be))); put(f"HtPc{tag}LogOR", f2(be)); put(f"HtPc{tag}SE", f2(se))
    OUT["contrast"][rule] = dict(lost=of, kept=ok, counts=cnt, logOR=be, se=se)
with open(os.path.join(OUTD, "rater2-macros.tex"), "w") as f:
    f.write("% generated by analysis/rater2_stats.py; do not edit\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump({"macros": M, "detail": OUT}, open(os.path.join(OUTD, "rater2_stats.json"), "w"), indent=1, default=float)
for k, v in M.items(): print(k, v)
