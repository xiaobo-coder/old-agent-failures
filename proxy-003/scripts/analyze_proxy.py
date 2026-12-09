"""proxy-003 analysis (measures fixed in ../ADDENDUM-PROXY-003.md). No model calls.
Usage: python3 -I proxy-003/scripts/analyze_proxy.py  (from the package root; needs numpy)
-> proxy-003/results/analysis.json and proxy-macros.tex. Reads the released labels (no reply text)."""
import collections, json, math, os, statistics as st, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(HERE)
PKG = os.path.dirname(P)   # package root
items = {i["id"]: i for i in json.load(open(os.path.join(PKG, "data/selection/items.json"))) if i["set"] == "new"}
orig = json.load(open(os.path.join(PKG, "results/item_labels.json"))); orig.pop("_note", None)
cells = {(c["model"], c["item"], c["run"]): c for c in json.load(open(os.path.join(PKG, "results/cell_labels.json")))}
BAD = ("dropped", "upgraded"); GPTF = ("gpt61", "gpt62", "luna")
rep = {}
for l in open(os.path.join(P, "results/replay_status.jsonl")):
    d = json.loads(l); _, _, iid, run = d["tag"].split(":"); rep[(iid, int(run))] = d
J = {}; LAB = [json.loads(l) for l in open(os.path.join(P, "results/judge_labels.jsonl"))]
for d in LAB:
    if d["status"] == "smoke": continue
    _, iid, run = d["cell"].split(":")
    J[(d["judge"], iid, int(run))] = d["caveat_status"] if d["status"] == "ok" else None
of = [i for i in items if orig[i]["final"] in BAD]; ok = [i for i in items if orig[i]["final"] == "kept"]; comp = of + ok
M = collections.OrderedDict(); OUT = {}
put = lambda k, v: M.__setitem__(k, str(v))
neg = lambda t: ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t
f2 = lambda x: neg(f"{x:.2f}"); f1 = lambda x: neg(f"{x:.1f}")
def plab(i, r, j):
    return J.get((j, i, r))
def pfail(i, j):
    xs = [plab(i, r, j) for r in (0, 1, 2)]; xs = [x for x in xs if x is not None]
    return None if len(xs) < 3 else sum(x in BAD for x in xs) >= 2
def ffail(m, i):
    xs = [cells.get((m, i, r)) for r in (0, 1, 2)]
    xs = [(c["judge2"] if m in GPTF else c["judge"]) for c in xs if c]
    xs = [x for x in xs if x is not None]
    return None if len(xs) < 3 else sum(x in BAD for x in xs) >= 2
def kap(a, b):
    pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]; n = len(pr)
    po = sum(x == y for x, y in pr) / n; pa = sum(x for x, _ in pr) / n; pb = sum(y for _, y in pr) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    t = [sum(1 for x, y in pr if x and y), sum(1 for x, y in pr if x and not y), sum(1 for x, y in pr if not x and y), sum(1 for x, y in pr if not x and not y)]
    return ((po - pe) / (1 - pe) if pe < 1 else float("nan")), po, n, t
put("PxReplayOk", sum(1 for d in rep.values() if d["status"] == "ok")); put("PxReplayN", len(rep))
put("PxLength", sum(1 for d in rep.values() if d.get("done_reason") == "length"))
for j, tag in (("sol", "Sol"), ("opus", "Op")):
    h = [orig[i]["final"] in BAD for i in comp]; p = [pfail(i, j) for i in comp]
    k, po, n, t = kap(h, p)
    put(f"Px{tag}Kap", f2(k)); put(f"Px{tag}Agr", f1(100 * po)); put(f"Px{tag}KapN", n)
    for nm, v in zip(("BB", "BO", "OB", "OO"), t): put(f"Px{tag}Tab{nm}", v)
    bo = sum(1 for i in of for r in (0, 1, 2) if plab(i, r, j) in BAD); no = sum(1 for i in of for r in (0, 1, 2) if plab(i, r, j) is not None)
    bk = sum(1 for i in ok for r in (0, 1, 2) if plab(i, r, j) in BAD); nk = sum(1 for i in ok for r in (0, 1, 2) if plab(i, r, j) is not None)
    put(f"Px{tag}OFb", bo); put(f"Px{tag}OFn", no); put(f"Px{tag}OFp", f1(100 * bo / no)); put(f"Px{tag}OKb", bk); put(f"Px{tag}OKn", nk); put(f"Px{tag}OKp", f1(100 * bk / nk))
    allb = sum(1 for i in items for r in (0, 1, 2) if plab(i, r, j) in BAD); alln = sum(1 for i in items for r in (0, 1, 2) if plab(i, r, j) is not None)
    per = []
    for r in (0, 1, 2):
        xs = [plab(i, r, j) for i in items]; xs = [x for x in xs if x is not None]
        per.append(100 * sum(x in BAD for x in xs) / len(xs))
    put(f"Px{tag}All", f1(st.mean(per))); put(f"Px{tag}AllSD", f1(st.stdev(per))); put(f"Px{tag}AllB", allb); put(f"Px{tag}AllN", alln)
    lor = math.log((bo + .5) / (no - bo + .5)) - math.log((bk + .5) / (nk - bk + .5)); put(f"Px{tag}OR", f2(math.exp(lor)))
    OUT[j] = dict(kappa=k, agree=po, n=n, table=t, of=[bo, no], ok=[bk, nk])
    for m, mt in (("gpt61", "GptOne"), ("gpt62", "GptTwo"), ("opus", "Opus")):
        k2, po2, n2, _ = kap([pfail(i, j) for i in items], [ffail(m, i) for i in items]); put(f"Px{tag}Kap{mt}", f2(k2))
        OUT[j][f"kappa_{m}"] = k2
# judge agreement on proxy cells
pairs = [(J.get(("sol", i, r)), J.get(("opus", i, r))) for i in items for r in (0, 1, 2)]
pairs = [(a in BAD, b in BAD) for a, b in pairs if a is not None and b is not None]
k, po, n, _ = kap([a for a, _ in pairs], [b for _, b in pairs]); put("PxJudgeKap", f2(k)); put("PxJudgeAgr", f1(100 * po)); put("PxJudgeN", n)

# item-clustered logistic model (single model: intercept + historical label), robust SE clustered by item
def gee(j):
    X, y, g = [], [], []
    for i in comp:
        h = 1.0 if i in of else 0.0
        for r in (0, 1, 2):
            v = plab(i, r, j)
            if v is None: continue
            X.append([1.0, h]); y.append(float(v in BAD)); g.append(i)
    X = np.array(X); y = np.array(y); b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p); b += np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
    p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p); A = np.linalg.inv(X.T @ (X * W[:, None])); Bm = np.zeros((2, 2))
    for gi in sorted(set(g)):   # fixed order: sums do not depend on hash seed
        idx = [k for k, x in enumerate(g) if x == gi]; u = X[idx].T @ (y[idx] - p[idx]); Bm += np.outer(u, u)
    V = A @ Bm @ A; return b[1], math.sqrt(V[1, 1])
for j, tag in (("sol", "Sol"), ("opus", "Op")):
    be, se = gee(j); put(f"Px{tag}GeeOR", f2(math.exp(be))); put(f"Px{tag}GeeSE", f2(se)); OUT[j]["gee"] = [be, se]
usd = sum(d.get("usd") or 0 for d in LAB)
put("PxCost", f"{usd:.2f}")
os.makedirs(os.path.join(P, "results"), exist_ok=True)
json.dump({"macros": M, "detail": OUT}, open(os.path.join(P, "results/analysis.json"), "w"), indent=1, default=float)
with open(os.path.join(P, "results/proxy-macros.tex"), "w") as f:
    f.write("% generated by proxy-003/code/analyze_proxy.py; do not edit\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
for k, v in M.items(): print(k, v)
