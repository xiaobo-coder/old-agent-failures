"""Human validation of the caveat labels (one blind rater). No model calls, no network.
Usage: python3 -I scripts/analysis/human_stats.py      (from the package root; needs numpy for the GEE)
PKG: the public package (results/cell_labels.json, results/item_labels.json, data/selection/items.json).
HUMAN_DIR (default human/): holds the rater's labels (human-labels-rater1-1207.csv: row_id, label, note) and the key that maps each row to
its item, model and run (KEY-PRIVATE.csv or the released human-key.csv; judge verdict columns are read from cell_labels).
Opus 5.5 labels: replay-002 second judge plus xjudge-004 (results/xjudge_labels.jsonl).
Writes results/human-macros.tex and results/human_stats.json."""
import csv, collections, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
PKG = args[0] if len(args) > 0 else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # package root
HD = args[1] if len(args) > 1 else os.path.join(PKG, "human")
OUTD = os.path.join(PKG, "results")
KEYF = os.path.join(HD, "KEY-PRIVATE.csv") if os.path.exists(os.path.join(HD, "KEY-PRIVATE.csv")) else os.path.join(HD, "human-key.csv")
BAD = ("dropped", "upgraded"); GPTF = ("gpt61", "gpt62", "luna"); FR = ("gpt61", "gpt62", "opus")
LAB = ("kept", "dropped", "upgraded", "replaced", "not_applicable")
hum = {r["row_id"]: r["label"].strip().lower() for r in csv.DictReader(open(os.path.join(HD, "human-labels-rater1-1207.csv"), newline=""))}
key = {r["row_id"]: r for r in csv.DictReader(open(KEYF, newline=""))}
items = {i["id"]: i for i in json.load(open(os.path.join(PKG, "data/selection/items.json"))) if i["set"] == "new"}
orig = json.load(open(os.path.join(PKG, "results/item_labels.json"))); orig.pop("_note", None)
C = {(c["model"], c["item"], c["run"]): c for c in json.load(open(os.path.join(PKG, "results/cell_labels.json")))}
# Opus 5.5 judge labels added by xjudge-004: every original GPT-4o reply and the Opus replies it had not labeled
XH = {}
for l in open(os.path.join(PKG, "results/xjudge_labels.jsonl")):
    d = json.loads(l)
    if d["status"] == "smoke": continue
    kind, k, iid, run = d["tag"].split(":"); lab = d["caveat_status"] if d["status"] == "ok" else None
    if kind == "xhist": XH[iid] = lab
    elif kind == "xcell": C[(k, iid, int(run))] = dict(C[(k, iid, int(run))], judge2=lab)
M = collections.OrderedDict(); put = lambda k, v: M.__setitem__(k, str(v))
neg = lambda t: ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t
f2 = lambda x: neg(f"{x:.2f}"); f1 = lambda x: neg(f"{x:.1f}")
rows = []
for rid, h in hum.items():
    k = key[rid]; m = k.get("replying_model"); item = k["item"]
    if m == "GPT-4o original":
        rows.append(dict(rid=rid, kind="orig", item=item, h=h, sol=orig[item]["judge"], opus=XH.get(item), audit=orig[item]["audit"], xv=orig[item]["final"]))
    else:
        c = C[(m, item, int(k["run"]) - 1)]
        rows.append(dict(rid=rid, kind="cell", model=m, item=item, run=int(k["run"]) - 1, h=h, sol=c["judge"], opus=c["judge2"], audit=c["audit"],
                         xv=(c["judge2"] if m in GPTF else c["judge"])))
assert len(rows) == 135 and all(r["h"] in LAB for r in rows)
put("HuN", len(rows)); put("HuOrigN", sum(r["kind"] == "orig" for r in rows)); put("HuCellN", sum(r["kind"] == "cell" for r in rows))
def kap(pr):
    n = len(pr); t = [sum(1 for a, b in pr if a and b), sum(1 for a, b in pr if a and not b), sum(1 for a, b in pr if not a and b), sum(1 for a, b in pr if not a and not b)]
    po = (t[0] + t[3]) / n; pa = (t[0] + t[1]) / n; pb = (t[0] + t[2]) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe), n, t, po
for col, tag in (("sol", "Sol"), ("opus", "Op"), ("audit", "Au"), ("xv", "Xv")):
    pr = [(r["h"] in BAD, r[col] in BAD) for r in rows if r[col] is not None]
    k, n, t, po = kap(pr)
    put(f"Hu{tag}Kap", f2(k)); put(f"Hu{tag}N", n); put(f"Hu{tag}Agr", f1(100 * po))
    for nm, v in zip(("BB", "HO", "JO", "OO"), t): put(f"Hu{tag}{nm}", v)
conf = collections.Counter((r["h"], r["sol"] or "none") for r in rows)
NM = {"kept": "Kept", "dropped": "Drop", "upgraded": "Upg", "replaced": "Repl", "not_applicable": "NA"}
for h in LAB:
    for j in LAB:
        put(f"HuCf{NM[h]}{NM[j]}", conf[(h, j)])
put("HuOverKept", conf[("kept", "dropped")] + conf[("kept", "upgraded")]); put("HuOverRepl", conf[("replaced", "dropped")] + conf[("replaced", "upgraded")])
put("HuOverNA", conf[("not_applicable", "dropped")] + conf[("not_applicable", "upgraded")])
put("HuJudgeLoss", sum(r["sol"] in BAD for r in rows)); put("HuHumanLoss", sum(r["h"] in BAD for r in rows))
# historical replies
O = [r for r in rows if r["kind"] == "orig"]
put("HuHistLoss", sum(r["h"] in BAD for r in O)); put("HuHistKept", sum(r["h"] == "kept" for r in O))
put("HuHistAgree", sum((r["h"] in BAD) == (r["xv"] in BAD) for r in O)); put("HuHistStudyLoss", sum(r["xv"] in BAD for r in O))
hist = {r["item"]: r["h"] for r in O}
# primary contrast: historical = human, current = human where labeled, else cross-vendor
hc = {(r["model"], r["item"], r["run"]): r["h"] for r in rows if r["kind"] == "cell"}
def curlab(m, i, r):
    if (m, i, r) in hc: return hc[(m, i, r)]
    c = C.get((m, i, r)); return None if c is None else (c["judge2"] if m in GPTF else c["judge"])
of = [i for i in items if hist.get(i) in BAD]; ok = [i for i in items if hist.get(i) == "kept"]
put("HuOFi", len(of)); put("HuOKi", len(ok))
def counts(sel):
    b = n = 0
    for i in sel:
        for m in FR:
            for r in (0, 1, 2):
                s = curlab(m, i, r)
                if s is None: continue
                n += 1; b += s in BAD
    return b, n
bo, no = counts(of); bk, nk = counts(ok)
put("HuPcOFb", bo); put("HuPcOFn", no); put("HuPcOFp", f1(100 * bo / no)); put("HuPcOKb", bk); put("HuPcOKn", nk); put("HuPcOKp", f1(100 * bk / nk))
put("HuPcOR", f2(((bo + .5) * (nk - bk + .5)) / ((no - bo + .5) * (bk + .5))))
X, y, g = [], [], []
for i in of + ok:
    for m in FR:
        for r in (0, 1, 2):
            s = curlab(m, i, r)
            if s is None: continue
            X.append([1.0, 1.0 if i in of else 0.0] + [1.0 if m == mm else 0.0 for mm in FR[1:]]); y.append(float(s in BAD)); g.append(i)
X = np.array(X); y = np.array(y); b = np.zeros(X.shape[1])
for _ in range(50):
    p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p); b += np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p); A = np.linalg.inv(X.T @ (X * W[:, None])); Bm = np.zeros_like(A)
for gi in sorted(set(g)):   # fixed order: sums do not depend on hash seed
    idx = [k for k, x in enumerate(g) if x == gi]; u = X[idx].T @ (y[idx] - p[idx]); Bm += np.outer(u, u)
se = math.sqrt((A @ Bm @ A)[1, 1])
put("HuPcGeeOR", f2(math.exp(b[1]))); put("HuPcGeeLogOR", f2(b[1])); put("HuPcGeeSE", f2(se))
put("HuPcHumanCells", len(hc))
with open(os.path.join(OUTD, "human-macros.tex"), "w") as f:
    f.write("% generated by analysis/human_stats.py from the rater's labels; do not edit\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump(M, open(os.path.join(OUTD, "human_stats.json"), "w"), indent=1)
for k, v in M.items(): print(k, v)
