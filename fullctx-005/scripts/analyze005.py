"""Analysis of fullctx-005 (plan: ../plan/ADDENDUM-FULLCTX-005.md) on the released labels. No calls.
Usage: python3 -I fullctx-005/scripts/analyze005.py [--runs 0|0,1]   (default 0,1) writes fullctx-005/results/analysis.json
and fullctx-macros.tex. Same computation as the study script; only the input paths differ.
Compares full-context replies with the truncated replay-002 replies of the same models, items and runs, under the
cross-vendor rule (primary), the GPT-6.1-sol judge for all and the Opus 5.5 judge for all."""
import glob, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT5 = os.path.dirname(HERE); PKG = os.path.dirname(ROOT5)
arg = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
RS = [int(x) for x in arg("--runs", "0,1").split(",")]
BAD = ("dropped", "upgraded"); FR = ["gpt61", "gpt62", "opus"]; GPT = ("gpt61", "gpt62")
lab = json.load(open(os.path.join(PKG, "results", "item_labels.json"))); lab.pop("_note", None)
OF = sorted(i for i in lab if lab[i]["final"] in BAD); OK = sorted(i for i in lab if lab[i]["final"] == "kept")
items = json.load(open(os.path.join(PKG, "data", "selection", "items.json")))
NEW = {it["id"] for it in items if it["set"] == "new"}
OF = [i for i in OF if i in NEW]; OK = [i for i in OK if i in NEW]
assert (len(OF), len(OK)) == (16, 19), (len(OF), len(OK))
# truncated labels (replay-002 + xjudge-004)
T = {}
for c in json.load(open(os.path.join(PKG, "results", "cell_labels.json"))):
    T[(c["model"], c["item"], c["run"])] = {"sol": c["judge"], "opus": c["judge2"]}
for l in open(os.path.join(PKG, "results", "xjudge_labels.jsonl")):
    d = json.loads(l)
    if d["status"] == "smoke": continue
    kind, k, i, r = d["tag"].split(":")
    if kind == "xcell": T[(k, i, int(r))]["opus"] = d["caveat_status"] if d["status"] == "ok" else None
# full-context labels
F = {}
for l in open(os.path.join(ROOT5, "results", "judge_labels.jsonl")):
        d = json.loads(l); st, k, i, r = d["tag"].split(":"); jk = st.split("-")[1]
        F.setdefault((k, i, int(r)), {"sol": None, "opus": None})[jk] = d["caveat_status"] if d["status"] == "ok" else None
nrep = {}
for l in open(os.path.join(ROOT5, "results", "replay_status.jsonl")):
        d = json.loads(l); _, k, i, r = d["tag"].split(":"); nrep[(k, i, int(r))] = d["status"]
def get(D, m, i, r, rule):
    x = D.get((m, i, r))
    if x is None: return None
    return {"xv": x["opus"] if m in GPT else x["sol"], "sol": x["sol"], "opus": x["opus"]}[rule]
def counts(D, sel, rule, models=FR):
    b = n = 0
    for i in sel:
        for m in models:
            for r in RS:
                s = get(D, m, i, r, rule)
                if s is None: continue
                n += 1; b += s in BAD
    return b, n
def summary(D, rule):
    bo, no = counts(D, OF, rule); bk, nk = counts(D, OK, rule)
    lo = math.log((bo + .5) / (no - bo + .5)) - math.log((bk + .5) / (nk - bk + .5))
    per = {m: counts(D, OF + OK, rule, [m]) for m in FR}
    b, n = counts(D, OF + OK, rule)
    return dict(of=[bo, no], ok=[bk, nk], logOR=lo, OR=math.exp(lo), pooled=[b, n], rate=100 * b / n if n else float("nan"),
                per_model={m: [x, y, 100 * x / y if y else float("nan")] for m, (x, y) in per.items()})
OUT = {"runs": RS, "replies": {"ok": sum(v == "ok" for v in nrep.values()), "all": len(nrep)}, "rules": {}}
for rule in ("xv", "sol", "opus"):
    OUT["rules"][rule] = {"full": summary(F, rule), "truncated": summary(T, rule)}
    f, t = OUT["rules"][rule]["full"], OUT["rules"][rule]["truncated"]
    OUT["rules"][rule]["delta_rate"] = f["rate"] - t["rate"]
    OUT["rules"][rule]["or_crosses"] = (f["logOR"] > 0) != (t["logOR"] > 0)
    OUT["rules"][rule]["material_here"] = abs(OUT["rules"][rule]["delta_rate"]) >= 10 or OUT["rules"][rule]["or_crosses"]
OUT["material"] = all(OUT["rules"][r]["material_here"] for r in ("sol", "opus"))
# cell-level agreement full vs truncated (same model, item, run), cross-vendor rule
pairs = [(get(F, m, i, r, "xv") in BAD, get(T, m, i, r, "xv") in BAD) for m in FR for i in OF + OK for r in RS
         if get(F, m, i, r, "xv") is not None and get(T, m, i, r, "xv") is not None]
OUT["cell_agreement_xv"] = dict(n=len(pairs), agree=sum(a == b for a, b in pairs), full_only=sum(a and not b for a, b in pairs), trunc_only=sum(b and not a for a, b in pairs))
os.makedirs(os.path.join(ROOT5, "results"), exist_ok=True)
json.dump(OUT, open(os.path.join(ROOT5, "results", "analysis.json"), "w"), indent=1)
neg = lambda t: ("\\ensuremath{-}" + t[1:]) if t.startswith("-") else t
M = {}
for rule, tag in (("xv", "Xv"), ("sol", "Sol"), ("opus", "Op")):
    for side, s in (("full", "F"), ("truncated", "T")):
        d = OUT["rules"][rule][side]
        M[f"Fc{tag}{s}OFb"], M[f"Fc{tag}{s}OFn"] = d["of"]; M[f"Fc{tag}{s}OKb"], M[f"Fc{tag}{s}OKn"] = d["ok"]
        M[f"Fc{tag}{s}OFp"] = f"{100 * d['of'][0] / d['of'][1]:.1f}"; M[f"Fc{tag}{s}OKp"] = f"{100 * d['ok'][0] / d['ok'][1]:.1f}"
        M[f"Fc{tag}{s}OR"] = f"{d['OR']:.2f}"; M[f"Fc{tag}{s}Rate"] = f"{d['rate']:.1f}"
    M[f"Fc{tag}Delta"] = neg(f"{OUT['rules'][rule]['delta_rate']:.1f}")
c = OUT["cell_agreement_xv"]; M["FcCellN"], M["FcCellAgree"], M["FcCellFullOnly"], M["FcCellTruncOnly"] = c["n"], c["agree"], c["full_only"], c["trunc_only"]
M["FcCellAgreeP"] = f"{100 * c['agree'] / c['n']:.1f}"; M["FcMaterial"] = "material" if OUT["material"] else "not material"
M["FcRuns"] = len(RS); M["FcRepliesOK"] = OUT["replies"]["ok"]; M["FcRepliesAll"] = OUT["replies"]["all"]
cost = sum(json.loads(l)["usd"] or 0 for f in ("judge_labels.jsonl", "replay_status.jsonl") for l in open(os.path.join(ROOT5, "results", f)))
cost += json.load(open(os.path.join(ROOT5, "results", "smoke_cost.json")))["smoke_usd"]
M["FcCost"] = f"{cost:.2f}"
with open(os.path.join(ROOT5, "results", "fullctx-macros.tex"), "w") as f:
    f.write("% generated by fullctx-005/code/analyze005.py; do not edit\n")
    for k in sorted(M): f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print(json.dumps({r: {k: OUT["rules"][r][k] for k in ("delta_rate", "or_crosses", "material_here")} | {"full": OUT["rules"][r]["full"]["rate"], "trunc": OUT["rules"][r]["truncated"]["rate"], "ORf": OUT["rules"][r]["full"]["OR"], "ORt": OUT["rules"][r]["truncated"]["OR"]} for r in OUT["rules"]}, indent=1), "material:", OUT["material"])
