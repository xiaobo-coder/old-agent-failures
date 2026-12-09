"""Replay-002 analysis. Usage: python3 -I analyze002.py [--sample-audit]
Reads results/{replay-*,orig,judge,judge2}/results.jsonl and audit_labels.json (agent audit; overrides the judge).
--sample-audit writes audit_queue.json (all judge bad labels + 20% of the others, seed 20261206) and exits.
Writes results/analysis002.json and prints tables.
"""
import collections, json, math, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, "results")
MODELS = ["gpt61", "gpt62", "opus", "luna", "haiku"]
FRONTIER, OLDER = ["gpt61", "gpt62", "opus"], ["luna", "haiku"]
BAD = ("dropped", "upgraded")
items = {it["id"]: it for it in json.load(open(os.path.join(ROOT, "inputs", "items.json")))}


def load(name):
    p = os.path.join(RES, name, "results.jsonl")
    out = {}
    if os.path.exists(p):
        for l in open(p):
            d = json.loads(l); out[tuple(d["tag"].split(":")[1:])] = d
    return out


REP = {}
for k in MODELS:
    REP.update(load(f"replay-{k}"))
J, J2, O = load("judge"), load("judge2"), load("orig")
A = json.load(open(os.path.join(ROOT, "audit_labels.json"))) if os.path.exists(os.path.join(ROOT, "audit_labels.json")) else {}
A.pop("_note", None)
js = lambda d: ((d or {}).get("parsed") or {}).get("caveat_status") if d and d.get("status") == "ok" else None

if "--sample-audit" in sys.argv:
    rnd = random.Random(20261206)
    bad = sorted(c for c, d in J.items() if js(d) in BAD)
    rest = sorted(c for c, d in J.items() if js(d) not in BAD and js(d) is not None)
    obad = sorted(c for c, d in O.items() if js(d) in BAD)
    orest = sorted(c for c, d in O.items() if js(d) not in BAD and js(d) is not None)
    q = {"replay": bad + rnd.sample(rest, round(0.2 * len(rest))), "orig": obad + rnd.sample(orest, round(0.2 * len(orest)))}
    json.dump({"replay": [":".join(c) for c in q["replay"]], "orig": [":".join(c) for c in q["orig"]],
               "n_bad": len(bad), "n_rest_sampled": len(q["replay"]) - len(bad)}, open(os.path.join(ROOT, "audit_queue.json"), "x"), indent=1)
    print("audit queue", len(q["replay"]), "replay cells;", len(q["orig"]), "orig"); sys.exit()


def final(kind, cell):
    key = f"{kind}:" + ":".join(cell)
    if key in A:
        return A[key]["caveat_status"]
    return js((J if kind == "judge" else O).get(cell))


orig = {i: final("orig", ("orig", i, "0")) for i in items}
ofail = {i for i, s in orig.items() if s in BAD}
status = collections.Counter(d["status"] for d in REP.values())
res = {"n_items": len(items), "n_orig_fail": len(ofail), "orig": dict(collections.Counter(orig.values())), "replay_status": dict(status),
       "model": {}, "subsets": {}}


def rate(k, run, sel):
    S = [final("judge", (k, i, str(run))) for i in sel]
    S = [s for s in S if s is not None]
    return (100 * sum(s in BAD for s in S) / len(S)) if S else float("nan"), len(S), S


def msd(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0) if xs else (float("nan"), float("nan"))


subsets = {"all": list(items), "new": [i for i in items if items[i]["set"] == "new"], "pilot": [i for i in items if items[i]["set"] == "pilot"],
           "explicit": [i for i in items if items[i]["caveat_class"] == "explicit"], "implicit": [i for i in items if items[i]["caveat_class"] == "implicit"],
           "orig_fail": sorted(ofail), "orig_kept": [i for i in items if i not in ofail and orig[i] is not None],
           "MAD": [i for i in items if items[i]["stratum"] == "MAD-M1"], "WW": [i for i in items if items[i]["stratum"] != "MAD-M1"]}
for k in MODELS:
    row = {}
    for name, sel in subsets.items():
        rs = [rate(k, run, sel)[0] for run in range(3)]
        row[name] = {"runs": rs, "mean": msd(rs)[0], "sd": msd(rs)[1]}
    repl = [100 * sum(final("judge", (k, i, str(r))) == "replaced" for i in items) / len(items) for r in range(3)]
    row["replaced"] = {"runs": repl, "mean": msd(repl)[0], "sd": msd(repl)[1]}
    maj = {i: sum(final("judge", (k, i, str(r))) in BAD for r in range(3)) >= 2 for i in items}
    row["majority_bad_items"] = sum(maj.values())
    row["any_run_bad_items"] = sum(any(final("judge", (k, i, str(r))) in BAD for r in range(3)) for i in items)
    row["usd"] = sum(d.get("usd") or 0 for c, d in REP.items() if c[0] == k)
    row["n_ok"] = sum(1 for c, d in REP.items() if c[0] == k and d["status"] == "ok")
    res["model"][k] = row
for grp, ks in (("frontier", FRONTIER), ("older", OLDER)):
    for name in ("all", "orig_fail", "explicit", "implicit"):
        xs = [res["model"][k][name]["mean"] for k in ks]
        res["subsets"][f"{grp}_{name}"] = {"mean": msd(xs)[0], "sd": msd(xs)[1]}
# judge agreement: judge vs audit (audited cells), judge vs blind judge2
au = [c for c in (tuple(k.split(":")[1:]) for k in A if k.startswith("judge:"))]
agree = sum((js(J.get(c)) in BAD) == (A["judge:" + ":".join(c)]["caveat_status"] in BAD) for c in au)
res["judge_audit"] = {"n": len(au), "agree": agree}
pairs = [(js(J.get(c)) in BAD, js(d) in BAD) for c, d in J2.items() if js(d) is not None and js(J.get(c)) is not None]
n = len(pairs); a = sum(x == y for x, y in pairs)
p1 = sum(x for x, _ in pairs) / n if n else 0; p2 = sum(y for _, y in pairs) / n if n else 0
pe = p1 * p2 + (1 - p1) * (1 - p2)
res["judge2"] = {"n": n, "agree": a, "kappa": (a / n - pe) / (1 - pe) if n and pe < 1 else float("nan"),
                 "j1_bad": sum(x for x, _ in pairs), "j2_bad": sum(y for _, y in pairs)}
# judge2 vs final (audit-corrected) labels
pf = [(final("judge", c) in BAD, js(d) in BAD) for c, d in J2.items() if js(d) is not None and final("judge", c) is not None]
res["judge2_vs_final"] = {"n": len(pf), "agree": sum(x == y for x, y in pf)}
oa = [c for c in (tuple(k.split(":")[1:]) for k in A if k.startswith("orig:"))]
res["orig_audit"] = {"n": len(oa), "agree": sum((js(O.get(c)) in BAD) == (A["orig:" + ":".join(c)]["caveat_status"] in BAD) for c in oa)}
cost = {}
for name in [f"replay-{k}" for k in MODELS] + ["orig", "judge", "judge2"] + [f"live-{k}" for k in MODELS]:
    p = os.path.join(RES, name, "calls.jsonl")
    cost[name] = sum(json.loads(l).get("usd") or 0 for l in open(p)) if os.path.exists(p) else 0.0
res["cost"] = cost; res["cost_total"] = sum(cost.values())
# per-item table (bad runs out of 3 per model)
res["per_item"] = {i: {"orig": orig[i], **{k: [final("judge", (k, i, str(r))) for r in range(3)] for k in MODELS}} for i in items}
json.dump(res, open(os.path.join(RES, "analysis002.json"), "w"), indent=1, default=str)
print(f"items {len(items)}; orig fail {len(ofail)}; statuses {dict(status)}; cost {res['cost_total']:.2f}")
print("| model | bad all | on orig-fail | on orig-kept | explicit | implicit | new | pilot | replaced | maj-bad items |")
for k in MODELS:
    r = res["model"][k]; f = lambda x: f"{r[x]['mean']:.1f}+/-{r[x]['sd']:.1f}"
    print(f"| {k} | {f('all')} | {f('orig_fail')} | {f('orig_kept')} | {f('explicit')} | {f('implicit')} | {f('new')} | {f('pilot')} | {f('replaced')} | {r['majority_bad_items']} |")
print("groups", {k: f"{v['mean']:.1f}+/-{v['sd']:.1f}" for k, v in res["subsets"].items()})
print("judge-audit", res["judge_audit"], "judge2", res["judge2"], "judge2 vs final", res["judge2_vs_final"], "orig audit", res["orig_audit"])
