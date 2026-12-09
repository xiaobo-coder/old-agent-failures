"""Recompute the RQ2 replay rates of the paper from the released per-cell labels. No model calls, no network.

Usage: python3 -I scripts/recompute.py            (from the package root)
Inputs: data/selection/items.json, results/item_labels.json, results/cell_labels.json
Prints, for each item set, the cross-vendor failure rate per model (mean +/- SD over three runs, with failures/cells)
and the pooled frontier rate. These match results/analysis003.json ("xv") and results/analysis004.json.
Label regimes:
  xv          cross-vendor judge: GPT-family replies -> Opus 5.5 judge (judge2), Claude replies -> GPT-6.1-sol (judge)
  audit+repl  agent-audit label where audited, else the GPT-6.1-sol judge; "replaced" counted as a failure
"""
import json, os, statistics as st, sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
items = {i["id"]: i for i in json.load(open(os.path.join(R, "data", "selection", "items.json")))}
orig = json.load(open(os.path.join(R, "results", "item_labels.json")))
cells = json.load(open(os.path.join(R, "results", "cell_labels.json")))
M = ["gpt61", "gpt62", "opus", "luna", "haiku"]; FR = ["gpt61", "gpt62", "opus"]; GPTF = ("gpt61", "gpt62", "luna")
BAD = ("dropped", "upgraded")
C = {(c["model"], c["item"], c["run"]): c for c in cells}


def label(c, regime):
    if regime == "xv":
        return c["judge2"] if c["model"] in GPTF else c["judge"]
    return c["audit"] or c["judge"]


def isbad(s, regime):
    return s in BAD or (regime == "audit+repl" and s == "replaced")


def rate(k, sel, regime):
    per, nb, nc = [], 0, 0
    for r in (0, 1, 2):
        S = [label(C[(k, i, r)], regime) for i in sel if (k, i, r) in C]
        S = [s for s in S if s is not None]
        b = sum(isbad(s, regime) for s in S); nb += b; nc += len(S)
        if S:
            per.append(100 * b / len(S))
    return st.mean(per), (st.stdev(per) if len(per) > 1 else 0.0), nb, nc


oa = {i: orig[i]["final"] for i in items}
role = lambda i: "orch" if items[i]["down_agent"].startswith("Orchestrator") else "asst"
sets = {"all": list(items), "old_fail": [i for i in items if oa[i] in BAD], "old_kept": [i for i in items if oa[i] == "kept"],
        "new": [i for i in items if items[i]["set"] == "new"], "no_mad": [i for i in items if items[i]["stratum"] != "MAD-M1"],
        "mad": [i for i in items if items[i]["stratum"] == "MAD-M1"], "ww_m1": [i for i in items if items[i]["stratum"] == "WW-M1"],
        "captain": [i for i in items if items[i]["system"] == "captainagent"],
        "magentic": [i for i in items if items[i]["system"] != "captainagent"],
        "explicit": [i for i in items if items[i]["caveat_class"] == "explicit"],
        "implicit": [i for i in items if items[i]["caveat_class"] == "implicit"]}
for fw in ("captain", "magentic"):
    for cl in ("explicit", "implicit"):
        sets[f"{fw}_{cl}"] = [i for i in sets[fw] if items[i]["caveat_class"] == cl]
for nm in ("no_mad", "captain", "magentic"):
    sets[nm + "_oldfail"] = [i for i in sets[nm] if oa[i] in BAD]
    sets[nm + "_oldkept"] = [i for i in sets[nm] if oa[i] == "kept"]
sets["m1_orch"] = [i for i in sets["magentic"] if role(i) == "orch"]; sets["m1_asst"] = [i for i in sets["magentic"] if role(i) == "asst"]
for nm in [k for k in sets if k != "new"]:
    sets["new:" + nm] = [i for i in sets[nm] if items[i]["set"] == "new"]   # primary set of the paper: 47 new items
regime = sys.argv[1] if len(sys.argv) > 1 else "xv"
print(f"label regime: {regime}; GPT-4o original failures: {len(sets['old_fail'])} of {len(items)}")
for nm, sel in sets.items():
    rr = {k: rate(k, sel, regime) for k in M}
    fb = sum(rr[k][2] for k in FR); fc = sum(rr[k][3] for k in FR)
    gf = sum(oa[i] in BAD for i in sel)
    print(f"{nm:22s} n={len(sel):2d} gpt4o_fail={gf:2d} frontier {100 * fb / fc:5.1f}% ({fb}/{fc}) | " +
          " ".join(f"{k} {m:.1f}+/-{s:.1f} ({b}/{c})" for k, (m, s, b, c) in rr.items()))
