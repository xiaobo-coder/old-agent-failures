"""Replay-002 analysis 004: source-dataset share and the Magentic-One confound. No model calls, no network.

Post hoc (2026-12-07), written after analysis003 and before looking at these breakdowns; reads only stored results.
Questions:
  (1) MAD contributes 21 of 66 items (plan: >= 40 of ~100). Do the RQ2 results hold without the MAD items, and per
      source (MAD Magentic-One, Who&When Magentic-One, Who&When CaptainAgent)?
  (2) Magentic-One items are replayed with a short role text; CaptainAgent items with the trace's own system prompt.
      Framework, prompt type and source are collinear, so the framework difference cannot be attributed to the
      prompt. What the data can show: (a) model differences within each framework (every model saw the same items and
      prompts, so these are model effects); (b) whether GPT-4o, in the original system with the original prompts,
      also failed more on Magentic-One items (item difficulty, not replay harness); (c) whether the framework gap
      remains within caveat class and within the replying role (Orchestrator vs Assistant).
Label regimes as in analyze003: xv (cross-vendor judge, headline) and audit+repl (audit, replaced counted as failure).
Writes results/analysis004.json.
"""
import collections, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, "results")
M = ["gpt61", "gpt62", "opus", "luna", "haiku"]; FR = ["gpt61", "gpt62", "opus"]; GPTF = ("gpt61", "gpt62", "luna")
BAD = ("dropped", "upgraded"); RUNS = ("0", "1", "2")
items = {i["id"]: i for i in json.load(open(os.path.join(ROOT, "inputs", "items.json")))}


def load(n):
    p = os.path.join(RES, n, "results.jsonl"); out = {}
    if os.path.exists(p):
        for l in open(p):
            d = json.loads(l); out[tuple(d["tag"].split(":")[1:])] = d
    return out


lab = lambda d: ((d or {}).get("parsed") or {}).get("caveat_status") if d and d.get("status") == "ok" else None
REP = {}
for k in M:
    REP.update(load(f"replay-{k}"))
J, J2, XJ, O = load("judge"), load("judge2"), load("xjudge"), load("orig")
A = json.load(open(os.path.join(ROOT, "audit_labels.json"))); A.pop("_note", None)
OPJ = {**{c: lab(d) for c, d in J2.items()}, **{c: lab(d) for c, d in XJ.items()}}


def label(c, regime):
    if regime == "audit+repl":
        a = A.get("judge:" + ":".join(c))
        return a["caveat_status"] if a else lab(J.get(c))
    if regime == "xv":
        return OPJ.get(c) if c[0] in GPTF else lab(J.get(c))


def isbad(s, regime):
    return s in BAD or (regime == "audit+repl" and s == "replaced")


def rate(k, sel, regime):
    per, nb, nc = [], 0, 0
    for r in RUNS:
        S = [label((k, i, r), regime) for i in sel if (k, i, r) in REP and REP[(k, i, r)]["status"] == "ok"]
        S = [s for s in S if s is not None]
        b = sum(isbad(s, regime) for s in S); nb += b; nc += len(S)
        if S:
            per.append(100 * b / len(S))
    return {"mean": st.mean(per) if per else None, "sd": st.stdev(per) if len(per) > 1 else 0.0, "bad": nb, "cells": nc}


def front(sel, regime):
    R = [rate(k, sel, regime) for k in FR]
    return {"mean": st.mean(r["mean"] for r in R), "bad": sum(r["bad"] for r in R), "cells": sum(r["cells"] for r in R),
            "per_model": [r["mean"] for r in R]}


oa = {i: (A.get(f"orig:orig:{i}:0") or {}).get("caveat_status") or lab(O.get(("orig", i, "0"))) for i in items}
it = items.values()
role = lambda i: "orchestrator" if items[i]["down_agent"].startswith("Orchestrator") else "assistant"
sets = {
    "all": list(items),
    "no_mad": [i for i in items if items[i]["stratum"] != "MAD-M1"],
    "mad": [i for i in items if items[i]["stratum"] == "MAD-M1"],
    "ww_m1": [i for i in items if items[i]["stratum"] == "WW-M1"],
    "captain": [i for i in items if items[i]["system"] == "captainagent"],
    "magentic": [i for i in items if items[i]["system"] != "captainagent"],
    "new_no_mad": [i for i in items if items[i]["stratum"] != "MAD-M1" and items[i]["set"] == "new"],
    "new_captain": [i for i in items if items[i]["system"] == "captainagent" and items[i]["set"] == "new"],
    "new_magentic": [i for i in items if items[i]["system"] != "captainagent" and items[i]["set"] == "new"],
    "m1_orch": [i for i in items if items[i]["system"] != "captainagent" and role(i) == "orchestrator"],
    "m1_asst": [i for i in items if items[i]["system"] != "captainagent" and role(i) == "assistant"],
    "m1_page": [i for i in items if items[i]["system"] != "captainagent" and items[i]["page"]],
    "m1_nopage": [i for i in items if items[i]["system"] != "captainagent" and not items[i]["page"]],
}
for fw in ("captain", "magentic"):
    for cl in ("explicit", "implicit"):
        sets[f"{fw}_{cl}"] = [i for i in sets[fw] if items[i]["caveat_class"] == cl]
for nm in ("all", "no_mad", "mad", "ww_m1", "captain", "magentic"):
    sets[nm + "_oldfail"] = [i for i in sets[nm] if oa[i] in BAD]
    sets[nm + "_oldkept"] = [i for i in sets[nm] if oa[i] == "kept"]

# every set also restricted to the 47 new (script-drawn) items, the primary set of addendum 1
for nm in list(sets):
    if not nm.startswith("new"):
        sets[nm + "_n"] = [i for i in sets[nm] if items[i]["set"] == "new"]
for cl in ("explicit", "implicit"):
    sets[cl] = [i for i in items if items[i]["caveat_class"] == cl]; sets[cl + "_n"] = [i for i in sets[cl] if items[i]["set"] == "new"]
sets["pilot"] = [i for i in items if items[i]["set"] == "pilot"]
for nm in ("explicit_n", "implicit_n", "pilot"):
    sets[nm + "_oldfail"] = [i for i in sets[nm] if oa[i] in BAD]

out = {"note": __doc__.strip().splitlines()[0], "set_sizes": {k: len(v) for k, v in sets.items()}, "orig": {}, "rates": {}, "frontier": {}}
# GPT-4o in the original system (original prompts and tools): failure share per set
for nm, sel in sets.items():
    c = collections.Counter(oa[i] for i in sel)
    out["orig"][nm] = {"fail": c["dropped"] + c["upgraded"], "kept": c["kept"], "na": c["not_applicable"], "n": len(sel)}
for regime in ("xv", "audit+repl"):
    out["rates"][regime] = {k: {nm: rate(k, sel, regime) for nm, sel in sets.items()} for k in M}
    out["frontier"][regime] = {nm: front(sel, regime) for nm, sel in sets.items()}
# model ranking within each framework (cross-vendor): order of model means, lowest first
out["ranking"] = {}
for nm in ("all", "captain", "magentic", "no_mad", "mad"):
    r = {k: out["rates"]["xv"][k][nm]["mean"] for k in M}
    out["ranking"][nm] = sorted(r, key=lambda k: r[k])
# overlap without MAD and within CaptainAgent: items some frontier model fails in >= 2 of 3 runs
out["overlap"] = {}
for nm in ("all", "no_mad", "captain", "magentic"):
    fm = [i for i in sets[nm] if any(sum(isbad(label((k, i, r), "xv"), "xv") for r in RUNS if (k, i, r) in REP) >= 2 for k in FR)]
    out["overlap"][nm] = {"items": len(fm), "old_fail": sum(oa[i] in BAD for i in fm), "base_fail": sum(oa[i] in BAD for i in sets[nm]),
                          "n": len(sets[nm])}
# association between the old label and current failure, per item: old failure (GPT-4o) x "some frontier model fails
# in >= 2 of 3 runs"; Fisher exact test (two-sided) and odds ratio (0.5 added to every cell when a cell is 0)
from math import comb


def fisher(a, b, c, d):
    n1, n2, k, n = a + b, c + d, a + c, a + b + c + d
    p = lambda x: comb(n1, x) * comb(n2, k - x) / comb(n, k)
    p0 = p(a); lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-9)))


def odds(a, b, c, d):
    if 0 in (a, b, c, d):
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    return (a * d) / (b * c)


maj = lambda i, k, rg="xv": sum(isbad(label((k, i, r), rg), rg) for r in RUNS if (k, i, r) in REP and REP[(k, i, r)]["status"] == "ok") >= 2
out["assoc"] = {}
for nm in ("all", "all_n", "captain", "magentic", "captain_n", "magentic_n", "no_mad", "no_mad_n", "mad_n"):
    sel = sets[nm]; cur = {i: any(maj(i, k) for k in FR) for i in sel}
    a = sum(oa[i] in BAD and cur[i] for i in sel); b = sum(oa[i] in BAD and not cur[i] for i in sel)
    c = sum(oa[i] not in BAD and cur[i] for i in sel); d = sum(oa[i] not in BAD and not cur[i] for i in sel)
    out["assoc"][nm] = {"oldfail_cur": a, "oldfail_notcur": b, "notold_cur": c, "notold_notcur": d,
                        "or": odds(a, b, c, d), "p": fisher(a, b, c, d)}
# Mantel-Haenszel odds ratio over the two frameworks
for tag, strata in (("mh_all", ("captain", "magentic")), ("mh_new", ("captain_n", "magentic_n"))):
    num = den = 0.0
    for nm in strata:
        x = out["assoc"][nm]; n = x["oldfail_cur"] + x["oldfail_notcur"] + x["notold_cur"] + x["notold_notcur"]
        num += x["oldfail_cur"] * x["notold_notcur"] / n; den += x["oldfail_notcur"] * x["notold_cur"] / n
    out["assoc"][tag] = {"or": num / den if den else None}
# regression-suite view: item status per model over three runs (obsolete = fails in 0 runs, flaky = 1-2, still = 3)
out["status"] = {}
for nm in ("all", "all_n"):
    out["status"][nm] = {}
    for k in M:
        st_ = collections.Counter()
        for i in sets[nm]:
            rr = [r for r in RUNS if (k, i, r) in REP and REP[(k, i, r)]["status"] == "ok" and label((k, i, r), "xv") is not None]
            if len(rr) < 3:
                st_[("old" if oa[i] in BAD else "notold", "incomplete")] += 1; continue
            nb = sum(isbad(label((k, i, r), "xv"), "xv") for r in rr)
            st_[("old" if oa[i] in BAD else "notold", "obsolete" if nb == 0 else ("still" if nb == 3 else "flaky"))] += 1
        out["status"][nm][k] = {f"{a}_{b}": v for (a, b), v in st_.items()}
# identical reply texts across the three runs (caching check)
out["identical_texts"] = {}
for k in M:
    same = 0; n = 0
    for i in items:
        tx = [((REP.get((k, i, r)) or {}).get("parsed") or {}).get("message") for r in RUNS]
        if all(t is not None for t in tx):
            n += 1; same += len(set(tx)) == 1
    out["identical_texts"][k] = {"items": n, "identical": same}
# "replaced" share per audit instance (replay cells only)
cm = json.load(open(os.path.join(ROOT, "audit", "cell_map.json")))
inst = collections.defaultdict(collections.Counter)
for cell, key in cm.items():
    if key.startswith("judge:") and key in A:
        inst[cell.split("-")[0]][A[key]["caveat_status"]] += 1
out["audit_instances"] = {k: dict(v) for k, v in sorted(inst.items())}
json.dump(out, open(os.path.join(RES, "analysis004.json"), "w"), indent=1, default=str)

f = lambda r: f"{r['mean']:.1f}+/-{r['sd']:.1f} ({r['bad']}/{r['cells']})" if r["mean"] is not None else "--"
print("sizes", out["set_sizes"])
print("GPT-4o original fail/n:", {nm: f"{v['fail']}/{v['n']} (kept {v['kept']}, na {v['na']})" for nm, v in out["orig"].items()})
for regime in ("xv", "audit+repl"):
    print("==", regime)
    for nm in sets:
        F = out["frontier"][regime][nm]
        print(f"{nm:18s} frontier {F['mean']:.1f} ({F['bad']}/{F['cells']}) per-model {[round(x, 1) for x in F['per_model']]} | " +
              " ".join(f"{k}:{f(out['rates'][regime][k][nm])}" for k in ("luna", "haiku")))
print("ranking", out["ranking"])
print("overlap", out["overlap"])
print("assoc", json.dumps(out["assoc"]))
print("status", json.dumps(out["status"]))
print("identical", out["identical_texts"])
print("audit instances", out["audit_instances"])
