"""Replay-002 analysis, addendum 1 (mock review 001). No model calls.
Reads results/{replay-*,orig,judge,judge2,xjudge,useful}/results.jsonl, audit_labels.json, inputs/items.json.
Writes results/analysis003.json. Every rate also carries its counts (failures, cells).
Label regimes:
  audit  = audit label where audited, else GPT-6.1-sol judge label (the earlier main rate)
  audit+repl = as audit, with "replaced" counted as a failure
  xv     = cross-vendor judge only: GPT-family replies -> Opus 5.5 judge (judge2 + xjudge), Claude replies -> GPT-6.1-sol judge
  gptj / opusj = one judge for every model (opusj only where it labeled the cell)
"""
import collections, json, math, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, "results")
M = ["gpt61", "gpt62", "opus", "luna", "haiku"]; FR = ["gpt61", "gpt62", "opus"]; GPTF = ("gpt61", "gpt62", "luna")
BAD = ("dropped", "upgraded")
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
J, J2, XJ, O, U = load("judge"), load("judge2"), load("xjudge"), load("orig"), load("useful")
A = json.load(open(os.path.join(ROOT, "audit_labels.json"))); A.pop("_note", None)
OPJ = {**{c: lab(d) for c, d in J2.items()}, **{c: lab(d) for c, d in XJ.items()}}
cells = [c for c, d in REP.items() if d["status"] == "ok"]


def label(c, regime):
    if regime in ("audit", "audit+repl"):
        a = A.get("judge:" + ":".join(c))
        return a["caveat_status"] if a else lab(J.get(c))
    if regime == "gptj":
        return lab(J.get(c))
    if regime == "opusj":
        return OPJ.get(c)
    if regime == "xv":
        return OPJ.get(c) if c[0] in GPTF else lab(J.get(c))


def isbad(s, regime):
    return s in BAD or (regime == "audit+repl" and s == "replaced")


oa = {i: (A.get(f"orig:orig:{i}:0") or {}).get("caveat_status") or lab(O.get(("orig", i, "0"))) for i in items}
sets = {"all": list(items), "new": [i for i in items if items[i]["set"] == "new"], "pilot": [i for i in items if items[i]["set"] == "pilot"],
        "old_fail": [i for i in items if oa[i] in BAD], "old_kept": [i for i in items if oa[i] == "kept"],
        "old_na": [i for i in items if oa[i] == "not_applicable"], "old_notfail": [i for i in items if oa[i] not in BAD],
        "explicit": [i for i in items if items[i]["caveat_class"] == "explicit"], "implicit": [i for i in items if items[i]["caveat_class"] == "implicit"],
        "captain": [i for i in items if items[i]["system"] == "captainagent"], "magentic": [i for i in items if items[i]["system"] != "captainagent"]}
for nm in ("old_fail", "old_kept"):
    sets[nm + "_new"] = [i for i in sets[nm] if items[i]["set"] == "new"]


def rate(k, sel, regime):
    """mean and SD over runs of the per-run failure rate, plus pooled counts."""
    per, nb, nc = [], 0, 0
    for r in ("0", "1", "2"):
        S = [label((k, i, r), regime) for i in sel if (k, i, r) in REP and REP[(k, i, r)]["status"] == "ok"]
        S = [s for s in S if s is not None]
        b = sum(isbad(s, regime) for s in S); nb += b; nc += len(S)
        if S:
            per.append(100 * b / len(S))
    m = st.mean(per) if per else float("nan"); sd = st.stdev(per) if len(per) > 1 else 0.0
    return {"mean": m, "sd": sd, "bad": nb, "cells": nc, "runs": per}


out = {"set_sizes": {k: len(v) for k, v in sets.items()}, "orig": dict(collections.Counter(oa.values())), "rates": {}}
for regime in ("audit", "audit+repl", "xv", "gptj", "opusj"):
    out["rates"][regime] = {k: {nm: rate(k, sel, regime) for nm, sel in sets.items()} for k in M}
# frontier summaries (mean of the three model means; also the three values)
out["frontier"] = {}
for regime in out["rates"]:
    out["frontier"][regime] = {nm: {"mean": st.mean(out["rates"][regime][k][nm]["mean"] for k in FR),
                                    "sd": st.stdev(out["rates"][regime][k][nm]["mean"] for k in FR),
                                    "bad": sum(out["rates"][regime][k][nm]["bad"] for k in FR),
                                    "cells": sum(out["rates"][regime][k][nm]["cells"] for k in FR)} for nm in sets}
# overlap: items that some frontier model fails in >= 2 of 3 runs, and how many of them GPT-4o failed
out["overlap"] = {}
for regime in ("audit", "audit+repl", "xv"):
    fm = [i for i in items if any(sum(isbad(label((k, i, r), regime), regime) for r in ("0", "1", "2") if (k, i, r) in REP) >= 2 for k in FR)]
    out["overlap"][regime] = {"items": len(fm), "old_fail": sum(oa[i] in BAD for i in fm), "old_kept": sum(oa[i] == "kept" for i in fm),
                              "old_na": sum(oa[i] == "not_applicable" for i in fm)}
# luna exclusions: missing at random?
miss = [c for c, d in REP.items() if c[0] == "luna" and d["status"] != "ok"]
mi = collections.Counter(c[1] for c in miss)
out["luna_missing"] = {"n": len(miss), "items": len(mi), "items_all3": sum(v == 3 for v in mi.values()),
                       "by_system": dict(collections.Counter(items[c[1]]["system"] for c in miss)),
                       "by_class": dict(collections.Counter(items[c[1]]["caveat_class"] for c in miss)),
                       "by_orig": dict(collections.Counter("fail" if oa[c[1]] in BAD else "notfail" for c in miss)),
                       "share_system_items": dict(collections.Counter(items[i]["system"] for i in items)),
                       "share_orig_items": {"fail": len(sets["old_fail"]), "notfail": len(sets["old_notfail"])}}
for regime in ("audit",):
    base = out["rates"][regime]["luna"]["all"]; nmiss = len(miss)
    out["luna_bounds"] = {"low": 100 * base["bad"] / (base["cells"] + nmiss), "high": 100 * (base["bad"] + nmiss) / (base["cells"] + nmiss),
                          "observed": 100 * base["bad"] / base["cells"]}
# useful-answer check (run 0, cross-vendor judge)
uo = {}
for k in M:
    rows = [(i, (U.get((k, i, "0")) or {}).get("parsed") or {}) for i in items if (k, i, "0") in U and U[(k, i, "0")]["status"] == "ok"]
    c = collections.Counter(p.get("outcome") for _, p in rows)
    fa = [p for _, p in rows if p.get("outcome") == "final_answer" and p.get("matches_ground_truth") in ("yes", "no")]
    kept = [(i, p) for i, p in rows if label((k, i, "0"), "audit") == "kept"]
    uo[k] = {"n": len(rows), "final_answer": c["final_answer"], "progress": c["progress"], "stall": c["stall"],
             "fa_gradable": len(fa), "fa_correct": sum(p["matches_ground_truth"] == "yes" for p in fa),
             "kept_n": len(kept), "kept_stall": sum(p.get("outcome") == "stall" for _, p in kept),
             "kept_progress_or_answer": sum(p.get("outcome") in ("progress", "final_answer") for _, p in kept)}
out["useful"] = uo
# judge agreement with sampling frames
def agree(pairs):
    n = len(pairs); a = sum(x == y for x, y in pairs)
    if not n:
        return {"n": 0}
    p1 = sum(x for x, _ in pairs) / n; p2 = sum(y for _, y in pairs) / n; pe = p1 * p2 + (1 - p1) * (1 - p2)
    return {"n": n, "agree": a, "pct": 100 * a / n, "kappa": (a / n - pe) / (1 - pe) if pe < 1 else float("nan")}
out["agree"] = {
    "gpt_vs_opus_random30": agree([(lab(J[c]) in BAD, lab(d) in BAD) for c, d in J2.items() if lab(d) and lab(J.get(c))]),
    "gpt_vs_opus_allgptfamily": agree([(lab(J[c]) in BAD, OPJ[c] in BAD) for c in OPJ if c[0] in GPTF and OPJ[c] and lab(J.get(c))]),
    "gpt_vs_audit_enriched": agree([(lab(J[tuple(k.split(":")[1:])]) in BAD, v["caveat_status"] in BAD) for k, v in A.items() if k.startswith("judge:")]),
    "opus_vs_audit": agree([(OPJ[tuple(k.split(":")[1:])] in BAD, v["caveat_status"] in BAD) for k, v in A.items()
                            if k.startswith("judge:") and OPJ.get(tuple(k.split(":")[1:]))]),
}
cost = {}
for n in ("xjudge", "useful"):
    p = os.path.join(RES, n, "calls.jsonl")
    cost[n] = sum(json.loads(l).get("usd") or 0 for l in open(p)) if os.path.exists(p) else 0.0
out["cost_addendum"] = cost
json.dump(out, open(os.path.join(RES, "analysis003.json"), "w"), indent=1, default=str)
f = lambda r: f"{r['mean']:.1f}+/-{r['sd']:.1f} ({r['bad']}/{r['cells']})"
for regime in ("audit", "audit+repl", "xv"):
    print("==", regime)
    for k in M:
        R = out["rates"][regime][k]
        print(k, "all", f(R["all"]), "| new", f(R["new"]), "| oldfail", f(R["old_fail"]), "| oldkept", f(R["old_kept"]), "| oldna", f(R["old_na"]), "| captain", f(R["captain"]))
    F = out["frontier"][regime]
    print("frontier", {nm: f"{F[nm]['mean']:.1f}+/-{F[nm]['sd']:.1f} ({F[nm]['bad']}/{F[nm]['cells']})" for nm in ("all", "new", "old_fail", "old_kept", "old_fail_new", "old_kept_new")})
print("luna missing", out["luna_missing"], out["luna_bounds"])
print("useful", out["useful"])
print("agree", out["agree"], "cost", cost)
