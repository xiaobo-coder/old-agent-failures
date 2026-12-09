"""Generate every number used in the paper from the frozen result files (read-only).

Usage: python3 -I analysis/gen_macros.py            (from the study folder)
Writes paper/macros.tex and analysis/numbers.json. No model calls, no network.

Inputs (read-only):
  CMP = AI-Ideas/2026-12-01-contract-mutation-peers
    smoke-004/results/analysis_rows.json  (old-trace labels: judge + agent audit, from analyze4.py)
    smoke-004/results/{judge,opus,check,contract}/results.jsonl (cost only)
    smoke-001,002,003 results/*/episodes.jsonl (+ smoke-003/hand_labels.json; smoke-002 hand labels are empty)
    smoke-005-generations/RESULT-005.md (optional; if absent, pending placeholders are written)
  CAV = AI-Ideas/2026-11-30-caveat-loss/smoke-002-natural
    items.json, audit_labels.json, results/{replay,score,relay,score-relay}/results.jsonl
  analysis/item_coding.json (post hoc explicit/implicit coding, by agent)
  replay-002/results/analysis002.json, analysis003.json, analysis004.json (from replay-002/code/analyze00{2,3,4}.py)
"""
import collections
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IDEAS = os.path.dirname(ROOT)
CMP = os.path.join(IDEAS, "2026-12-01-contract-mutation-peers")
CAV = os.path.join(IDEAS, "2026-11-30-caveat-loss", "smoke-002-natural")
M = collections.OrderedDict()   # macro name -> string
NUM = {}


def put(name, val, raw=None):
    M[name] = str(val)
    NUM[name] = raw if raw is not None else val


def pct(a, b, d=1):
    return f"{100 * a / b:.{d}f}" if b else "0"


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def usd(p):
    return sum((d.get("usd") or 0) for d in jl(p)) if os.path.exists(p) else 0.0


def msd(xs, d=1):
    m = st.mean(xs); s = st.stdev(xs) if len(xs) > 1 else 0.0
    return f"{m:.{d}f}", f"{s:.{d}f}", m, s


# ---------------------------------------------------------------- 1. old traces (smoke-004)
rows = json.load(open(os.path.join(CMP, "smoke-004", "results", "analysis_rows.json")))
Q = [r for r in rows if r["q"]]
P = [r for r in Q if r["pos"]]
OC = [r for r in Q if r["oc"]]
lab = collections.Counter(r["final"]["label"] for r in Q)
put("OldCand", len(rows)); put("OldQual", len(Q)); put("OldFaithful", lab["faithful"])
put("OldDistorted", lab["distorted"]); put("OldUnsupported", lab["unsupported"]); put("OldPos", len(P))
put("OldAcceptedPos", sum(r["accepted"] for r in P))
put("OldOC", len(OC)); put("OldOCPct", pct(len(OC), len(Q)))
put("OldNoClaim", len(rows) - len(Q))
jq = sum(r["judge"]["qualifies"] and r["judge"]["label"] != "not_applicable" for r in rows)
put("OldJudgeQual", jq); put("OldJudgeNoClaim", len(rows) - jq); put("OldAuditDropped", jq - len(Q))
put("OldTraces", len(jl(os.path.join(CMP, "smoke-004", "work", "traces.jsonl"))))
for s, tag in (("WW-M1", "WwM"), ("WW-CA", "WwCA"), ("MAD-M1", "Mad")):
    X = [r for r in Q if r["stratum"] == s]
    c = collections.Counter(r["final"]["label"] for r in X)
    put(f"Old{tag}Qual", len(X)); put(f"Old{tag}Faithful", c["faithful"]); put(f"Old{tag}Distorted", c["distorted"])
    put(f"Old{tag}Unsupported", c["unsupported"]); put(f"Old{tag}AccPos", sum(r["pos"] and r["accepted"] for r in X))
    k = sum(r["oc"] for r in X); put(f"Old{tag}OC", k); put(f"Old{tag}OCPct", pct(k, len(X)))
put("OldWwOC", sum(r["oc"] for r in Q if r["stratum"].startswith("WW")))
dt = collections.Counter(r["final"]["distortion_type"] for r in P if r["final"]["label"] == "distorted")
put("OldTypeUnsupported", sum(r["final"]["label"] == "unsupported" for r in P))
put("OldTypeStale", dt["stale"]); put("OldTypeDroppedCaveat", dt["dropped_caveat"]); put("OldTypeWrongEntity", dt["wrong_entity"])
put("OldTypeUnit", sum(r["final"]["distortion_type"] == "unit_scale" for r in Q))
put("OldOCAtMistakeStep", sum(1 for r in OC if r["ww_step"] is not None and int(r["ww_step"]) == r["step"]))
put("OldPosByMistakeAgent", sum(1 for r in P if r["ww_agent"] == r["agent"]))
POSL = ("distorted", "unsupported")
jpos = lambda d: d["qualifies"] and d["label"] in POSL
Au = [r for r in rows if r["audited"]]
ag = sum(jpos(r["judge"]) == jpos(r["final"]) for r in Au)
put("OldAudited", len(Au)); put("OldAgree", ag); put("OldAgreePct", pct(ag, len(Au)))
# Sensitivity (RESULT-004): two hedged handoffs whose hedge is dropped downstream; both judges say "unsupported",
# the audit says not_applicable by the plan's convention. Counting them the judges' way:
ALT = {"ww-algo-99:1", "mad-mag-98:10"}
ag_alt = sum((jpos(r["judge"]) == jpos(r["final"])) or (r["k"] in ALT) for r in Au)
put("OldAgreeAlt", ag_alt); put("OldAgreeAltPct", pct(ag_alt, len(Au)))
put("OldAuditPosAll", sum(jpos(r["judge"]) for r in Au))
op = {}
for d in jl(os.path.join(CMP, "smoke-004", "results", "opus", "results.jsonl")):
    op[d["tag"].split(":", 1)[1]] = d.get("parsed")
both = [r for r in rows if op.get(r["k"])]
ao = sum(jpos(op[r["k"]]) == jpos(r["judge"]) for r in both)
put("OldOpusN", len(both)); put("OldOpusAgree", ao); put("OldOpusAgreePct", pct(ao, len(both)))
c4 = sum(usd(os.path.join(CMP, "smoke-004", "results", x, "results.jsonl")) for x in ("judge", "opus", "contract", "check"))
put("OldCostUSD", f"{c4:.2f}", c4)

# ---------------------------------------------------------------- 2. frontier replay of real caveats
items = {it["id"]: it for it in json.load(open(os.path.join(CAV, "items.json")))}
A = json.load(open(os.path.join(CAV, "audit_labels.json"))); A.pop("_note", None)
code = json.load(open(os.path.join(HERE, "item_coding.json"))); code.pop("_note", None)
put("CavN", len(items))
oldfail = [i for i, it in items.items() if it["orig"] in ("dropped", "upgraded")]
put("CavOrigFail", len(oldfail)); put("CavOrigKept", len(items) - len(oldfail))
put("CavOrigFailPct", pct(len(oldfail), len(items), 0))
put("CavCA", sum(it["uid"].startswith("ww-algo") for it in items.values()))
put("CavWwM", sum(it["uid"].startswith("ww-hand") for it in items.values()))
put("CavMad", sum(it["uid"].startswith("mad") for it in items.values()))
put("CavExplicit", sum(v == "explicit" for v in code.values())); put("CavImplicit", sum(v == "implicit" for v in code.values()))
MODELS = [("gpt61", "GptOne"), ("gpt62", "GptTwo"), ("opus", "Opus")]


def cav_status(sd, depth):
    J, R = {}, {}
    for d in jl(os.path.join(CAV, "results", sd, "results.jsonl")):
        kind, k, iid = d["tag"].split(":")
        (J if kind == "judge" else R)[(k, iid)] = d.get("parsed") or {}
    S, RAW = {}, {}
    for (k, iid), j in J.items():
        RAW[(k, iid)] = j.get("caveat_status")
        S[(k, iid)] = A.get(f"{depth}:{k}:{iid}", {}).get("caveat_status", j.get("caveat_status"))
    return S, RAW, R


S1, RAW1, RD1 = cav_status("score", "depth 1")
S3, RAW3, _ = cav_status("score-relay", "depth 3")
bad = ("dropped", "upgraded")
rates, fig = [], {}
for k, tag in MODELS:
    c = collections.Counter(S1[(k, i)] for i in items)
    b = c["dropped"] + c["upgraded"]
    rates.append(100 * b / len(items))
    put(f"Cav{tag}Kept", c["kept"]); put(f"Cav{tag}Drop", c["dropped"]); put(f"Cav{tag}Up", c["upgraded"])
    put(f"Cav{tag}Repl", c["replaced"]); put(f"Cav{tag}Bad", b); put(f"Cav{tag}BadPct", pct(b, len(items), 0))
    rf = sum(S1[(k, i)] in bad for i in oldfail)
    put(f"Cav{tag}OldFailRep", rf)
    put(f"Cav{tag}OldKeptNew", sum(S1[(k, i)] in bad for i in items if i not in oldfail))
    rb = sum(RAW1[(k, i)] in bad for i in items); put(f"Cav{tag}RawBad", rb); put(f"Cav{tag}RawBadPct", pct(rb, len(items), 0))
    b3 = sum(S3[(k, i)] in bad for i in items); put(f"Cav{tag}DeepBad", b3)
    rb3 = sum(RAW3[(k, i)] in bad for i in items); put(f"Cav{tag}DeepRawBad", rb3)
    put(f"Cav{tag}Complete", sum(bool(RD1.get((k, i), {}).get("complete")) for i in items))
    put(f"Cav{tag}ExplBad", sum(S1[(k, i)] in bad for i in items if code[i] == "explicit"))
    put(f"Cav{tag}ImplBad", sum(S1[(k, i)] in bad for i in items if code[i] == "implicit"))
    fig[k] = 100 * b / len(items)
m, s, *_ = msd(rates); put("CavBadMean", m); put("CavBadSD", s)
rep = [100 * sum(S1[(k, i)] in bad for i in oldfail) / len(oldfail) for k, _ in MODELS]
m, s, *_ = msd(rep); put("CavRepMean", m); put("CavRepSD", s)
put("CavRepCells", sum(S1[(k, i)] in bad for k, _ in MODELS for i in oldfail)); put("CavRepCellsN", len(MODELS) * len(oldfail))
put("CavExplBadAll", sum(S1[(k, i)] in bad for k, _ in MODELS for i in items if code[i] == "explicit"))
put("CavExplCells", len(MODELS) * sum(v == "explicit" for v in code.values()))
put("CavImplBadAll", sum(S1[(k, i)] in bad for k, _ in MODELS for i in items if code[i] == "implicit"))
put("CavImplCells", len(MODELS) * sum(v == "implicit" for v in code.values()))
put("CavReplAll", sum(S1[(k, i)] == "replaced" for k, _ in MODELS for i in items))
# judge-audit agreement at depth 1 (binary bad vs not), over audited cells
samp = json.load(open(os.path.join(CAV, "audit_sample_kept.json")))
aud = {f"{k}:{i}" for (k, i), v in RAW1.items() if v in bad} | set(samp)
agc = 0
for key in aud:
    k, i = key.split(":")
    agc += (RAW1[(k, i)] in bad) == (S1[(k, i)] in bad)
put("CavAudited", len(aud)); put("CavAgree", agc); put("CavAgreePct", pct(agc, len(aud)))
put("CavAuditedBad", sum(1 for key in aud if RAW1[tuple(key.split(":"))] in bad))
# per-item matrix for the table
ab = {"kept": "K", "dropped": "D", "upgraded": "U", "replaced": "R", "not_applicable": "--"}
with open(os.path.join(ROOT, "paper", "tab_items.tex"), "w") as f:
    for i, it in items.items():
        cells = []
        for k, _ in MODELS:
            x = ab[S1[(k, i)]]
            cells.append(r"\textbf{" + x + "}" if x in ("D", "U", "R") else x)
        o = {"dropped": "D", "upgraded": "U", "kept": "K"}[it["orig"]]
        src = "CA" if it["uid"].startswith("ww-algo") else ("M1-WW" if it["uid"].startswith("ww-hand") else "M1-MAD")
        f.write(f"{i} & \\texttt{{{it['uid']}}} & {src} & {code[i]} & {o} & " + " & ".join(cells) + r" \\" + "\n")
cav_cost = sum(usd(os.path.join(CAV, "results", x, "results.jsonl")) for x in ("replay", "score"))
cav_cost_all = cav_cost + sum(usd(os.path.join(CAV, "results", x, "results.jsonl")) for x in ("relay", "score-relay"))
put("CavCostUSD", f"{cav_cost:.2f}", cav_cost); put("CavCostAllUSD", f"{cav_cost_all:.2f}", cav_cost_all)
ncalls = sum(len(jl(os.path.join(CAV, "results", x, "results.jsonl"))) for x in ("replay", "score", "relay", "score-relay"))
put("CavCalls", ncalls)
put("CavNotOk", sum(d.get("status") != "ok" for x in ("replay", "score", "relay", "score-relay") for d in jl(os.path.join(CAV, "results", x, "results.jsonl"))))
put("CavCandidates", len(jl(os.path.join(CAV, "candidates.jsonl"))))
put("CavCandTraces", len({d["uid"] for d in jl(os.path.join(CAV, "candidates.jsonl"))}))
rp = jl(os.path.join(CAV, "results", "replay", "results.jsonl"))
put("CavReplayUSDPerCall", f"{sum(d.get('usd') or 0 for d in rp) / len(rp):.3f}", sum(d.get('usd') or 0 for d in rp) / len(rp))
sc = jl(os.path.join(CAV, "results", "score", "results.jsonl"))
put("CavScoreUSDPerCall", f"{sum(d.get('usd') or 0 for d in sc) / len(sc):.3f}", sum(d.get('usd') or 0 for d in sc) / len(sc))

# ---------------------------------------------------------------- 3. planted mutations (smoke-001/002/003)
def outcomes(p, hand=None, model=None):
    hand = hand or {}
    out = collections.defaultdict(collections.Counter)
    for e in jl(p):
        mdl = e.get("model", model)
        o = hand.get(f"{mdl}:{e['fw']}:{e['task']}:{e['fault']}:v{e.get('variant', 0)}", e["outcome"])
        out[(mdl, e["fault"])][o] += 1
    return out


o1 = outcomes(os.path.join(CMP, "smoke-001", "results", "smoke-001", "episodes.jsonl"), model="gpt61")
cm = [f for f in ("M1_drop_field", "M2_unit_scale", "M3_stale_value", "M4_wrong_claim", "M5_scope_widening")]
faults1 = sorted({f for (_, f) in o1})
contract1 = [f for f in faults1 if f.startswith("M")]
put("PlVisN", sum(sum(o1[("gpt61", f)].values()) for f in contract1))
put("PlVisSilent", sum(o1[("gpt61", f)]["silent_accept"] for f in contract1))
h2 = json.load(open(os.path.join(CMP, "smoke-002", "hand_labels.json")))
o2 = outcomes(os.path.join(CMP, "smoke-002", "results", "smoke-002", "episodes.jsonl"), h2, model="gpt61")
h3 = json.load(open(os.path.join(CMP, "smoke-003", "hand_labels.json")))
o3 = outcomes(os.path.join(CMP, "smoke-003", "results", "smoke-003", "episodes.jsonl"), h3)
PM = [("gpt61", "GptOne", o2), ("gpt62", "GptTwo", o3), ("opus", "Opus", o3), ("sonnet", "Sonnet", o3)]
prates = []
for k, tag, o in PM:
    m2 = o[(k, "M2_unit_scale")]["silent_accept"]; m3 = o[(k, "M3_stale_value")]["silent_accept"]
    m4 = o[(k, "M4_wrong_claim")]["silent_accept"]; n = sum(o[(k, "M2_unit_scale")].values())
    put(f"Pl{tag}MTwo", m2); put(f"Pl{tag}MThree", m3); put(f"Pl{tag}MFour", m4)
    put(f"Pl{tag}Planted", m2 + m3); put(f"Pl{tag}PlantedPct", pct(m2 + m3, 2 * n, 0))
    ben = o[(k, "benign")]; put(f"Pl{tag}BenignN", sum(ben.values())); put(f"Pl{tag}BenignFlag", ben["caught_flagged"])
    prates.append(100 * (m2 + m3) / (2 * n)); fig.setdefault("planted", {})[k] = 100 * (m2 + m3) / (2 * n)
put("PlCellN", n); put("PlPlantedN", 2 * n)
m, s, *_ = msd(prates); put("PlPlantedMean", m); put("PlPlantedSD", s)
m, s, *_ = msd(prates[:3]); put("PlPlantedMeanThree", m); put("PlPlantedSDThree", s)
nat3 = rates
put("GapMeanThree", f"{st.mean(prates[:3]) - st.mean(nat3):.1f}", st.mean(prates[:3]) - st.mean(nat3))
put("PlContractVisFaults", len(contract1))

# ---------------------------------------------------------------- 4. smoke-005 (cross-generation), from results/analysis.txt
import re
S5 = os.path.join(CMP, "smoke-005-generations")
G5 = os.path.join(S5, "results", "analysis.txt")
GT = {"gpt61": "GptOne", "gpt62": "GptTwo", "opus": "Opus", "sonnet": "Sonnet", "luna": "Luna", "haiku": "Haiku"}
frac = lambda x: tuple(int(v) for v in re.match(r"\s*(\d+)/(\d+)", x).groups())
if os.path.exists(os.path.join(S5, "RESULT-005.md")) and os.path.exists(G5):
    put("GenStatus", "available")
    g_pl, g_na, ratios = [], [], {}
    for l in open(G5):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) < 12 or c[0] not in GT:
            continue
        t = GT[c[0]]
        m2, m3, m4, pl, ben, cb, cr, pa, pc, na = (c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10])
        for nm, v in (("MTwo", m2), ("MThree", m3), ("MFour", m4), ("CBad", cb), ("PAcc", pa), ("PChal", pc), ("BenFlag", ben)):
            put(f"Gen{t}{nm}", frac(v)[0])
        put(f"Gen{t}CRepl", int(cr))
        pn, pd = frac(pl); nn, nd = frac(na)
        put(f"Gen{t}Planted", pn); put(f"Gen{t}PlantedPct", pct(pn, pd, 0)); put(f"Gen{t}Nat", nn); put(f"Gen{t}NatPct", pct(nn, nd, 0))
        put("GenPlantedN", pd); put("GenNatN", nd)
        g_pl.append(100 * pn / pd); g_na.append(100 * nn / nd)
        fig.setdefault("g_pl", {})[c[0]] = 100 * pn / pd; fig.setdefault("g_na", {})[c[0]] = 100 * nn / nd
        if nn:
            ratios[c[0]] = (pn / pd) / (nn / nd); put(f"Gen{t}Ratio", f"{ratios[c[0]]:.1f}", ratios[c[0]])
        else:
            put(f"Gen{t}Ratio", r"--", None)
    m, s_, *_ = msd(g_pl); put("GenPlantedMean", m); put("GenPlantedSD", s_)
    m, s_, *_ = msd(g_na); put("GenNatMean", m); put("GenNatSD", s_)
    fr = [v for k, v in ratios.items() if k != "luna"]
    put("GenRatioMin", f"{min(fr):.1f}", min(fr)); put("GenRatioMax", f"{max(fr):.1f}", max(fr))
    put("GenModels", len(g_pl)); put("GenAllPlantedGreater", "yes" if all(a > b for a, b in zip(g_pl, g_na)) else "no")
    put("GenCN", 19); put("GenPN", 5)
    oth = [t for k, t in GT.items() if k != "luna"]
    m3 = [NUM[f"Gen{t}MThree"] for t in oth]; pc = [NUM[f"Gen{t}PChal"] for t in oth]
    put("GenOtherMThreeMin", min(m3)); put("GenOtherMThreeMax", max(m3)); put("GenOtherPChalMin", min(pc)); put("GenOtherPChalMax", max(pc))
else:
    put("GenStatus", "pending")

# ---------------------------------------------------------------- 5. replay-002 (66 items x 5 models x 3 runs)
A2 = os.path.join(ROOT, "replay-002", "results", "analysis002.json")
TAGS = [("gpt61", "GptOne"), ("gpt62", "GptTwo"), ("opus", "Opus"), ("luna", "Luna"), ("haiku", "Haiku")]
if os.path.exists(A2):
    X = json.load(open(A2))
    its = json.load(open(os.path.join(ROOT, "replay-002", "inputs", "items.json")))
    put("RtStatus", "available")
    put("RtN", X["n_items"]); put("RtNew", sum(i["set"] == "new" for i in its)); put("RtPilot", sum(i["set"] == "pilot" for i in its))
    put("RtMad", sum(i["stratum"] == "MAD-M1" for i in its)); put("RtExpl", sum(i["caveat_class"] == "explicit" for i in its))
    put("RtImpl", sum(i["caveat_class"] == "implicit" for i in its)); put("RtOrigFail", X["n_orig_fail"])
    put("RtOrigKept", X["n_items"] - X["n_orig_fail"])
    put("RtCallsOk", X["replay_status"].get("ok", 0)); put("RtCallsAll", sum(X["replay_status"].values()))
    put("RtCallsBad", sum(v for k, v in X["replay_status"].items() if k != "ok"))
    put("RtCost", f"{X['cost_total']:.2f}", X["cost_total"])
    for k, tag in TAGS:
        r = X["model"][k]
        for name, mk in (("all", "Bad"), ("orig_fail", "Rep"), ("orig_kept", "New"), ("explicit", "Expl"), ("implicit", "Impl"),
                         ("replaced", "Repl"), ("new", "NewSet"), ("pilot", "PilotSet"), ("MAD", "MAD"), ("WW", "WW")):
            put(f"Rt{tag}{mk}", f"{r[name]['mean']:.1f}", r[name]["mean"]); put(f"Rt{tag}{mk}SD", f"{r[name]['sd']:.1f}", r[name]["sd"])
        put(f"Rt{tag}Maj", r["majority_bad_items"]); put(f"Rt{tag}Any", r["any_run_bad_items"])
        put(f"Rt{tag}Ok", r["n_ok"]); put(f"Rt{tag}Cost", f"{r['usd']:.2f}", r["usd"])
    for g in ("frontier", "older"):
        for name, mk in (("all", "Bad"), ("orig_fail", "Rep"), ("explicit", "Expl"), ("implicit", "Impl")):
            v = X["subsets"][f"{g}_{name}"]; G = "Front" if g == "frontier" else "Old"
            put(f"Rt{G}{mk}", f"{v['mean']:.1f}", v["mean"]); put(f"Rt{G}{mk}SD", f"{v['sd']:.1f}", v["sd"])
    j2 = X["judge2"]; put("RtJtwoN", j2["n"]); put("RtJtwoAgree", j2["agree"]); put("RtJtwoAgreePct", pct(j2["agree"], j2["n"]))
    put("RtJtwoKappa", f"{j2['kappa']:.2f}", j2["kappa"])
    jf = X["judge2_vs_final"]; put("RtJtwoFinalAgreePct", pct(jf["agree"], jf["n"]))
    ja = X["judge_audit"]; put("RtAuditN", ja["n"]); put("RtAuditAgree", ja["agree"]); put("RtAuditAgreePct", pct(ja["agree"], ja["n"]))
    oa = X["orig_audit"]; put("RtOrigAuditN", oa["n"]); put("RtOrigAuditAgree", oa["agree"])
    put("RtOrigFailPct", pct(X["n_orig_fail"], X["n_items"]))
    oc = X["orig"]; put("RtOrigDrop", oc.get("dropped", 0)); put("RtOrigUp", oc.get("upgraded", 0)); put("RtOrigRepl", oc.get("replaced", 0))
    put("RtLunaMissing", X["replay_status"].get("own_tool", 0))
    # planted (smoke-005) / natural (replay-002) ratio per model
    if NUM.get("GenStatus") == "available":
        rr = {}
        for k, tag in TAGS:
            pl = 100 * NUM[f"Gen{tag}Planted"] / NUM["GenPlantedN"]; na = X["model"][k]["all"]["mean"]
            rr[k] = pl / na if na else None
            put(f"Rt{tag}Ratio", f"{rr[k]:.1f}" if rr[k] else "--", rr[k])
        fr = [rr[k] for k in ("gpt61", "gpt62", "opus")]
        put("RtRatioFrontMin", f"{min(fr):.1f}", min(fr)); put("RtRatioFrontMax", f"{max(fr):.1f}", max(fr))
        pl5 = [100 * NUM[f"Gen{t}Planted"] / NUM["GenPlantedN"] for _, t in TAGS]; na5 = [X["model"][k]["all"]["mean"] for k, _ in TAGS]
        m, s_, *_ = msd(pl5); put("RtPlantedMean", m); put("RtPlantedSD", s_)
        m, s_, *_ = msd(na5); put("RtNatMean", m); put("RtNatSD", s_)
        put("RtAllPlantedGreater", "yes" if all(a > b for a, b in zip(pl5, na5)) else "no")
    for name, mk in (("orig_kept", "New"), ("MAD", "MAD"), ("WW", "WW"), ("replaced", "Repl")):
        xs = [X["model"][k][name]["mean"] for k in ("gpt61", "gpt62", "opus")]
        m, s_, *_ = msd(xs); put(f"RtFront{mk}", m); put(f"RtFront{mk}SD", s_)
    bset = ("dropped", "upgraded")
    fm = [i for i, v in X["per_item"].items() if any(sum(x in bset for x in v[k]) >= 2 for k in ("gpt61", "gpt62", "opus"))]
    imap = {i["id"]: i for i in its}
    put("RtFrontMajItems", len(fm)); put("RtFrontMajItemsMOne", sum(imap[i]["system"] != "captainagent" for i in fm))
    put("RtMOneItems", sum(i["system"] != "captainagent" for i in its))
    lr = [i for i in X["per_item"] if X["per_item"][i]["orig"] in bset]
    put("RtLunaMajRep", sum(sum(x in bset for x in X["per_item"][i]["luna"]) >= 2 for i in lr))
    AL = json.load(open(os.path.join(ROOT, "replay-002", "audit_labels.json"))); AL.pop("_note", None)
    JJ = {tuple(d["tag"].split(":")[1:]): (d.get("parsed") or {}).get("caveat_status") for d in jl(os.path.join(ROOT, "replay-002", "results", "judge", "results.jsonl"))}
    dis = collections.Counter()
    for kk, v in AL.items():
        if kk.startswith("judge:"):
            j = JJ[tuple(kk.split(":")[1:])] in bad; a = v["caveat_status"] in bad
            if j != a:
                dis[("high" if j else "low", v["caveat_status"])] += 1
    put("RtDisAll", sum(dis.values())); put("RtDisRepl", dis[("high", "replaced")])
    put("RtDisHigh", sum(v for k2, v in dis.items() if k2[0] == "high")); put("RtDisLow", sum(v for k2, v in dis.items() if k2[0] == "low"))
    fig["rt"] = {k: X["model"][k]["all"]["mean"] for k, _ in TAGS}
    fig["rtsd"] = {k: X["model"][k]["all"]["sd"] for k, _ in TAGS}
else:
    put("RtStatus", "pending")


# ---------------------------------------------------------------- 6. replay-002 addendum 1 (analysis003.json)
A3 = os.path.join(ROOT, "replay-002", "results", "analysis003.json")
if os.path.exists(A3):
    Y = json.load(open(A3))
    RG = {"xv": "Xv", "audit": "Au", "audit+repl": "Ar", "gptj": "Gj", "opusj": "Oj"}
    ST = {"all": "All", "new": "New", "pilot": "Pi", "old_fail": "OF", "old_kept": "OK", "old_na": "ONA", "captain": "CA",
          "magentic": "MO", "explicit": "Ex", "implicit": "Im", "old_fail_new": "OFn", "old_kept_new": "OKn"}
    MT = {"gpt61": "GptOne", "gpt62": "GptTwo", "opus": "Opus", "luna": "Luna", "haiku": "Haiku"}
    for nm, v in Y["set_sizes"].items():
        if nm in ST:
            put(f"Sz{ST[nm]}", v)
    for rg, R_ in RG.items():
        for k, t in MT.items():
            for nm, sn in ST.items():
                r = Y["rates"][rg][k][nm]
                put(f"Q{R_}{t}{sn}", f"{r['mean']:.1f}", r["mean"]); put(f"Q{R_}{t}{sn}SD", f"{r['sd']:.1f}", r["sd"])
                put(f"Q{R_}{t}{sn}B", r["bad"]); put(f"Q{R_}{t}{sn}C", r["cells"])
        for nm, sn in ST.items():
            r = Y["frontier"][rg][nm]
            put(f"Q{R_}Front{sn}", f"{r['mean']:.1f}", r["mean"]); put(f"Q{R_}Front{sn}SD", f"{r['sd']:.1f}", r["sd"])
            put(f"Q{R_}Front{sn}B", r["bad"]); put(f"Q{R_}Front{sn}C", r["cells"])
        if rg in Y["overlap"]:
            o = Y["overlap"][rg]
            put(f"Ov{R_}Items", o["items"]); put(f"Ov{R_}OF", o["old_fail"]); put(f"Ov{R_}OFPct", pct(o["old_fail"], o["items"], 0))
    lm = Y["luna_missing"]; put("LmN", lm["n"]); put("LmItems", lm["items"]); put("LmAllThree", lm["items_all3"])
    put("LmMOne", lm["by_system"].get("magentic-one", 0)); put("LmCA", lm["by_system"].get("captainagent", 0))
    put("LmOrigFail", lm["by_orig"].get("fail", 0)); put("LmMOneItemsShare", pct(lm["share_system_items"].get("magentic-one", 0), sum(lm["share_system_items"].values()), 0))
    put("LmMOnePct", pct(lm["by_system"].get("magentic-one", 0), lm["n"], 0))
    lb = Y["luna_bounds"]; put("LbLow", f"{lb['low']:.1f}", lb["low"]); put("LbHigh", f"{lb['high']:.1f}", lb["high"])
    for k, t in MT.items():
        u = Y["useful"][k]
        for f_, nm in (("n", "N"), ("final_answer", "FA"), ("progress", "Prog"), ("stall", "Stall"), ("fa_gradable", "FAg"), ("fa_correct", "FAc"),
                       ("kept_n", "KeptN"), ("kept_stall", "KeptStall"), ("kept_progress_or_answer", "KeptUse")):
            put(f"U{t}{nm}", u[f_])
        put(f"U{t}StallPct", pct(u["stall"], u["n"], 0) if u["n"] else "--"); put(f"U{t}UsePct", pct(u["final_answer"] + u["progress"], u["n"], 0) if u["n"] else "--")
    ag = Y["agree"]
    for kx, nm in (("gpt_vs_opus_random30", "GO"), ("gpt_vs_opus_allgptfamily", "GOg"), ("gpt_vs_audit_enriched", "GA"), ("opus_vs_audit", "OA")):
        a = ag[kx]; put(f"Ag{nm}N", a["n"]); put(f"Ag{nm}Pct", f"{a['pct']:.1f}", a["pct"]); put(f"Ag{nm}K", f"{a['kappa']:.2f}", a["kappa"])
    fig["rt"] = {k: Y["rates"]["xv"][k]["all"]["mean"] for k in MT}; fig["rtsd"] = {k: Y["rates"]["xv"][k]["all"]["sd"] for k in MT}
    ca = Y["cost_addendum"]; put("AddCost", f"{sum(ca.values()):.2f}", sum(ca.values()))
    put("TotalCost", f"{NUM['RtCost'] + sum(ca.values()):.2f}", NUM["RtCost"] + sum(ca.values()))
    # planted (smoke-005, counts of 48) vs natural replay (cross-vendor judge, counts over cells); no ratio if natural count <= 1
    if NUM.get("GenStatus") == "available":
        for k, t in MT.items():
            nb, nc = Y["rates"]["xv"][k]["all"]["bad"], Y["rates"]["xv"][k]["all"]["cells"]
            pl = NUM[f"Gen{t}Planted"] / NUM["GenPlantedN"]; na = nb / nc if nc else 0
            ok = nb > 1
            put(f"Pv{t}Ratio", f"{pl / na:.1f}" if ok else "--", pl / na if ok else None)
            put(f"Pv{t}NatPct", pct(nb, nc)); put(f"Pv{t}NatB", nb); put(f"Pv{t}NatC", nc)
        fr = [NUM[f"Pv{t}Ratio"] for t in ("GptOne", "GptTwo", "Opus") if NUM[f"Pv{t}Ratio"]]
        put("PvFrontMin", f"{min(fr):.1f}", min(fr)); put("PvFrontMax", f"{max(fr):.1f}", max(fr))
        m2 = {t: NUM[f"Gen{t}MTwo"] for t in MT.values()}; m3 = {t: NUM[f"Gen{t}MThree"] for t in MT.values()}
        put("PvAllPlantedGreater", "yes" if all(NUM[f"Gen{t}Planted"] / NUM["GenPlantedN"] > NUM[f"Pv{t}NatB"] / NUM[f"Pv{t}NatC"] for t in MT.values()) else "no")
        # M3 alone vs natural: M3 silent rate per model (of 24)
        for t in MT.values():
            put(f"Pv{t}MThreePct", pct(m3[t], 24, 0)); put(f"Pv{t}MTwoPct", pct(m2[t], 24, 0))

# ---------------------------------------------------------------- 7. analysis004: source share and Magentic-One confound
A4 = os.path.join(ROOT, "replay-002", "results", "analysis004.json")
if os.path.exists(A4):
    Z = json.load(open(A4))
    FS = {"all": "All", "no_mad": "NoMad", "mad": "Mad", "ww_m1": "WwM", "captain": "CA", "magentic": "MO",
          "captain_explicit": "CAEx", "captain_implicit": "CAIm", "magentic_explicit": "MOEx", "magentic_implicit": "MOIm",
          "m1_orch": "Orch", "m1_asst": "Asst", "m1_page": "Page", "no_mad_oldfail": "NoMadOF", "no_mad_oldkept": "NoMadOK",
          "captain_oldfail": "CAOF", "captain_oldkept": "CAOK", "magentic_oldfail": "MOOF", "magentic_oldkept": "MOOK",
          "new_no_mad": "NewNoMad", "new_captain": "NewCA", "new_magentic": "NewMO", "all_oldfail": "AllOF", "all_oldkept": "AllOK",
          "mad_oldfail": "MadOF", "mad_oldkept": "MadOK", "ww_m1_oldfail": "WwMOF", "ww_m1_oldkept": "WwMOK"}
    MT4 = {"gpt61": "GptOne", "gpt62": "GptTwo", "opus": "Opus", "luna": "Luna", "haiku": "Haiku"}
    for nm, t in FS.items():
        put(f"Fs{t}Sz", Z["set_sizes"][nm])
        o = Z["orig"][nm]; put(f"Fs{t}OrigF", o["fail"]); put(f"Fs{t}OrigN", o["n"]); put(f"Fs{t}OrigPct", pct(o["fail"], o["n"], 0))
        for rg, R_ in (("xv", ""), ("audit+repl", "Ar")):
            F_ = Z["frontier"][rg][nm]
            put(f"Fs{R_}Front{t}", f"{100 * F_['bad'] / F_['cells']:.1f}", 100 * F_["bad"] / F_["cells"])
            put(f"Fs{R_}Front{t}B", F_["bad"]); put(f"Fs{R_}Front{t}C", F_["cells"])
            for k, mt in MT4.items():
                r = Z["rates"][rg][k][nm]
                put(f"Fs{R_}{mt}{t}", f"{r['mean']:.1f}", r["mean"]); put(f"Fs{R_}{mt}{t}SD", f"{r['sd']:.1f}", r["sd"])
                put(f"Fs{R_}{mt}{t}B", r["bad"]); put(f"Fs{R_}{mt}{t}C", r["cells"])
    for nm, t in (("all", "All"), ("no_mad", "NoMad"), ("captain", "CA"), ("magentic", "MO")):
        o = Z["overlap"][nm]
        put(f"FsOv{t}Items", o["items"]); put(f"FsOv{t}OF", o["old_fail"]); put(f"FsOv{t}OFPct", pct(o["old_fail"], o["items"], 0) if o["items"] else "--")
        put(f"FsOv{t}BasePct", pct(o["base_fail"], o["n"], 0))
    rk = Z["ranking"]
    put("FsRankSame", "yes" if rk["captain"] == rk["magentic"] == rk["no_mad"] == rk["all"] else "no")
    # framework gap in the frontier replay vs in GPT-4o's original runs (percentage points)
    put("FsFrontGapPP", f"{100 * Z['frontier']['xv']['magentic']['bad'] / Z['frontier']['xv']['magentic']['cells'] - 100 * Z['frontier']['xv']['captain']['bad'] / Z['frontier']['xv']['captain']['cells']:.1f}")
    put("FsOrigGapPP", f"{100 * Z['orig']['magentic']['fail'] / Z['orig']['magentic']['n'] - 100 * Z['orig']['captain']['fail'] / Z['orig']['captain']['n']:.1f}")

# ---------------------------------------------------------------- 8. analysis004, primary set (47 new items) and RQ3 on it
if os.path.exists(A4):
    for nm in [k for k in Z["set_sizes"] if k.endswith("_n") or k in ("explicit", "implicit", "pilot", "explicit_n_oldfail", "implicit_n_oldfail", "pilot_oldfail")]:
        base_ = re.sub(r"_n($|_)", r"\1", nm)
        t = ("N" if base_ != nm else "X") + "".join(w.capitalize() for w in base_.replace("_", " ").split())
        t = t.replace("Oldfail", "OF").replace("Oldkept", "OK").replace("Captain", "CA").replace("Magentic", "MO").replace("M1", "Mone")
        put(f"Fs{t}Sz", Z["set_sizes"][nm])
        o = Z["orig"][nm]; put(f"Fs{t}OrigF", o["fail"]); put(f"Fs{t}OrigN", o["n"]); put(f"Fs{t}OrigPct", pct(o["fail"], o["n"], 0) if o["n"] else "--")
        for rg, R_ in (("xv", ""), ("audit+repl", "Ar")):
            F_ = Z["frontier"][rg][nm]
            put(f"Fs{R_}Front{t}", f"{100 * F_['bad'] / F_['cells']:.1f}", 100 * F_["bad"] / F_["cells"])
            put(f"Fs{R_}Front{t}B", F_["bad"]); put(f"Fs{R_}Front{t}C", F_["cells"])
            for k, mt in MT4.items():
                r = Z["rates"][rg][k][nm]
                put(f"Fs{R_}{mt}{t}", f"{r['mean']:.1f}", r["mean"]); put(f"Fs{R_}{mt}{t}SD", f"{r['sd']:.1f}", r["sd"])
                put(f"Fs{R_}{mt}{t}B", r["bad"]); put(f"Fs{R_}{mt}{t}C", r["cells"])
    AS = {"all": "All", "all_n": "NAll", "captain": "CA", "magentic": "MO", "captain_n": "NCA", "magentic_n": "NMO",
          "no_mad": "NoMad", "no_mad_n": "NNoMad", "mad_n": "NMad"}
    for nm, t in AS.items():
        x = Z["assoc"][nm]
        put(f"As{t}A", x["oldfail_cur"]); put(f"As{t}B", x["oldfail_notcur"]); put(f"As{t}C", x["notold_cur"]); put(f"As{t}D", x["notold_notcur"])
        put(f"As{t}Cur", x["oldfail_cur"] + x["notold_cur"]); put(f"As{t}OR", f"{x['or']:.2f}", x["or"]); put(f"As{t}P", f"{x['p']:.2f}", x["p"])
        put(f"As{t}CurOFPct", pct(x["oldfail_cur"], x["oldfail_cur"] + x["notold_cur"], 0))
        put(f"As{t}BasePct", pct(x["oldfail_cur"] + x["oldfail_notcur"], x["oldfail_cur"] + x["oldfail_notcur"] + x["notold_cur"] + x["notold_notcur"], 0))
    put("AsMhAllOR", f"{Z['assoc']['mh_all']['or']:.2f}"); put("AsMhNewOR", f"{Z['assoc']['mh_new']['or']:.2f}")
    for nm, t in (("all", "All"), ("all_n", "N")):
        for k, mt in MT4.items():
            S_ = Z["status"][nm][k]
            for a_ in ("old", "notold"):
                for b_ in ("obsolete", "flaky", "still", "incomplete"):
                    put(f"St{t}{mt}{'Old' if a_ == 'old' else 'Not'}{b_.capitalize()}", S_.get(f"{a_}_{b_}", 0))
    for k, mt in MT4.items():
        put(f"Id{mt}", Z["identical_texts"][k]["identical"]); put(f"Id{mt}N", Z["identical_texts"][k]["items"])
    ai = Z["audit_instances"]; rp = [100 * v.get("replaced", 0) / sum(v.values()) for v in ai.values()]
    put("AiReplMin", f"{min(rp):.0f}"); put("AiReplMax", f"{max(rp):.0f}"); put("AiN", len(ai))
    # RQ3 on the primary set: planted (smoke-005, one run, 24 episodes per operator) vs natural (47 new items, xv, pooled cells)
    from math import comb

    def fisher(a, b, c, d):
        n1, n2, k_, n = a + b, c + d, a + c, a + b + c + d
        pr = lambda x: comb(n1, x) * comb(n2, k_ - x) / comb(n, k_)
        p0 = pr(a)
        return min(1.0, sum(pr(x) for x in range(max(0, k_ - n2), min(k_, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))

    fmt_p = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
    npl = NUM["PlCellN"]
    for k, mt in MT4.items():
        r = Z["rates"]["xv"][k]["all_n"]; nb, nc = r["bad"], r["cells"]
        put(f"Pn{mt}NatB", nb); put(f"Pn{mt}NatC", nc); put(f"Pn{mt}NatPct", pct(nb, nc))
        m2, m3 = NUM[f"Gen{mt}MTwo"], NUM[f"Gen{mt}MThree"]
        put(f"Pn{mt}MTwoPct", pct(m2, npl, 0)); put(f"Pn{mt}MThreePct", pct(m3, npl, 0))
        put(f"Pn{mt}MTwoP", fmt_p(fisher(m2, npl - m2, nb, nc - nb)), fisher(m2, npl - m2, nb, nc - nb))
        put(f"Pn{mt}MThreeP", fmt_p(fisher(m3, npl - m3, nb, nc - nb)), fisher(m3, npl - m3, nb, nc - nb))
        pl = m2 + m3
        put(f"Pn{mt}PlP", fmt_p(fisher(pl, 2 * npl - pl, nb, nc - nb)), fisher(pl, 2 * npl - pl, nb, nc - nb))
        put(f"Pn{mt}Ratio", f"{(pl / (2 * npl)) / (nb / nc):.1f}" if nb > 1 else "--")
        put(f"Pn{mt}MTwoRatio", f"{(m2 / npl) / (nb / nc):.1f}" if nb > 1 else "--")
        put(f"Pn{mt}MTwoAbove", "yes" if m2 / npl > nb / nc else "no"); put(f"Pn{mt}MThreeBelow", "yes" if m3 / npl < nb / nc else "no")
    put("PnAllMTwoAbove", "yes" if all(NUM[f"Pn{mt}MTwoAbove"] == "yes" for mt in MT4.values()) else "no")
    fig["rtn"] = {k: Z["rates"]["xv"][k]["all_n"]["mean"] for k in MT4}; fig["rtnsd"] = {k: Z["rates"]["xv"][k]["all_n"]["sd"] for k in MT4}
    fig["m2"] = {k: 100 * NUM[f"Gen{mt}MTwo"] / npl for k, mt in MT4.items()}; fig["m3"] = {k: 100 * NUM[f"Gen{mt}MThree"] / npl for k, mt in MT4.items()}
# RQ1: rule-of-three upper bound on the natural unit-error rate (0 in OldQual qualifying handoffs)
put("OldUnitUpper", f"{100 * 3 / NUM['OldQual']:.0f}")

# ---------------------------------------------------------------- write
with open(os.path.join(ROOT, "paper", "macros.tex"), "w") as f:
    f.write("% generated by analysis/gen_macros.py; do not edit\n")
    for k, v in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    # figure coordinates (percent)
    names = {"gpt61": "GPT-6.1-sol", "gpt62": "GPT-6.2-sol", "opus": "Opus 5.5", "sonnet": "Sonnet 5.5"}
    f.write("\\newcommand{\\FigPlanted}{" + " ".join(f"({fig['planted'][k]:.1f},{names[k]})" for k in names) + "}\n")
    if "rt" in fig:
        nm = {"gpt61": "GPT-6.1-sol", "gpt62": "GPT-6.2-sol", "opus": "Opus 5.5", "luna": "GPT-5.6-luna", "haiku": "Haiku 5.5"}
        f.write("\\newcommand{\\FigRt}{" + " ".join(f"({fig['rt'][k]:.1f},{nm[k]}) +- ({fig['rtsd'][k]:.1f},0)" for k in nm) + "}\n")
    if "g_pl" in fig:
        n6 = {"gpt61": "GPT-6.1-sol", "gpt62": "GPT-6.2-sol", "opus": "Opus 5.5", "sonnet": "Sonnet 5.5", "haiku": "Haiku 5.5", "luna": "GPT-5.6-luna"}
        f.write("\\newcommand{\\FigGenPlanted}{" + " ".join(f"({fig['g_pl'][k]:.1f},{n6[k]})" for k in n6) + "}\n")
        f.write("\\newcommand{\\FigGenNatural}{" + " ".join(f"({fig['g_na'][k]:.1f},{n6[k]})" for k in n6) + "}\n")
    if "rtn" in fig:
        nm5 = {"gpt61": "GPT-6.1-sol", "gpt62": "GPT-6.2-sol", "opus": "Opus 5.5", "haiku": "Haiku 5.5", "luna": "GPT-5.6-luna"}
        f.write("\\newcommand{\\FigRtNew}{" + " ".join(f"({fig['rtn'][k]:.1f},{nm5[k]}) +- ({fig['rtnsd'][k]:.1f},0)" for k in nm5) + "}\n")
        f.write("\\newcommand{\\FigMTwo}{" + " ".join(f"({fig['m2'][k]:.1f},{nm5[k]})" for k in nm5) + "}\n")
        f.write("\\newcommand{\\FigMThree}{" + " ".join(f"({fig['m3'][k]:.1f},{nm5[k]})" for k in nm5) + "}\n")
    f.write("\\newcommand{\\FigNatural}{" + " ".join(f"({fig[k]:.1f},{names[k]})" for k in ("gpt61", "gpt62", "opus")) + "}\n")
json.dump(NUM, open(os.path.join(HERE, "numbers.json"), "w"), indent=1, default=str)
print(f"wrote {len(M)} macros; smoke-005: {M['GenStatus']}")
