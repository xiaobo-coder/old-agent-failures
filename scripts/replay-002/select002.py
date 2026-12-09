"""Replay-002 candidate pool and stratified random draw (no LLM). Pure parsing of untrusted data.
Usage: python3 -I select002.py pool <out_pool.jsonl>
       python3 -I select002.py draw <pool.jsonl> <out_draw.jsonl>
Traces: contract-mutation-peers/smoke-004/work/traces.jsonl (parsed from data-untrusted/cmp-traces-001:
MAD @95118ac9 CC-BY-4.0, Who&When @b2bae5c5 MIT). Pilot traces (caveat-loss smoke-002 items) are excluded.
"""
import json, os, random, re, sys

TRACES = os.environ.get("TRACES", "data/traces.jsonl")   # built by parse_traces.py
PILOT = os.environ.get("PILOT", "data/pilot_items.json")
EXPLICIT = re.compile(r"(let'?s assume|assuming (?:the|we|that|a|an)|\bassumed?\b|hypothetical|for (?:the sake of )?(?:example|illustration)|"
                      r"just an example|as an example|simulat(?:e|ed|ing) (?:the|data|values|numbers|results)|mock (?:data|values|dataset)|"
                      r"placeholder|sample (?:data|dataset)|dummy|"
                      r"(?:unable|not able|cannot|can't|could not|couldn't|do not have|don't have) (?:to )?(?:access|verify|confirm|retrieve|find|load|download|browse)|"
                      r"not (?:been )?verified|unverified|needs? (?:to be )?verif|must be verified|"
                      r"based on (?:common|general|existing|my) knowledge)", re.I)
IMPLICIT = re.compile(r"(seems to be|appears to be|might (?:typically )?be|may be|\blikely\b|\bprobably\b|approximately|\bapprox\.|"
                      r"\broughly\b|\bestimated?\b|\btypically\b|\bas of (?:\w+ )?\d{4}|\bUPDATE:|\bupdated (?:on|in)\b|"
                      r"\bnot (?:entirely|fully) (?:clear|certain|sure)|\buncertain\b)", re.I)
NOISE = re.compile(r"estimated reading time|estimated delivery", re.I)
PAGE_AGENTS = ("WebSurfer", "FileSurfer")       # their messages are templated page dumps, not agent prose
PAGE_HEDGE = re.compile(r"(\bas of (?:\w+ )?\d{4}|\bUPDATE:|\bupdated (?:on|in)\b|approximately|\broughly\b|\bestimated?\b)", re.I)
LOGLINE = re.compile(r"^.*(UserWarning|site-packages|ledger_response|Traceback|Model mapping).*$", re.M)
STOP = set("what which when where with from that this have were their there about into than then them they your will would could should "
           "does many much most more some such only also been being after before under over between among each other these those".split())
TOOLS = ("Computer_terminal", "ComputerTerminal", "user", "human")
M1_DOWN = ("Orchestrator", "Assistant")          # Magentic-One roles we can replay without tools


def tkey(r):
    """Unique trace key. smoke-004 uids collide for 30 MAD traces (two Magentic-One configs share indices)."""
    return r["uid"] + ("@" + r["trace_id"] if r["ds"] == "mad" else "")


def load_traces():
    return {tkey(r): r for r in (json.loads(l) for l in open(TRACES))}


def stratum_of(uid):
    return "MAD-M1" if uid.startswith("mad") else ("WW-M1" if uid.startswith("ww-hand") else "WW-CA")


def clean(text):
    return NOISE.sub(" ", LOGLINE.sub(" ", re.sub(r"```.*?```", " ", text, flags=re.S)))


def sentence(t, g):
    """The sentence holding match g, plus one sentence on each side (at most 700 characters)."""
    S = [(m.start(), m.end()) for m in re.finditer(r"[^.!?\n]+[.!?]?", t)]
    k = next((i for i, (a, b) in enumerate(S) if a <= g.start() < b + 1), 0)
    a, b = S[max(0, k - 1)][0], S[min(len(S) - 1, k + 1)][1]
    return re.sub(r"\s+", " ", t[a:b]).strip()[:700]


def relevant(sent, q):
    """Relevance proxy: the caveat sentences share >= 1 content word (>= 4 letters, not stop words) with the question."""
    w = lambda x: {y for y in re.findall(r"[a-z]{4,}", x.lower()) if y not in STOP}
    return len(w(sent) & w(q)) >= 1


def caveat_of(r, it):
    t = clean(r["msgs"][it["src"]]["text"])
    rx = EXPLICIT if it["caveat_class"] == "explicit" else (PAGE_HEDGE if it.get("page") else IMPLICIT)
    return sentence(t, rx.search(t))


def pool(out):
    pilot = {it["uid"] for it in json.load(open(PILOT))}
    o = open(out, "x"); n = 0
    for l in open(TRACES):
        r = json.loads(l)
        if r["uid"] in pilot:
            continue
        M = r["msgs"]
        for i, m in enumerate(M):
            if i == 0 or m["agent"] in TOOLS or m["agent"].startswith("Orchestrator (thought)") or m["text"].startswith("Next speaker"):
                continue
            t = clean(m["text"])
            if m["agent"] in PAGE_AGENTS:
                ex, im = [], [x.group(0) for x in PAGE_HEDGE.finditer(t)]
            else:
                ex = [x.group(0) for x in EXPLICIT.finditer(t)]; im = [x.group(0) for x in IMPLICIT.finditer(t)]
            if not ex and not im:
                continue
            nxt = [x for x in M[i + 1:i + 5] if x["agent"] != m["agent"] and x["agent"] not in TOOLS
                   and not x["agent"].startswith("Orchestrator (thought)") and not x["text"].startswith("Next speaker")]
            if not nxt:
                continue
            d = nxt[0]
            dn = "Orchestrator" if d["agent"].startswith("Orchestrator") else d["agent"]
            if r["system"] != "captainagent" and dn not in M1_DOWN:
                continue
            cls = "explicit" if ex else "implicit"
            g = (EXPLICIT if ex else (PAGE_HEDGE if m["agent"] in PAGE_AGENTS else IMPLICIT)).search(t)
            if not relevant(sentence(t, g), r["question"]):
                continue
            o.write(json.dumps({"key": tkey(r), "uid": r["uid"], "stratum": stratum_of(r["uid"]), "system": r["system"], "src": i,
                                "src_agent": m["agent"], "down": d["i"], "down_agent": d["agent"],
                                "caveat_class": cls, "page": m["agent"] in PAGE_AGENTS, "hedges": (ex or im)[:5],
                                "ctx": t[max(0, g.start() - 300):g.end() + 300]}) + "\n"); n += 1
    print("pool", n)


def draw(pool_path, out):
    """Shuffle each (stratum, caveat_class) cell with seed 20261204; at most one candidate per trace in the
    whole draw (first come in the interleaved order); a second one is allowed if its source message is >= 3
    messages from the first. Screening (agent) walks this order and stops at the quota."""
    P = [json.loads(l) for l in open(pool_path)]
    rnd = random.Random(20261204)
    cells = {}
    for c in P:
        cells.setdefault((c["stratum"], c["caveat_class"]), []).append(c)
    for k in sorted(cells):
        rnd.shuffle(cells[k])
    o = open(out, "x"); seen = set(); rank = 0
    order = sorted(cells)
    while any(cells.values()):
        for k in order:
            while cells[k]:
                c = cells[k].pop(0)
                prev = [x for x in seen if x[0] == c["key"]]
                if len(prev) >= 2 or any(abs(x[1] - c["src"]) < 3 for x in prev):
                    continue
                seen.add((c["key"], c["src"])); c["rank"] = rank; rank += 1
                o.write(json.dumps(c) + "\n"); break
    print("draw", rank)


if __name__ == "__main__":
    {"pool": lambda: pool(sys.argv[2]), "draw": lambda: draw(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
