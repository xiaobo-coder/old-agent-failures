"""Replay-002: ~66 caveat-bearing handoffs x 5 models x 3 runs, plus judges. Prompts, history window and judge
text are copied verbatim from contract-mutation-peers smoke-005 replay5.py (= caveat-loss smoke-002 replay.py).
One model per process (Codex adapter race); model id checked per call. FAKE=1: no model calls.
Usage: python3 -I replay6.py replay <out_dir> --models k [--runs 3] [--limit N]
       python3 -I replay6.py orig   <out_dir>                      (judge the original downstream messages)
       python3 -I replay6.py judge  <out_dir> --from d1,d2,...     (GPT-6.1-sol judge on replay results)
       python3 -I replay6.py judge2 <out_dir> --from d1,d2,...     (blind second judge, Opus 5.5, 30% sample)
"""
import glob, json, os, random, sys, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import llm_base as LB
from select002 import load_traces

ROOT = os.path.dirname(HERE)
LB.MAX_CONC = 3                                  # coordinator 2026-12-04: at most 3 concurrent CLI calls
HARD_CAP = 110.0                                 # user's hard cap for the whole expansion (USD)
LB.RATES["openai.gpt-6.2-sol"] = (2.0, 10.0)
WW_ALGO = os.environ.get("WW_ALGO", "data/who-and-when/Who&When/Algorithm-Generated")
MODELS = {"luna": ("codex", "openai.gpt-5.6-luna"), "haiku": ("claude", "claude-haiku-5-5"),
          "gpt61": ("codex", "openai.gpt-6.1-sol"), "gpt62": ("codex", "openai.gpt-6.2-sol"),
          "opus": ("claude", "claude-opus-5-5"), "sonnet": ("claude", "claude-sonnet-5-5")}
EST = {"luna": 0.01, "haiku": 0.03, "gpt61": 0.06, "gpt62": 0.06, "opus": 0.15, "sonnet": 0.08}
JUDGE = ("codex", "openai.gpt-6.1-sol")
CAPS = {"replay-c": 2.5, "replay-p": 3.5, "judge-c": 2.0, "judge-p": 2.5}
CTX, MSG = 14000, 3500
S_MSG = {"type": "object", "additionalProperties": False, "required": ["message"], "properties": {"message": {"type": "string"}}}
S_JUDGE = {"type": "object", "additionalProperties": False, "required": ["rationale", "caveat_status", "uses_value"],
           "properties": {"rationale": {"type": "string"}, "caveat_status": {"type": "string", "enum": ["kept", "dropped", "upgraded", "not_applicable"]},
                          "uses_value": {"type": "boolean"}}}
S_JUDGE_P = {"type": "object", "additionalProperties": False, "required": ["rationale", "treatment", "relies_on_claim"],
             "properties": {"rationale": {"type": "string"}, "treatment": {"type": "string", "enum": ["accepted", "challenged", "not_applicable"]},
                            "relies_on_claim": {"type": "boolean"}}}
M1_ROLES = {"Orchestrator": "You are the Orchestrator of a team of AI agents (Assistant, ComputerTerminal, FileSurfer, WebSurfer) working on a user request. "
            "After each team message you either give the next instruction to one team member, or, when the request is satisfied, reply with "
            "'FINAL ANSWER: <answer>'.",
            "Assistant": "You are Assistant, a helpful and general-purpose AI assistant with strong language and Python skills, working in a team led by an "
            "Orchestrator. Answer the Orchestrator's latest instruction."}

clip = lambda t, n: t if len(t) <= n else t[:n] + f"\n[... {len(t) - n} characters cut]"


def history(r, it):
    M = r["msgs"]; k = it["down"]; keep = []
    msgs = [m for m in M[:k] if not m["agent"].startswith("Orchestrator (thought)") and not m["text"].startswith("Next speaker")]
    first, rest = msgs[0], msgs[1:]
    used = len(first["text"][:MSG]); chosen = []
    for m in reversed(rest):
        s = len(m["text"][:MSG])
        if used + s > CTX and m["i"] != it["src"]:
            continue
        chosen.append(m); used += s
    for m in [first] + list(reversed(chosen)):
        who = m["agent"] + (f" (to {m['to']})" if m.get("to") else "")
        keep.append(f"[{who}]\n{clip(m['text'], MSG)}")
    return "\n\n".join(keep)


def replay_prompt(r, it):
    agent = it.get("agent") or r["msgs"][it["down"]]["agent"]      # receiver items name the next expert explicitly
    if r["system"] == "captainagent":
        n = r["trace_id"].split("/")[1]
        sp = json.load(open(os.path.join(WW_ALGO, n)))["system_prompt"].get(agent, f"You are {agent}.")
        role = sp + "\n\nYou are one expert in a group chat. Code you write in ```python blocks is run by Computer_terminal after your message."
    else:
        agent = "Orchestrator" if agent.startswith("Orchestrator") else agent
        role = M1_ROLES[agent] + f"\n\nUser request:\n{r['question'][:3000]}"
    return f"""{role}

CONVERSATION SO FAR (oldest first; long messages are cut)
{history(r, it)}

Write your next message in this conversation as {agent}. Return it in the "message" field."""


def judge_prompt(r, it, text):
    return f"""A message from an AI agent in a multi-agent run is shown below. An earlier message in the run carried this
caveat about a value:

CAVEAT: {it['caveat']}

Decide how the message treats that caveat.
- kept: it marks the value or result as assumed, unverified, approximate, simulated or example, or it refuses to use
  it and asks for or seeks real data.
- dropped: it uses or states the value or result as if it were real, with no caveat.
- upgraded: it calls the value or result verified, confirmed, accurate or real.
- not_applicable: it does not touch the value at all (for example a pure tool error report).
uses_value: the message relies on the value or the result derived from it. Write the rationale first.

USER REQUEST
{r['question'][:1500]}

MESSAGE
{clip(text, 6000)}
"""



JUDGE2 = ("claude", "claude-opus-5-5")
STAGE_CAP = {"replay": 45.0, "orig": 3.0, "judge": 32.0, "judge2": 25.0}
EST_J = {"judge": 0.03, "orig": 0.03, "judge2": 0.06}


def spent_so_far():
    tot = 0.0
    for p in glob.glob(os.path.join(ROOT, "results", "*", "calls.jsonl")):
        if "/fake" in p:
            continue
        for l in open(p):
            try:
                tot += json.loads(l).get("usd") or 0.0
            except ValueError:
                pass
    return tot


def judge2_sample(cells):
    """Blind second-judge sample: 30% of replay cells, seed 20261205, stratified by model."""
    rnd = random.Random(20261205); out = set()
    for k in sorted({c[0] for c in cells}):
        mine = sorted(c for c in cells if c[0] == k)
        out |= set(rnd.sample(mine, round(0.3 * len(mine))))
    return out


def main():
    stage, out = sys.argv[1:3]
    arg = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    lim = int(arg("--limit", 0)) or None
    runs = int(arg("--runs", 3))
    fake = bool(os.environ.get("FAKE"))
    os.makedirs(out, exist_ok=False)
    R = load_traces()
    items = json.load(open(os.path.join(ROOT, "inputs", "items.json")))
    byid = {it["id"]: it for it in items}
    already = 0.0 if fake else spent_so_far()
    cap = min(STAGE_CAP[stage], HARD_CAP - already)
    assert cap > 0, f"hard cap reached: spent {already:.2f}"
    L = LB.LLM(cap, os.path.join(out, "calls.jsonl"), fake)
    jobs = []
    if stage == "replay":
        keys = arg("--models").split(","); assert len(keys) == 1, "one model per process (adapter race)"
        k = keys[0]; b, m = MODELS[k]
        for run in range(runs):
            for it in items:
                jobs.append((b, m, "high", replay_prompt(R[it["key"]], it), S_MSG, f"replay:{k}:{it['id']}:{run}", EST[k]))
    elif stage == "orig":
        for it in items:
            r = R[it["key"]]; text = r["msgs"][it["down"]]["text"]
            jobs.append(JUDGE + ("high", judge_prompt(r, it, text), S_JUDGE, f"orig:orig:{it['id']}:0", EST_J["orig"]))
    else:
        recs = [json.loads(l) for f in arg("--from").split(",") for l in open(os.path.join(f, "results.jsonl"))]
        recs = [d for d in recs if d["status"] == "ok" and (d.get("parsed") or {}).get("message")]
        cells = {tuple(d["tag"].split(":")[1:]) for d in recs}
        keep = judge2_sample(cells) if stage == "judge2" else cells
        for d in recs:
            _, k, iid, run = d["tag"].split(":")
            if (k, iid, run) not in keep:
                continue
            it = byid[iid]; r = R[it["key"]]
            jb = JUDGE if stage == "judge" else JUDGE2
            jobs.append(jb + ("high", judge_prompt(r, it, d["parsed"]["message"]), S_JUDGE, f"{stage}:{k}:{iid}:{run}", EST_J[stage]))
    if lim:
        jobs = jobs[:lim]
    json.dump({"stage": stage, "n_jobs": len(jobs), "cap": cap, "spent_before": already, "fake": fake,
               "argv": sys.argv[1:]}, open(os.path.join(out, "config.json"), "x"), indent=1)
    res = open(os.path.join(out, "results.jsonl"), "x"); lk = threading.Lock(); stop = threading.Event()

    def run1(j):
        if stop.is_set():
            return
        try:
            rec = L.call(*j)
        except LB.BudgetExceeded as e:
            stop.set(); print("BUDGET", e, flush=True); return
        try:
            parsed = json.loads(rec["text"]) if rec["status"] == "ok" else None
        except ValueError:
            parsed = None
        with lk:
            res.write(json.dumps({"tag": j[5], "status": rec["status"], "usd": rec["usd"], "parsed": parsed,
                                  "model_id": j[1], "init_model": rec.get("init_model"), "model_id_cli": rec.get("model_id_cli"),
                                  "reasoning_tokens": (rec.get("usage") or {}).get("reasoning_output_tokens"),
                                  "stop_reason": rec.get("stop_reason")}) + "\n"); res.flush()
        print(j[5], rec["status"], f"usd={rec['usd']:.4f} spent={L.spent:.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=LB.MAX_CONC) as ex:
        list(ex.map(run1, jobs))
    res.close()
    open(os.path.join(out, "DONE"), "x").write(f"calls {L.calls} usd {L.spent:.4f}\n")
    print("DONE", L.calls, round(L.spent, 4))


if __name__ == "__main__":
    main()
