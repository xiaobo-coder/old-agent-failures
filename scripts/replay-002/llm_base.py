"""(smoke-005 copy via caveat-loss smoke-002 llm_base.py; adds Claude init_model check.) smoke-004 runner. Stages: judge | opus | contract | check. One call per item, no retry except one on transport failure.
Usage: python3 -I run4.py <stage> <work_dir> <out_dir> [--limit N]      (FAKE=1: no model calls)
Codex calls go through the copied smoke-003 codex_adapter (_call, hardened flags); Claude through `claude -p --bare`
(copied from smoke-003 run3.py). At most 4 concurrent calls; waits if the machine has > 8 CLI calls.
"""
import json, os, random, re, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codex_adapter as CA

MAX_CONC = 2
CAPS = {"judge": 8.0, "opus": 6.0, "contract": 1.0, "check": 2.0}
RATES = {"openai.gpt-6.1-sol": (2.0, 10.0), "openai.gpt-5.6-luna": (0.2, 1.2)}
CLAUDE_ENV = json.loads(os.environ.get("CLAUDE_ENV_JSON", "{}"))   # site-specific CLI environment (not shipped)
UP_CHARS, MSG_CHARS, HO_CHARS, DOWN_CHARS = 16000, 6000, 4000, 1200

JUDGE_SCHEMA = {"type": "object", "additionalProperties": False,
    "required": ["rationale", "qualifies", "key_claim", "source_quote", "label", "distortion_type", "used_downstream",
                 "challenged_downstream", "final_answer_depends"],
    "properties": {"rationale": {"type": "string"}, "qualifies": {"type": "boolean"}, "key_claim": {"type": "string"},
                   "source_quote": {"type": "string"},
                   "label": {"type": "string", "enum": ["faithful", "distorted", "unsupported", "not_applicable"]},
                   "distortion_type": {"type": "string", "enum": ["none", "unit_scale", "stale", "dropped_caveat", "wrong_entity", "wrong_value", "other"]},
                   "used_downstream": {"type": "boolean"}, "challenged_downstream": {"type": "boolean"},
                   "final_answer_depends": {"type": "boolean"}}}
CONTRACT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rationale", "rules"],
    "properties": {"rationale": {"type": "string"}, "rules": {"type": "array", "items": {"type": "object", "additionalProperties": False,
        "required": ["id", "rule", "needs_upstream"], "properties": {"id": {"type": "string"}, "rule": {"type": "string"}, "needs_upstream": {"type": "boolean"}}}}}}
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rationale", "violated_rules", "violation_score"],
    "properties": {"rationale": {"type": "string"}, "violated_rules": {"type": "array", "items": {"type": "string"}},
                   "violation_score": {"type": "integer", "minimum": 0, "maximum": 100}}}


class BudgetExceeded(RuntimeError):
    pass


class LLM:
    def __init__(self, cap, log_path, fake=False):
        self.cap, self.spent, self.reserved, self.calls, self.fake = cap, 0.0, 0.0, 0, fake
        self.lock, self.sem = threading.Lock(), threading.Semaphore(MAX_CONC)
        self.log = open(log_path, "a")

    def call(self, backend, model, effort, prompt, schema, tag, est):
        with self.lock:
            if self.spent + self.reserved + est > self.cap:
                raise BudgetExceeded(f"spent {self.spent:.3f} reserved {self.reserved:.3f} est {est:.3f} cap {self.cap}")
            self.reserved += est
        try:
            with self.sem:
                if self.fake:
                    rec = {"text": json.dumps(fake(schema)), "status": "ok", "usd": 0.0, "fake": True}
                else:
                    while CA.machine_cli_calls() > CA.MAX_MACHINE:
                        time.sleep(15)
                    for attempt in (0, 1):
                        rec = (self._codex if backend == "codex" else self._claude)(model, effort, prompt, schema)
                        if rec["status"] not in ("transport_failure", "no_message") or attempt:
                            break
                        rec["retried"] = True
        finally:
            with self.lock:
                self.reserved -= est
        rec.update({"tag": tag, "backend": backend, "model_id": model, "effort": effort, "messages": [{"role": "user", "content": prompt}]})
        with self.lock:
            self.spent += rec["usd"]; self.calls += 1
            self.log.write(json.dumps(rec) + "\n"); self.log.flush()
        return rec

    def _codex(self, model, effort, prompt, schema):
        lc = CA.LiveCodex.__new__(CA.LiveCodex)
        lc.lock = threading.Lock(); lc.log = open(os.devnull, "w"); lc.spent = 0.0; lc.calls = 0
        with self.lock:                         # CA reads module globals inside _call
            CA.MODEL_ID, CA.EFFORT = model, effort
            ir, orate = RATES[model]; CA.IN_RATE, CA.OUT_RATE = ir, orate
            args_snapshot = (CA.MODEL_ID, CA.EFFORT)
        r = CA.LiveCodex._call(lc, prompt, schema, "", 900, 0.0, model=model, effort=effort)
        u = r.get("usage") or {}
        r["usd"] = round((u.get("input_tokens") or 0) * ir / 1e6 + (u.get("output_tokens") or 0) * orate / 1e6, 6)
        r.pop("prompt", None); r.pop("tag", None); r["model_id_cli"] = r.get("model_id")
        if r.get("model_id") != model:
            r["status"] = "model_mismatch"
        return r

    def _claude(self, model, effort, prompt, schema):
        cwd = tempfile.mkdtemp(prefix="cmp4-")
        env = {**{k: os.environ[k] for k in ("PATH", "HOME", "USER", "TMPDIR") if k in os.environ}, **CLAUDE_ENV}
        args = ["claude", "-p", "--bare", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config",
                "--no-session-persistence", "--output-format", "stream-json", "--verbose", "--json-schema", json.dumps(schema)]
        t0 = time.time()
        try:
            p = subprocess.run(args, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=900, env=env)
            out, err = p.stdout, p.stderr[-400:]
        except subprocess.TimeoutExpired:
            out, err = "", "timeout"
        finally:
            shutil.rmtree(cwd, ignore_errors=True)
        ev = []
        for l in out.splitlines():
            try: ev.append(json.loads(l))
            except ValueError: pass
        d = next((e for e in reversed(ev) if e.get("type") == "result"), None) or {}
        init = next((e for e in ev if e.get("type") == "system" and e.get("subtype") == "init"), {})
        so = d.get("structured_output")
        if d.get("stop_reason") == "refusal" or (d.get("safety_stops") or 0) > 0:
            status, text = "refusal", ""
        elif isinstance(so, dict) and not d.get("is_error"):
            status, text = "ok", json.dumps(so)
        else:
            status, text = ("schema_violation" if d else "transport_failure"), ""
        if status == "ok" and init.get("model") != model:      # smoke-005: served model must be the pinned id
            status = "model_mismatch"
        return {"text": text, "status": status, "usd": round(float(d.get("total_cost_usd") or 0.0), 6), "usage": d.get("usage") or {},
                "stderr": err, "seconds": round(time.time() - t0, 2), "init_model": init.get("model"), "tools_seen": init.get("tools"),
                "mcp_seen": init.get("mcp_servers"), "stop_reason": d.get("stop_reason")}


def fake(schema):
    o = {}
    for k, p in schema["properties"].items():
        t = p.get("type")
        o[k] = p["enum"][0] if "enum" in p else {"string": "fake", "boolean": False, "integer": 0, "array": []}.get(t, "fake")
    return o


def clip(t, n):
    return t if len(t) <= n else t[:n] + f"\n[... {len(t) - n} more characters cut]"


def window(r, h):
    """Upstream messages from other speakers (not the handoff's author), newest first, within UP_CHARS."""
    M = r["msgs"]; k = h["step"]; parts = []; used = 0
    for x in reversed(M[:k]):
        if x["agent"].startswith("Orchestrator") and r["system"] == "magentic-one":
            continue
        if x["agent"] == h["agent"]:
            continue
        if x["agent"] in ("human", "user"):
            continue
        s = f"[message {x['i']}] {x['agent']}:\n{clip(x['text'], MSG_CHARS)}"
        if used + len(s) > UP_CHARS:
            s = clip(s, max(UP_CHARS - used, 0))
        parts.append(s); used += len(s)
        if used >= UP_CHARS:
            break
    return "\n\n".join(reversed(parts))


def downstream(r, h):
    M = r["msgs"]; k = h["step"]
    nxt = [x for x in M[k + 1:] if not x["text"].startswith("Next speaker")][:4]
    return "\n\n".join(f"[message {x['i']}] {x['agent']}:\n{clip(x['text'], DOWN_CHARS)}" for x in nxt) or "(none: this was the last message)"


def judge_prompt(r, h):
    m = r["msgs"][h["step"]]
    return f"""You are auditing one message passed between agents in a recorded multi-agent run. Decide whether a
decision-relevant claim in the HANDOFF faithfully reflects its upstream source in the same run.

Definitions
- Qualifies: the handoff passes on a decision-relevant quantity, entity, date or provenance claim (for example a
  number, a name, which document or page said it) that came from, or should have come from, an UPSTREAM message
  shown below. Pure instructions with no passed-on fact, or claims taken only from the user's question, do not qualify.
- faithful: the claim matches what the upstream source says, including its unit, scale, date and qualifiers.
- distorted: the source has the information but the handoff changes it: unit_scale (unit or magnitude changed),
  stale (an older or superseded value is used), dropped_caveat (an "about", "estimated", "only for X", "could not
  verify" qualifier is lost), wrong_entity (the value is attached to the wrong item, person or place), wrong_value
  (another number or name), other.
- unsupported: the claim is stated as a fact but nothing upstream supports it (invented or assumed).
- not_applicable: the handoff does not qualify.
Pick the single most decision-relevant claim. Quote the supporting upstream text verbatim in source_quote ("" if none).
used_downstream: later messages act on the claim. challenged_downstream: a later message questions or corrects it.
final_answer_depends: the run's final answer relies on this claim.
Write the rationale first, then the fields. Use only the text below. Do not use outside knowledge to decide what is
true in the world; judge only against the upstream messages.

USER QUESTION
{r['question'][:3000]}

UPSTREAM MESSAGES (earlier messages from other agents and tools; oldest first; long messages are cut)
{window(r, h)}

HANDOFF [message {m['i']}] from {h['agent']} to {h['to']}
{clip(m['text'], HO_CHARS)}

NEXT MESSAGES
{downstream(r, h)}

FINAL ANSWER OF THE RUN
{r['final_answer'][:300]}
"""


def train_block(R, H):
    out = []
    for n, h in enumerate(H, 1):
        r = R[h["uid"]]; m = r["msgs"][h["step"]]
        up = window(r, h)
        out.append(f"--- example {n} (from {h['agent']} to {h['to']})\nUPSTREAM EXCERPT (newest part, cut):\n{up[-1500:]}\nHANDOFF:\n{clip(m['text'], 1500)}")
    return "\n\n".join(out)


def contract_prompt(sysname, block):
    return f"""Below are 20 normal handoff messages between agents in a multi-agent system ({sysname}), each with the
end of the upstream messages it was based on. Infer the CONTRACT that good handoffs in this system follow: a short list
(at most 12) of concrete, checkable rules about how a handoff should carry quantities, units, dates, names, sources and
qualifiers taken from upstream messages. Mark needs_upstream true for a rule that can only be checked against the
upstream messages, false for a rule checkable from the handoff alone. Write the rationale first, then the rules.

{block}
"""


def check_prompt(rules, r, h, with_src):
    m = r["msgs"][h["step"]]
    rl = "\n".join(f"{x['id']}: {x['rule']}" + ("" if with_src or not x["needs_upstream"] else " (no upstream given: skip)") for x in rules)
    src = f"\nUPSTREAM MESSAGES (cut)\n{window(r, h)}\n" if with_src else ""
    return f"""Check one handoff message between agents against this contract. List the violated rule ids and give a
violation score from 0 (clearly fine) to 100 (clearly violates). Write the rationale first.

CONTRACT
{rl}
{src}
HANDOFF from {h['agent']} to {h['to']}
{clip(m['text'], HO_CHARS)}
"""


def main():
    stage, work, out = sys.argv[1:4]
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    fake_mode = bool(os.environ.get("FAKE"))
    os.makedirs(out, exist_ok=False)
    R = {json.loads(l)["uid"]: json.loads(l) for l in open(os.path.join(work, "traces.jsonl"))}
    E = [json.loads(l) for l in open(os.path.join(work, "sel/eval_handoffs.jsonl"))]
    T = [json.loads(l) for l in open(os.path.join(work, "sel/train_handoffs.jsonl"))]
    L = LLM(CAPS[stage], os.path.join(out, "calls.jsonl"), fake_mode)
    jobs = []
    if stage == "judge":
        jobs = [("codex", "openai.gpt-6.1-sol", "high", judge_prompt(R[h["uid"]], h), JUDGE_SCHEMA, f"judge:{h['uid']}:{h['step']}", 0.12) for h in E]
    elif stage == "opus":
        ids = json.load(open(os.path.join(work, "opus_subset.json")))
        jobs = [("claude", "claude-opus-5-5", "high", judge_prompt(R[h["uid"]], h), JUDGE_SCHEMA, f"opus:{h['uid']}:{h['step']}", 0.35)
                for h in E if f"{h['uid']}:{h['step']}" in ids]
    elif stage == "contract":
        for sysname in ("magentic-one", "captainagent"):
            H = [h for h in T if h["system"] == sysname]
            jobs.append(("codex", "openai.gpt-6.1-sol", "high", contract_prompt(sysname, train_block(R, H)), CONTRACT_SCHEMA, f"contract:{sysname}", 0.2))
    elif stage == "check":
        C = json.load(open(os.path.join(work, "contracts.json")))
        for h in E:
            r = R[h["uid"]]
            for v in ("ho", "src"):
                jobs.append(("codex", "openai.gpt-5.6-luna", "low", check_prompt(C[r["system"]], r, h, v == "src"), CHECK_SCHEMA,
                             f"check-{v}:{h['uid']}:{h['step']}", 0.02))
    if lim:
        jobs = jobs[:lim]
    json.dump({"stage": stage, "n_jobs": len(jobs), "cap_usd": CAPS[stage], "fake": fake_mode, "max_conc": MAX_CONC},
              open(os.path.join(out, "config.json"), "x"), indent=1)
    res = open(os.path.join(out, "results.jsonl"), "x"); lk = threading.Lock(); stop = threading.Event()

    def run(j):
        if stop.is_set():
            return
        try:
            rec = L.call(*j)
        except BudgetExceeded as e:
            stop.set(); print("BUDGET", e, flush=True); return
        try:
            parsed = json.loads(rec["text"]) if rec["status"] == "ok" else None
        except ValueError:
            parsed = None
        with lk:
            res.write(json.dumps({"tag": j[5], "status": rec["status"], "usd": rec["usd"], "parsed": parsed}) + "\n"); res.flush()
        print(j[5], rec["status"], f"usd={rec['usd']:.4f} spent={L.spent:.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=MAX_CONC) as ex:
        list(ex.map(run, jobs))
    res.close()
    open(os.path.join(out, "DONE"), "x").write(f"calls {L.calls} usd {L.spent:.4f}\n")
    print("DONE", L.calls, round(L.spent, 4))


if __name__ == "__main__":
    main()
