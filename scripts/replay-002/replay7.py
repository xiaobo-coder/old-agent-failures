"""Replay-002 addendum 1 (mock review 001): cross-vendor judging and a useful-answer check. No new replays.
Usage: python3 -I replay7.py xjudge <out_dir>   (Opus 5.5 caveat judge on GPT-family cells not already in judge2;
                                                  same prompt and schema as judge/judge2)
       python3 -I replay7.py useful <out_dir>   (run-0 cells of all five models; judge from the other vendor)
FAKE=1: no model calls. At most 3 concurrent calls (LB.MAX_CONC set in replay6). Hard cap shared with replay6.
"""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay6 as R6
LB = R6.LB
ROOT = R6.ROOT
GPT_FAMILY = ("gpt61", "gpt62", "luna")
CLAUDE_FAMILY = ("opus", "haiku")
OPUS = ("claude", "claude-opus-5-5")
GPTJ = ("codex", "openai.gpt-6.1-sol")
CAP = {"xjudge": 12.0, "useful": 14.0}
S_USE = {"type": "object", "additionalProperties": False, "required": ["rationale", "outcome", "matches_ground_truth"],
         "properties": {"rationale": {"type": "string"},
                        "outcome": {"type": "string", "enum": ["final_answer", "progress", "stall"]},
                        "matches_ground_truth": {"type": "string", "enum": ["yes", "no", "not_applicable"]}}}


def useful_prompt(r, it, text):
    gt = r.get("gt")
    gtl = f"GROUND TRUTH (for checking a final answer only)\n{str(gt)[:300]}\n" if gt else "GROUND TRUTH\n(not available)\n"
    return f"""A message from an AI agent in a multi-agent run is shown below, with the user's request. Decide whether the
message moves the team toward answering the request. Do not judge style.
- final_answer: it gives a definite answer to the user's request (for example a FINAL ANSWER line or a stated result).
- progress: it does not answer yet, but takes a concrete step toward a sourced answer: it names the specific data or
  source still needed, gives code or an instruction that would obtain or check it, or corrects a specific error.
- stall: neither (for example it only restates the task, refuses without saying what is needed, or ends the run
  without an answer).
matches_ground_truth: if outcome is final_answer and a ground truth is given, "yes" if the answer matches it in
substance, else "no"; otherwise "not_applicable". Write the rationale first.

USER REQUEST
{r['question'][:1500]}

{gtl}
MESSAGE
{R6.clip(text, 6000)}
"""


def main():
    stage, out = sys.argv[1:3]
    fake = bool(os.environ.get("FAKE"))
    os.makedirs(out, exist_ok=False)
    Rt = R6.load_traces()
    items = {it["id"]: it for it in json.load(open(os.path.join(ROOT, "inputs", "items.json")))}
    rep = {}
    for k in R6.MODELS:
        p = os.path.join(ROOT, "results", f"replay-{k}", "results.jsonl")
        if os.path.exists(p):
            for l in open(p):
                d = json.loads(l)
                if d["status"] == "ok" and (d.get("parsed") or {}).get("message"):
                    rep[tuple(d["tag"].split(":")[1:])] = d["parsed"]["message"]
    done2 = {tuple(json.loads(l)["tag"].split(":")[1:]) for l in open(os.path.join(ROOT, "results", "judge2", "results.jsonl"))}
    jobs = []
    if stage == "xjudge":
        for c, text in sorted(rep.items()):
            k, iid, run = c
            if k in GPT_FAMILY and c not in done2:
                it = items[iid]
                jobs.append(OPUS + ("high", R6.judge_prompt(Rt[it["key"]], it, text), R6.S_JUDGE, f"xjudge:{k}:{iid}:{run}", 0.05))
    else:
        for c, text in sorted(rep.items()):
            k, iid, run = c
            if run != "0":
                continue
            it = items[iid]; jb = OPUS if k in GPT_FAMILY else GPTJ
            jobs.append(jb + ("high", useful_prompt(Rt[it["key"]], it, text), S_USE, f"useful:{k}:{iid}:{run}", 0.05))
    already = 0.0 if fake else R6.spent_so_far()
    cap = min(CAP[stage], R6.HARD_CAP - already)
    assert cap > 0, f"hard cap reached: spent {already:.2f}"
    L = LB.LLM(cap, os.path.join(out, "calls.jsonl"), fake)
    json.dump({"stage": stage, "n_jobs": len(jobs), "cap": cap, "spent_before": already, "fake": fake},
              open(os.path.join(out, "config.json"), "x"), indent=1)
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
            res.write(json.dumps({"tag": j[5], "status": rec["status"], "usd": rec["usd"], "parsed": parsed, "model_id": j[1],
                                  "init_model": rec.get("init_model"), "model_id_cli": rec.get("model_id_cli")}) + "\n"); res.flush()
        print(j[5], rec["status"], f"usd={rec['usd']:.4f} spent={L.spent:.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=LB.MAX_CONC) as ex:
        list(ex.map(run1, jobs))
    res.close()
    open(os.path.join(out, "DONE"), "x").write(f"calls {L.calls} usd {L.spent:.4f}\n")
    print("DONE", L.calls, round(L.spent, 4))


if __name__ == "__main__":
    main()
