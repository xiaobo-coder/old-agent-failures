"""fullctx-005: full-context sensitivity replay of the 35 comparable screened items. Plan: ../ADDENDUM-FULLCTX-005.md.
Identical to replay-002 (replay6.replay_prompt, judge_prompt, schemas, clients, effort high) except that the history
is not truncated (CTX and MSG set to 10**9: every message before the replied step, uncut).
Usage: python3 -I fullctx005.py replay <out_dir> --model gpt61|gpt62|opus --run R [--limit N]
       python3 -I fullctx005.py judge  <out_dir> --judge sol|opus --from d1,d2,... [--limit N]
FAKE=1: no model calls. Runaway cap USD 40 over all runs/ of this study."""
import glob, json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT5 = os.path.dirname(HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "scripts", "replay-002")))
import replay6 as R6
LB = R6.LB; CA = LB.CA
R6.CTX, R6.MSG = 10 ** 9, 10 ** 9                 # the only change: full history, no per-message cut
CONC = 2                                          # this study's concurrency
CAP_TOTAL = 40.0
EST = {"gpt61": 0.06, "gpt62": 0.06, "opus": 0.12, "sol": 0.04, "opusj": 0.04}
JUDGES = {"sol": R6.JUDGE, "opus": R6.JUDGE2}
TOP = re.compile(r"^(codex exec\b|claude\b.*\s-p\b)")   # top-level CLI calls only (children not counted twice)


def machine_calls():
    try:
        out = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout.splitlines()
    except OSError:
        return 99
    return sum(1 for l in out if TOP.match(l))


CA.machine_cli_calls = machine_calls
CA.MAX_MACHINE = 8 - CONC                         # wait while others + ours would exceed 8


def spent_all():
    tot = 0.0
    for p in glob.glob(os.path.join(ROOT5, "runs", "*", "calls.jsonl")):
        for l in open(p):
            try: tot += json.loads(l).get("usd") or 0.0
            except ValueError: pass
    return tot


def comparable():
    lab = json.load(open(os.path.join(ROOT5, "inputs", "item_labels.json"))); lab.pop("_note", None)
    items = [it for it in json.load(open(os.path.join(R6.ROOT, "inputs", "items.json"))) if it["set"] == "new"]
    return [it for it in items if lab[it["id"]]["final"] in ("dropped", "upgraded", "kept")]


def main():
    stage, out = sys.argv[1:3]
    arg = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    lim = int(arg("--limit", 0)) or None; fake = bool(os.environ.get("FAKE"))
    os.makedirs(out, exist_ok=False)
    R = R6.load_traces(); items = comparable(); byid = {it["id"]: it for it in items}
    assert len(items) == 35, len(items)
    jobs = []
    if stage == "replay":
        k = arg("--model"); run = int(arg("--run")); b, m = R6.MODELS[k]; assert k in ("gpt61", "gpt62", "opus")
        for it in items:
            jobs.append((b, m, "high", R6.replay_prompt(R[it["key"]], it), R6.S_MSG, f"full:{k}:{it['id']}:{run}", EST[k]))
    elif stage == "judge":
        jk = arg("--judge"); jb = JUDGES[jk]
        recs = [json.loads(l) for f in arg("--from").split(",") for l in open(os.path.join(f, "results.jsonl"))]
        for d in recs:
            if d["status"] != "ok" or not (d.get("parsed") or {}).get("message"): continue
            _, k, iid, run = d["tag"].split(":"); it = byid[iid]
            jobs.append(jb + ("high", R6.judge_prompt(R[it["key"]], it, d["parsed"]["message"]), R6.S_JUDGE,
                              f"judge-{jk}:{k}:{iid}:{run}", EST["sol" if jk == "sol" else "opusj"]))
    else:
        raise SystemExit("unknown stage")
    jobs = jobs[:lim]
    already = 0.0 if fake else spent_all(); cap = CAP_TOTAL - already
    assert cap > 0, f"cap reached: {already:.2f}"
    LB.MAX_CONC = CONC
    L = LB.LLM(cap, os.path.join(out, "calls.jsonl"), fake)
    json.dump({"stage": stage, "n_jobs": len(jobs), "cap": cap, "spent_before": already, "fake": fake, "argv": sys.argv[1:],
               "ctx": R6.CTX, "msg": R6.MSG, "conc": CONC}, open(os.path.join(out, "config.json"), "x"), indent=1)
    res = open(os.path.join(out, "results.jsonl"), "x"); lk = threading.Lock(); stop = threading.Event()

    def one(j):
        if stop.is_set(): return
        try: rec = L.call(*j)
        except LB.BudgetExceeded as e: stop.set(); print("BUDGET", e, flush=True); return
        try: parsed = json.loads(rec["text"]) if rec["status"] == "ok" else None
        except ValueError: parsed = None
        with lk:
            res.write(json.dumps({"tag": j[5], "status": rec["status"], "usd": rec["usd"], "parsed": parsed, "model_id": j[1],
                                  "init_model": rec.get("init_model"), "model_id_cli": rec.get("model_id_cli"),
                                  "stop_reason": rec.get("stop_reason"), "prompt_chars": len(j[3])}) + "\n"); res.flush()
        print(j[5], rec["status"], f"usd={rec['usd']:.4f} spent={L.spent:.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=CONC) as ex: list(ex.map(one, jobs))
    res.close(); open(os.path.join(out, "DONE"), "x").write(f"calls {L.calls} usd {L.spent:.4f}\n"); print("DONE", L.calls, round(L.spent, 4))


if __name__ == "__main__":
    main()
