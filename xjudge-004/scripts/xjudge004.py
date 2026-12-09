"""xjudge-004: Opus 5.5 judge on (1) the original GPT-4o replies of the 47 screened items and (2) the Opus 5.5 replies
not labeled by the Opus judge in replay-002. Plan: ../ADDENDUM-XJUDGE-004.md.
Usage: python3 -I xjudge004.py <out_dir> [--stage hist|opuscells|both] [--limit N]   (FAKE=1: no calls)"""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "scripts", "replay-002")))
import replay6 as R6
LB = R6.LB
JUDGE = ("claude", "claude-opus-5-5"); EST = 0.06; CAP = 15.0
def main():
    out = sys.argv[1]; arg = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    stage = arg("--stage", "both"); lim = int(arg("--limit", 0)) or None; fake = bool(os.environ.get("FAKE"))
    os.makedirs(out, exist_ok=False)
    R = R6.load_traces(); items = [it for it in json.load(open(os.path.join(R6.ROOT, "inputs", "items.json"))) if it["set"] == "new"]
    byid = {it["id"]: it for it in items}
    done2 = {tuple(json.loads(l)["tag"].split(":")[1:]) for l in open(os.path.join(R6.ROOT, "results", "judge2", "results.jsonl"))}
    jobs = []
    if stage in ("hist", "both"):
        for it in items:
            r = R[it["key"]]; jobs.append((R6.judge_prompt(r, it, r["msgs"][it["down"]]["text"]), f"xhist:orig:{it['id']}:0"))
    if stage in ("opuscells", "both"):
        for l in open(os.path.join(R6.ROOT, "results", "replay-opus", "results.jsonl")):
            d = json.loads(l); _, k, iid, run = d["tag"].split(":")
            if iid in byid and d["status"] == "ok" and (d.get("parsed") or {}).get("message") and (k, iid, run) not in done2:
                jobs.append((R6.judge_prompt(R[byid[iid]["key"]], byid[iid], d["parsed"]["message"]), f"xcell:{k}:{iid}:{run}"))
    jobs = jobs[:lim]
    json.dump({"n_jobs": len(jobs), "cap": CAP, "fake": fake, "argv": sys.argv[1:]}, open(os.path.join(out, "config.json"), "x"), indent=1)
    L = LB.LLM(CAP, os.path.join(out, "calls.jsonl"), fake); res = open(os.path.join(out, "results.jsonl"), "x"); lk = threading.Lock(); stop = threading.Event()
    def one(j):
        if stop.is_set(): return
        try: rec = L.call(*JUDGE, "high", j[0], R6.S_JUDGE, j[1], EST)
        except LB.BudgetExceeded as e: stop.set(); print("BUDGET", e, flush=True); return
        try: parsed = json.loads(rec["text"]) if rec["status"] == "ok" else None
        except ValueError: parsed = None
        with lk:
            res.write(json.dumps({"tag": j[1], "status": rec["status"], "usd": rec["usd"], "parsed": parsed, "init_model": rec.get("init_model")}) + "\n"); res.flush()
        print(j[1], rec["status"], f"spent={L.spent:.3f}", flush=True)
    with ThreadPoolExecutor(max_workers=3) as ex: list(ex.map(one, jobs))
    res.close(); open(os.path.join(out, "DONE"), "x").write(f"calls {L.calls} usd {L.spent:.4f}\n"); print("DONE", L.calls, round(L.spent, 4))
if __name__ == "__main__":
    main()
