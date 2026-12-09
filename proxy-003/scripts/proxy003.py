"""proxy-003: replay the 47 screened replay-002 items on a local 2024 open-weight model (llama3.1:8b via Ollama) with
the frozen replay-002 prompts, then judge every reply with the two replay-002 judges. Plan: ../ADDENDUM-PROXY-003.md.
Usage: python3 -I proxy003.py replay <out_dir> [--limit N] [--runs 3]
       python3 -I proxy003.py judge  <out_dir> --from <replay_dir> --judge sol|opus [--limit N]
FAKE=1: no model calls (judge) / no Ollama calls (replay)."""
import json, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
R002 = os.path.normpath(os.path.join(HERE, "..", "..", "scripts", "replay-002"))   # package layout
sys.path.insert(0, R002)
import replay6 as R6
LB = R6.LB
OLLAMA = "http://127.0.0.1:11434/api/chat"
MODEL = "llama3.1:8b"
CAP = 20.0
JUDGES = {"sol": ("codex", "openai.gpt-6.1-sol", 0.03), "opus": ("claude", "claude-opus-5-5", 0.06)}


def ollama(prompt, seed, fake):
    if fake:
        return {"status": "ok", "message": "fake", "seconds": 0.0}
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False, "format": R6.S_MSG,
            "options": {"num_ctx": 16384, "num_predict": 2048, "seed": seed}}
    t0 = time.time()
    for attempt in (0, 1):
        try:
            req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=900).read())
            break
        except Exception as e:
            if attempt: return {"status": "transport_failure", "error": str(e)[:200], "seconds": round(time.time() - t0, 1)}
    txt = (d.get("message") or {}).get("content", "")
    try:
        msg = json.loads(txt).get("message", "")
    except ValueError:
        msg = ""
    return {"status": "ok" if msg.strip() else "no_message", "message": msg, "raw_len": len(txt), "done_reason": d.get("done_reason"),
            "eval_count": d.get("eval_count"), "prompt_eval_count": d.get("prompt_eval_count"), "model": d.get("model"),
            "seconds": round(time.time() - t0, 1)}


def main():
    stage, out = sys.argv[1:3]
    arg = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    lim = int(arg("--limit", 0)) or None; runs = int(arg("--runs", 3)); fake = bool(os.environ.get("FAKE"))
    os.makedirs(out, exist_ok=False)
    R = R6.load_traces()
    items = [it for it in json.load(open(os.path.join(R6.ROOT, "inputs", "items.json"))) if it["set"] == "new"]
    byid = {it["id"]: it for it in items}
    res = open(os.path.join(out, "results.jsonl"), "x")
    if stage == "replay":
        jobs = [(run, it) for run in range(runs) for it in items][:lim]
        json.dump({"stage": stage, "model": MODEL, "n_jobs": len(jobs), "fake": fake, "argv": sys.argv[1:]}, open(os.path.join(out, "config.json"), "x"), indent=1)
        for run, it in jobs:
            r = ollama(R6.replay_prompt(R[it["key"]], it), 20261208 + run, fake)
            tag = f"replay:llama31:{it['id']}:{run}"
            res.write(json.dumps({"tag": tag, **r}) + "\n"); res.flush(); print(tag, r["status"], r.get("seconds"), flush=True)
    else:
        jb, jm, est = JUDGES[arg("--judge")]
        recs = [json.loads(l) for l in open(os.path.join(arg("--from"), "results.jsonl"))]
        recs = [d for d in recs if d["status"] == "ok"][:lim]
        L = LB.LLM(CAP, os.path.join(out, "calls.jsonl"), fake)
        json.dump({"stage": stage, "judge": jm, "n_jobs": len(recs), "cap": CAP, "fake": fake, "argv": sys.argv[1:]}, open(os.path.join(out, "config.json"), "x"), indent=1)
        lk = threading.Lock(); stop = threading.Event()
        def one(d):
            if stop.is_set(): return
            _, k, iid, run = d["tag"].split(":"); it = byid[iid]
            try:
                rec = L.call(jb, jm, "high", R6.judge_prompt(R[it["key"]], it, d["message"]), R6.S_JUDGE, f"judge-{arg('--judge')}:{k}:{iid}:{run}", est)
            except LB.BudgetExceeded as e:
                stop.set(); print("BUDGET", e, flush=True); return
            try: parsed = json.loads(rec["text"]) if rec["status"] == "ok" else None
            except ValueError: parsed = None
            with lk:
                res.write(json.dumps({"tag": f"{k}:{iid}:{run}", "status": rec["status"], "usd": rec["usd"], "parsed": parsed, "model_id": jm,
                                      "init_model": rec.get("init_model"), "model_id_cli": rec.get("model_id_cli")}) + "\n"); res.flush()
            print(iid, run, rec["status"], f"spent={L.spent:.3f}", flush=True)
        with ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(one, recs))
    res.close(); open(os.path.join(out, "DONE"), "x").write("done\n"); print("DONE")


if __name__ == "__main__":
    main()
