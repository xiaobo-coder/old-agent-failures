"""smoke-004: parse UNTRUSTED trace datasets into one normalized JSONL. Pure parsing (json, re); never executes data.
Run with python3 -I from outside the data dirs. Usage: parse.py <who_and_when_dir> <MAD_full_dataset.json> <out.jsonl>
Record: {uid, ds, system, trace_id, question, gt, final_answer, labels{...}, msgs:[{i, agent, to, text}]}
"""
import json, os, re, sys

ww_dir, mad_path, out = sys.argv[1:4]
recs = []


def final_from(msgs):
    for m in reversed(msgs):
        g = re.search(r"FINAL ANSWER:\s*(.+)", m["text"])
        if g:
            return g.group(1).strip()[:300]
    return msgs[-1]["text"][-300:] if msgs else ""


for sub, system in (("Hand-Crafted", "magentic-one"), ("Algorithm-Generated", "captainagent")):
    d = os.path.join(ww_dir, sub)
    for fn in sorted(os.listdir(d), key=lambda s: int(s.split(".")[0]) if s.split(".")[0].isdigit() else 0):
        if not fn.endswith(".json"):
            continue
        x = json.load(open(os.path.join(d, fn)))
        msgs = []
        for i, m in enumerate(x.get("history", [])):
            role = m.get("name") or m.get("role") or ""
            to = None
            g = re.match(r"(.+?) \(-> (.+?)\)", role)
            if g:
                role, to = g.group(1), g.group(2)
            msgs.append({"i": i, "agent": role, "to": to, "text": str(m.get("content", ""))})
        recs.append({"uid": f"ww-{sub[:4].lower()}-{fn[:-5]}", "ds": "who_and_when", "system": system, "trace_id": f"{sub}/{fn}",
                     "question": x.get("question", ""), "gt": str(x.get("ground_truth", "")), "final_answer": final_from(msgs),
                     "labels": {"is_correct": x.get("is_correct", x.get("is_corrected")), "mistake_agent": x.get("mistake_agent"),
                                "mistake_step": x.get("mistake_step"), "mistake_reason": x.get("mistake_reason")}, "msgs": msgs})

D = json.load(open(mad_path))
for x in D:
    if x["mas_name"] != "Magentic":
        continue
    t = x["trace"]["trajectory"]
    parts = re.split(r"^---------- (.+?) ----------$", t, flags=re.M)
    msgs = []
    for k in range(1, len(parts) - 1, 2):
        text = parts[k + 1].strip()
        text = re.split(r"\nSCENARIO\.PY COMPLETE !#!#", text)[0]
        msgs.append({"i": len(msgs), "agent": parts[k].replace("MagenticOneOrchestrator", "Orchestrator"), "to": None, "text": text})
    # Orchestrator instruction recipient = next speaker
    for a, b in zip(msgs, msgs[1:]):
        if a["agent"] == "Orchestrator" and b["agent"] != "Orchestrator":
            a["to"] = b["agent"]
    ann = x["mast_annotation"]
    if isinstance(ann, str):
        ann = json.loads(ann.replace("'", '"').replace("None", "null"))
    recs.append({"uid": f"mad-mag-{x['trace_id']}", "ds": "mad", "system": "magentic-one", "trace_id": f"{x['trace']['key']}/{x['trace']['index']}",
                 "question": msgs[0]["text"] if msgs else "", "gt": None, "final_answer": final_from(msgs),
                 "labels": {"mast": ann, "mast_any": any(v == 1 for v in ann.values())}, "msgs": msgs})

with open(out, "x") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
print(len(recs), "traces")
