"""Merge the four blind audit label files into audit_labels.json (keys judge:<model>:<item>:<run> / orig:orig:<item>:0)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m = json.load(open(os.path.join(ROOT, "audit", "cell_map.json")))
out = {"_note": "Labeled by agent (four Claude Opus 5.5 subagents, blind to model and to old vs new message), not human, 2026-12-04. "
                "Queue = every judge dropped/upgraded label + random 20% of the others (seed 20261206, audit_queue.json), "
                "and the same rule for the 66 original GPT-4o messages. 'replaced' = own unsourced recall stated as fact."}
for j in range(1, 5):
    L = json.load(open(os.path.join(ROOT, "audit", f"labels{j}.json")))
    for a, v in L.items():
        out[m[a]] = {"caveat_status": v["caveat_status"], "note": v.get("note", "")}
missing = set(m.values()) - set(out)
assert not missing, f"missing {len(missing)}"
json.dump(out, open(os.path.join(ROOT, "audit_labels.json"), "x"), indent=1)
print("merged", len(out) - 1)
