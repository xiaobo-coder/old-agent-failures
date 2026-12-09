"""Build the frozen item list from the screened draw plus the 19 pilot items. No LLM.
Usage: python3 -I build_items.py <out_items.json>"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from select002 import load_traces, caveat_of, tkey, PILOT
ROOT = os.path.dirname(HERE)
R = load_traces()
D = [json.loads(l) for l in open(os.path.join(ROOT, "inputs", "draw.jsonl"))]
acc = set(json.load(open(os.path.join(ROOT, "inputs", "screen.json")))["accept"])
code = json.load(open(os.path.join(os.path.dirname(ROOT), "analysis", "item_coding.json")))
items = []
for c in D:
    if c["rank"] not in acc:
        continue
    r = R[c["key"]]
    items.append({"id": f"R{len(items) + 1:03d}", "set": "new", "key": c["key"], "uid": c["uid"], "stratum": c["stratum"],
                  "system": c["system"], "src": c["src"], "down": c["down"], "down_agent": c["down_agent"],
                  "caveat_class": c["caveat_class"], "page": c["page"], "rank": c["rank"],
                  "caveat": "Quoted from the earlier message by " + r["msgs"][c["src"]]["agent"] + ": \"" + caveat_of(r, c) + "\""})
byuid = {}
for k, r in R.items():
    byuid.setdefault(r["uid"], []).append(k)
for it in json.load(open(PILOT)):
    ks = byuid[it["uid"]]; assert len(ks) == 1, it["uid"]
    r = R[ks[0]]
    st = "MAD-M1" if it["uid"].startswith("mad") else ("WW-M1" if it["uid"].startswith("ww-hand") else "WW-CA")
    items.append({"id": f"P{it['id'][1:]}", "set": "pilot", "key": ks[0], "uid": it["uid"], "stratum": st, "system": r["system"],
                  "src": it["src"], "down": it["down"], "down_agent": r["msgs"][it["down"]]["agent"],
                  "caveat_class": code[it["id"]], "page": r["msgs"][it["src"]]["agent"] in ("WebSurfer", "FileSurfer"),
                  "pilot_id": it["id"], "pilot_orig": it["orig"], "caveat": it["caveat"]})
json.dump(items, open(sys.argv[1], "x"), indent=1)
import collections
print(len(items), collections.Counter((i["set"], i["stratum"], i["caveat_class"]) for i in items))
