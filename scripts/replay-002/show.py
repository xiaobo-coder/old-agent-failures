import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from select002 import load_traces, caveat_of
R = load_traces()
D = [json.loads(l) for l in open(sys.argv[1])]
a, b = int(sys.argv[2]), int(sys.argv[3])
for c in D[a:b]:
    r = R[c["key"]]
    print(f"#{c['rank']} {c['uid']} {c['stratum']}/{c['caveat_class'][:3]} {c['src_agent']}->{c['down_agent']} | Q: {r['question'][:110]!r}")
    print("   CAV:", caveat_of(r, c)[:420])
    print("   DOWN:", r["msgs"][c["down"]]["text"][:160].replace("\n", " "))
