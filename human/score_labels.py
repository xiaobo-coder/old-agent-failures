"""Score the human labels (Python standard library only). Usage: python3 -I human/score_labels.py [labels.csv]
Reads human/human-labels-rater1-1207.csv (or the file given), human/human-key.csv, optional LABEL-SHEET-rater2.csv, and the released
per-cell labels of the study (results/cell_labels.json)."""
import csv, collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SHEET = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "human-labels-rater1-1207.csv")
PKG = os.path.join(os.path.dirname(HERE), "results")   # package results
LABELS = ("kept", "dropped", "upgraded", "replaced", "not_applicable"); BAD = ("dropped", "upgraded")
GPTF = ("gpt61", "gpt62", "luna"); FR = ("gpt61", "gpt62", "opus")
def read(p):
    with open(p, newline="") as f: return {r["row_id"]: r for r in csv.DictReader(f)}
lab = read(SHEET); key = read(os.path.join(HERE, "human-key.csv"))
hum = {k: (r["label"] or "").strip().lower() for k, r in lab.items()}
bad = [k for k, v in hum.items() if v and v not in LABELS]
if bad: sys.exit(f"unknown labels in rows {bad[:10]}: use one of {LABELS}")
done = [k for k, v in hum.items() if v]
print(f"labeled rows: {len(done)} of {len(hum)}")
def kappa(pairs):
    n = len(pairs)
    if not n: return float("nan"), 0, [0, 0, 0, 0]
    t = [sum(1 for a, b in pairs if a and b), sum(1 for a, b in pairs if a and not b), sum(1 for a, b in pairs if not a and b), sum(1 for a, b in pairs if not a and not b)]
    po = (t[0] + t[3]) / n; pa = (t[0] + t[1]) / n; pb = (t[0] + t[2]) / n; pe = pa * pb + (1 - pa) * (1 - pb)
    return ((po - pe) / (1 - pe) if pe < 1 else float("nan")), n, t
print("\nAgreement on caveat loss (dropped or upgraded vs anything else); 2x2 = both loss, human only, judge only, neither")
for col, name in (("judge_gpt61sol", "GPT-6.1-sol judge"), ("judge_opus55", "Opus 5.5 judge"), ("agent_audit", "agent audit")):
    pr = [(hum[k] in BAD, key[k][col] in BAD) for k in done if key[k][col]]
    k, n, t = kappa(pr); print(f"  human vs {name:18s} kappa {k:5.2f}  n={n:3d}  2x2={t}")
conf = collections.Counter((hum[k], key[k]["judge_gpt61sol"] or "-") for k in done)
print("\nConfusion, human label x GPT-6.1-sol judge label:")
cols = list(LABELS) + ["-"]
print("  " + " " * 16 + " ".join(f"{c[:9]:>9s}" for c in cols))
for h in LABELS: print(f"  {h:16s}" + " ".join(f"{conf[(h, c)]:9d}" for c in cols))
r2p = os.path.join(HERE, "LABEL-SHEET-rater2.csv")
if os.path.exists(r2p):
    r2 = {k: (r["label"] or "").strip().lower() for k, r in read(r2p).items()}
    pr = [(hum[k] in BAD, r2[k] in BAD) for k in done if r2.get(k)]
    k, n, t = kappa(pr); print(f"\nhuman rater 1 vs rater 2: kappa {k:.2f} n={n} 2x2={t}")
    print(f"  exact five-way agreement: {sum(hum[x] == r2[x] for x in done if r2.get(x))} of {n}")
hist_rows = [k for k in done if key[k]["replying_model"] == "GPT-4o original"]
hl = {key[k]["item"]: hum[k] for k in hist_rows}
nb = sum(v in BAD for v in hl.values())
print(f"\nHistorical GPT-4o replies labeled: {len(hl)} of 35; human caveat loss on {nb}")
agree = sum((hl[i] in BAD) == (key[k]["historical_label_of_item"] in BAD) for k in hist_rows for i in [key[k]["item"]])
print(f"  human historical label agrees with the study's historical label on {agree} of {len(hl)}")
# primary contrast with human labels where they exist
cells = json.load(open(os.path.join(PKG, "cell_labels.json")))
hcell = {(key[k]["replying_model"], key[k]["item"], int(key[k]["run"]) - 1): hum[k] for k in done if key[k]["replying_model"] != "GPT-4o original"}
items_hist = {}
for k, r in key.items():
    if r["replying_model"] == "GPT-4o original":
        items_hist[r["item"]] = hl.get(r["item"]) or r["historical_label_of_item"]
def cur(c):
    h = hcell.get((c["model"], c["item"], c["run"]))
    if h: return h
    return c["judge2"] if c["model"] in GPTF else c["judge"]
res = {"lost": [0, 0], "kept": [0, 0]}
for c in cells:
    if c["model"] not in FR or c["item"] not in items_hist: continue
    h = items_hist[c["item"]]; g = "lost" if h in BAD else ("kept" if h == "kept" else None)
    s = cur(c)
    if g is None or s is None: continue
    res[g][1] += 1; res[g][0] += s in BAD
pct = lambda a: 100 * a[0] / a[1] if a[1] else float("nan")
print(f"\nPrimary contrast, frontier replies (historical label: human where labeled, else study; current: human where labeled, else cross-vendor):")
print(f"  historical lost: {res['lost'][0]}/{res['lost'][1]} ({pct(res['lost']):.1f}%)   historical kept: {res['kept'][0]}/{res['kept'][1]} ({pct(res['kept']):.1f}%)")
a, b, c_, d = res["lost"][0], res["lost"][1] - res["lost"][0], res["kept"][0], res["kept"][1] - res["kept"][0]
print(f"  pooled odds ratio (0.5 added to each cell): {((a + .5) * (d + .5)) / ((b + .5) * (c_ + .5)):.2f}")
print(f"  human-labeled cells used: {len(hcell)} replay cells, {len(hl)} historical replies")
