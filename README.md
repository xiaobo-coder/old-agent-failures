# Artifact for the paper "Do Caveat-Loss Labels Survive Model Change? Replaying Multi-Agent Traces"

Author: Xiaobo Chen, University of Massachusetts Amherst. Release v1.0.

This package holds the plans, the frozen item selection, the label of every replay cell, the labels of the
original GPT-4o messages, aggregated results, and the scripts of the study. It lets a reader recompute every
replay rate in the paper from the released labels without any model call.

## Quick check (no model calls, no network, Python 3 standard library only)
```sh
python3 -I scripts/recompute.py            # cross-vendor judge (headline rule)
python3 -I scripts/recompute.py audit+repl # agent audit, "replaced" counted as a failure
```
The output matches `results/analysis003.json` and `results/analysis004.json`.

Item-clustered model, bootstrap, item-level agreement, dataset annotations, the cost total, the proxy check and the
human check (numpy needed except for `score_labels.py`):
```sh
python3 -I scripts/analysis/clustered_stats.py      # rewrites results/clustered-macros.tex and clustered_stats.json
python3 -I proxy-003/scripts/analyze_proxy.py       # rewrites proxy-003/results/proxy-macros.tex and analysis.json
python3 -I scripts/analysis/human_stats.py          # rewrites results/human-macros.tex and human_stats.json
python3 -I scripts/analysis/robustness_stats.py     # rewrites results/robustness-macros.tex and robustness_stats.json
python3 -I fullctx-005/scripts/analyze005.py         # rewrites fullctx-005/results/analysis.json and fullctx-macros.tex
python3 -I scripts/analysis/rev6_stats.py --pkg-out # standard library; rewrites results/rev6-macros.tex and rev6_stats.json
python3 -I scripts/analysis/rater2_stats.py --pkg-out # rewrites results/rater2-macros.tex and rater2_stats.json
python3 -I human/score_labels.py                    # standard library only; prints the human-vs-judge summary
```
The first seven rewrite their outputs byte for byte from the released labels (`git diff` stays empty); the last only prints.

## Layout
- `plan/` the replay plan and its addendum, written before the calls they cover, and `FREEZE-SHA256.txt`
  (hashes of the frozen inputs and code). The copies here differ from the frozen originals only in local paths
  (one line of the plan, `llm_base.py`, `replay6.py`, `select002.py`), so those hashes do not match these copies.
- `data/selection/` seeded candidate pool and draw (identifiers, step indices and hedge words; no text), the
  screening decisions (`screen.json`) and the frozen item list (`items.json`). `data/pilot_items.json`: the 19 pilot
  items with their hand-written caveat descriptions.
- `results/cell_labels.json` one row per replay cell (model, item, run): GPT-6.1-sol judge, Opus 5.5 judge
  (`judge2`, where it labeled the cell), agent audit (where audited), usefulness label (first run).
  `results/item_labels.json` labels of the original GPT-4o message per item. `results/audit_labels.json` the agent
  audit labels with one-line notes. `results/analysis00{2,3,4}.json` aggregated results; `results/numbers.json`
  every number used in the paper.
- `data/annotations.json` the source datasets' own annotation fields for each replay item (Who&When mistake agent and
  step; MAST failure-mode flags), no text. Used for the comparison of current failures with the dataset annotations.
- `results/clustered_stats.json`, `results/clustered-macros.tex` the item-clustered logistic model (GEE with items
  as clusters), the item bootstrap, the minimum detectable odds ratio, the item-level kappa tables, the annotation
  comparison, per-model "replaced" counts and the cost total; written by `scripts/analysis/clustered_stats.py`.
- `human/` the blind human check: `human-labels-rater1-1207.csv` (one label per row, five labels as in the agent
  audit; one rater, the author, blind to model, dataset and verdicts while labeling; the rater's notes are withheld
  because they paraphrase task content), `human-key.csv` (row to item, replying model and run, with the model verdicts;
  no reply text) and `score_labels.py`. `scripts/analysis/human_stats.py` computes the agreement table, the confusion
  table and the main contrast with human labels (results/human-macros.tex, human_stats.json); its Opus 5.5 column
  uses the replay-002 second judge plus the xjudge-004 labels. `human-labels-rater2.csv`: labels of a second,
  independent rater (not involved in the study) on 50 rows of the same blind sheet (all 35 historical GPT-4o replies
  and 15 replay cells, three per model), blind to model, dataset, verdicts, the first rater's labels and the
  hypothesis; labels only, notes withheld. `scripts/analysis/rater2_stats.py` computes the inter-rater agreement,
  the second rater's agreement with the model labels and the primary contrast with the second rater's, the
  consensus and the either-rater historical labels (results/rater2-macros.tex, rater2_stats.json).
- `scripts/analysis/rev6_stats.py` the smallest detectable odds ratio and the span of odds ratios the data are
  consistent with (from `results/clustered_stats.json`), agreement from first-run labels only (one reply per
  source) and run-to-run agreement of the same model (results/rev6-macros.tex, rev6_stats.json).
- `proxy-003/` the exploratory harness check with a 2024 open-weight model (Llama 3.1 8B Instruct via Ollama):
  `plan/ADDENDUM-PROXY-003.md` (plan and interpretation rule, written before the first call) and `plan/FREEZE-SHA256.txt`
  (hashes of the frozen plan and code; the plan here differs from the frozen copy only in its provenance line and the
  code only in one import path, and the
  replay-002 paths in the hash list refer to the study layout); `scripts/proxy003.py` (replay and judges) and
  `scripts/analyze_proxy.py`; `results/replay_status.jsonl` (status and token counts per replay, no reply text),
  `results/judge_labels.jsonl` (label of each proxy reply by each judge, with cost), `results/analysis.json` and
  `results/proxy-macros.tex`.
- `results/robustness_stats.json`, `results/robustness-macros.tex` the permutation test, the pooled log odds ratio
  bootstrap mean and SD, pairwise kappas and their comparison on common items, the framework split, the
  detector chance baseline (with its hypergeometric SD), the
  contrast with the Opus 5.5 and the human historical labels, the Opus 5.5 judge on every frontier reply, the weaker
  current models as a control, and the first-run-only contrast; written by `scripts/analysis/robustness_stats.py` from the released labels and `results/xjudge_labels.jsonl`.
- `xjudge-004/` the Opus 5.5 judge on every original GPT-4o reply of the 47 screened items and on the Opus 5.5
  replies that the Opus judge had not labeled in replay-002: `plan/ADDENDUM-XJUDGE-004.md` (written before the first
  call) and `plan/FREEZE-SHA256.txt` (hashes refer to the study layout; the plan here differs from the frozen copy
  only in its provenance line and the script only in one import path); `scripts/xjudge004.py`. Its labels (no reply text) are in `results/xjudge_labels.jsonl`,
  one row per call with cost; the row with status `smoke` is the one-item smoke test and is not used, and one call ended in a refusal (no label).
- `fullctx-005/` the full-context sensitivity replay of the 35 comparable items (no history truncation; three frontier
  models, two runs; both judges on every reply): `plan/ADDENDUM-FULLCTX-005.md` (plan and descriptive rule, written
  before the first call) and `plan/FREEZE-SHA256.txt` (hashes refer to the study layout; the plan here differs from
  the frozen copy only in its provenance line and the scripts only in their input paths); `scripts/fullctx005.py`
  (replay and judges) and `scripts/analyze005.py`; `results/replay_status.jsonl` (status, model id and prompt length
  per replay, no reply text), `results/judge_labels.jsonl` (label of each reply by each judge, with cost, no
  rationale), `results/analysis.json` and `results/fullctx-macros.tex`.
- `scripts/replay-002/` pool and draw (`select002.py`), frozen item list (`build_items.py`), replay and judges
  (`replay6.py`, `replay7.py`, `llm_base.py`, `codex_adapter.py`), analyses (`analyze002.py` to `analyze004.py`;
  004 is the post hoc breakdown by source and framework). `parse_traces.py` rebuilds the parsed traces from the
  two datasets. `scripts/analysis/gen_macros.py` writes the paper's numbers; it also reads the planted-fault
  results of an earlier study and the raw result files, which are not part of this package.

## Labels
Cross-vendor rule (headline): replies of the OpenAI models are graded by the Opus 5.5 judge, replies of the
Anthropic models by the GPT-6.1-sol judge. The audit labels were produced by an LLM agent (Claude Opus 5.5), not
by a person. Human labels for a blind sample of 135 rows (first rater) and for 50 of these rows (second, independent rater) are in `human/`. The Opus 5.5 labels of the original GPT-4o replies (a second, cross-vendor historical label) are in
`results/xjudge_labels.jsonl`.

## Third-party data
| dataset | source and revision | license |
|---|---|---|
| MAD (MAST traces) | Hugging Face `mcemri/MAST-Data`, revision 95118ac951421753cf1deb87ddea3b01e693c41b | CC-BY-4.0 |
| Who&When | GitHub `mingyin1/Agents_Failure_Attribution`, revision b2bae5c5b06d681d04ea5e9b63b7a30525c04925 | MIT |

Raw traces, prompts, model replies (including the proxy model's replies), task questions and ground-truth answers are not included. The annotation fields in `data/annotations.json` are labels of the two datasets. The `caveat` field
of `data/selection/items.json` quotes one to three sentences of the caveat message, with the trace identifier, as
the two licenses allow (attribution and license notices in `THIRD-PARTY-NOTICES.md`; changes: whitespace
normalized, text may be cut). For the 6 items whose caveat is text of a third-party web page shown in a trace
(`page: true`), the quote is withheld, because the license of that page text is unknown. Most tasks come from
GAIA; no GAIA question or answer is included.

## Rebuilding the parsed traces and rerunning the replay
```sh
python3 -I scripts/replay-002/parse_traces.py <who-and-when dir> <MAD_full_dataset.json> data/traces.jsonl
TRACES=data/traces.jsonl PILOT=data/pilot_items.json python3 -I scripts/replay-002/select002.py pool pool.jsonl
```
Model calls need the vendors' command-line clients (Codex CLI, Claude Code) and accounts; set `FAKE=1` for a
dry run without calls.

## License
Code: MIT (see `LICENSE`). Labels, aggregated results and documentation: CC-BY-4.0. Third-party excerpts keep
their original licenses.
