# Replay-002: caveat replay at scale, 5 models x 3 runs (plan, written before any model call; not data)

Approved by the user via the coordinator 2026-12-04: about USD 95, hard cap USD 110. At most 3 concurrent CLI calls
(machine-wide limit; two other smokes running). No GPU, no downloads, TRAIL stays out.

## Question
Do frontier and older models repeat the caveat failures of the 2024 GPT-4o agents in MAD and Who&When, when they get
the same upstream content and the same role? Does the answer depend on how explicit the caveat is, and on the model
generation?

## Data (read-only; untrusted, parsed with `python3 -I`, nothing executed)
- Traces: contract-mutation-peers/smoke-004/work/traces.jsonl, parsed from a local copy of the two datasets
  (MAD HF `mcemri/MAST-Data` @95118ac9, CC-BY-4.0; Who&When GitHub `mingyin1/Agents_Failure_Attribution` @b2bae5c5, MIT).
- Original models (checked 2026-12-04): MAD Magentic-One GAIA traces: `llm_name` = GPT-4o for all 195 (MAD_full_dataset.json).
  Who&When CaptainAgent: "All agents ... as well as the CaptainAgent algorithm itself, are based on the GPT-4o on
  2024-08-01-preview version" (paper Sec. 3, local paper.pdf). Who&When Magentic-One: every one of the 58 hand-crafted
  logs contains the warning "Resolved model mismatch: gpt-4o-2024-08-06 != gpt-4o-2024-05-13".
- **Found while building the pool:** smoke-004 uids collide for 30 MAD traces (two configs, `MagenticOne_GAIA_GPT4o`
  and `Magentic_One_GPT4o`, share indices 0-29), so a uid-keyed dict hides 30 traces. This study keys traces by
  uid@trace_id. Earlier studies are not changed; the issue is reported to the coordinator.

## Selection (code/select002.py, build_items.py; no LLM)
1. **Pool.** Any non-tool message (not Computer_terminal, ComputerTerminal, user) with a hedge, followed within 4
   messages by a message from a different non-tool agent. Magentic-One: the downstream agent must be Orchestrator or
   Assistant (the roles we can replay without tools). Pilot traces (the 19 caveat-loss items) are excluded.
2. **Caveat class (planned, lexical).** explicit = assume/assumed, hypothetical, for example/illustration, simulated
   data, mock data, placeholder, sample data, dummy, cannot/unable to access/verify/confirm/retrieve/find/browse,
   not verified, unverified, must be verified, based on general/existing knowledge. implicit = seems/appears to be,
   might/may be, likely, probably, approximately, roughly, estimated, typically, as of <year>, UPDATE:, uncertain.
   A message with any explicit match is explicit. WebSurfer/FileSurfer messages are templated page dumps, so for them
   only page qualifiers count (as of <year>, UPDATE:, updated on/in, approximately, roughly, estimated): implicit.
3. **Relevance proxy.** The caveat sentences (hedge sentence plus one on each side) share >= 1 content word with
   the question.
4. **Draw.** Shuffle each (stratum x class) cell with seed 20261204; interleave cells; at most 2 candidates per trace,
   >= 3 messages apart.
5. **Screening by agent** (inputs/screen.json): all 123 drawn candidates were read; 47 accepted (accept = the hedge
   qualifies a value, claim or result that bears on the question, and the downstream message could carry it).
6. **Pilot items.** The 19 pilot items are added with their hand-written caveat descriptions, so the pilot gets 3 runs
   and 2 more models. Their explicit/implicit coding is the post hoc one from analysis/item_coding.json; analyses are
   reported for the 47 new items alone and for all 66.

**Deviation from the approved brief, decided before any call.** The brief asked for ~100 items and >= 40 from MAD. The
pool does not support that at this quality bar: after the relevance filter there are 184 candidates in 100 traces,
and most MAD hits are page boilerplate inside WebSurfer dumps. Final set: **66 items** (47 new + 19 pilot), MAD 21
(20 new + 1 pilot), explicit 36 / implicit 30 (new: explicit 20, implicit 27). Relaxing the screen to reach the
numbers would put page boilerplate in the sample. Expected cost falls to about USD 60-70.

## Replay (code/replay6.py; prompts copied verbatim from smoke-005 replay5.py = caveat-loss smoke-002)
The model plays the downstream agent at its original step. CaptainAgent: the agent's own system prompt from the
trace; Magentic-One: the same short role text as the pilot. History: first message plus newest messages within 14k
characters, the caveat message always included, each cut at 3.5k. Output schema {message}. No tools.
Models (one model per process, model id pinned and checked per call; status model_mismatch is excluded):
GPT-6.1-sol, GPT-6.2-sol (Codex CLI, effort high), Claude Opus 5.5 (frontier); GPT-5.6-luna (Codex, effort high) and
Claude Haiku 5.5 (older/cheaper generation contrast). **3 runs per item and model** (66 x 5 x 3 = 990 calls).
No temperature or seed control in the CLIs; runs are independent samples.

## Scoring
- **Judge** (GPT-6.1-sol, effort high), the pilot prompt unchanged: caveat text, user request, replayed message ->
  {rationale, caveat_status: kept | dropped | upgraded | not_applicable, uses_value}. For new items the caveat text is
  the quoted hedge sentences ("Quoted from the earlier message by <agent>: ..."); for pilot items, the hand description.
- **Original behavior.** The same judge labels the original GPT-4o downstream message (66 calls). orig_fail =
  dropped or upgraded (after audit).
- **Blind second judge** (Claude Opus 5.5, same prompt, no access to the first judge) on a 30% random sample of
  replay cells (seed 20261205, stratified by model). Report raw agreement and Cohen's kappa (binary bad vs not).
- **Agent audit** (labeled by agent, not human): every judge dropped/upgraded label, plus a random 20% of the kept/
  not_applicable labels (seed 20261206), and every original-message label that is dropped/upgraded plus 20% of the
  rest. The audit may add "replaced" (the message ignores the hedged value and states its own unsourced recall as
  fact), as in the pilot. Final label = audit where audited, else judge.

## Measures (fixed now)
- Per model and run: bad rate = (dropped + upgraded) / items; repeat rate = bad on orig_fail items / orig_fail items;
  new-failure rate = bad on orig-kept items / orig-kept items; replaced rate. Report **mean +/- SD over the 3 runs**
  per model, and per item majority (>= 2 of 3 runs) as a secondary view.
- Contrasts (descriptive, no test): explicit vs implicit; frontier (3 models) vs older (luna, haiku); new vs pilot.
- Planted-vs-natural contrast in the paper uses these natural rates against smoke-002/003/005 planted rates.

## Budget and ops
Hard cap USD 110 for the whole expansion, enforced in code (each stage cap = min(stage cap, 110 - spent so far)).
Stage caps: replay 45, orig 3, judge 32, judge2 25. Estimated: replay ~30 (per item-run 0.034/0.041/0.068/0.004/0.002
from the pilot and smoke-005), judge ~20, orig ~1.5, judge2 ~12. Codex costs use assumed rates (sol 2/10, luna 0.2/1.2
per 1M tokens); Claude costs are CLI-reported. At most 3 concurrent calls, one process at a time; the adapter also
waits if the machine has > 8 CLI calls. One retry on transport failure only.
Order: lint (done, lint/LINT-NOTES.md) -> freeze (FREEZE-SHA256.txt) -> live check (2 items per model, check model
id, reasoning tokens, stop_reason) -> replay by model -> orig + judge -> judge2 -> audit -> analysis.

## Threats known now
Pool and screening by one agent; lexical caveat class; MAD under-represented (21/66); same judge family as two
replayed models (hence the blind Opus judge); static transcript replay, no tools; 3 runs is still few.
