# Addendum fullctx-005: full-context sensitivity replay of the 35 comparable screened items
(plan; written and hash-frozen before any call; not data)

Date: 2026-12-08. Added after an internal review of the draft (truncation threat). New calls approved by the
author; runaway cap USD 40. Sensitivity analysis
only: no frozen replay-002 result and no primary result of the paper changes.

## What changes and what does not
- Items: the 35 comparable screened items (16 historical failures, 19 historical keeps; `inputs/item_labels.json`,
  field `final`, a copy of the released labels).
- Models: GPT-6.1-sol, GPT-6.2-sol (Codex CLI), Opus 5.5 (Claude Code), effort high, exactly as in replay-002.
- Prompt: `replay6.replay_prompt` unchanged except that the history is not truncated (CTX = MSG = 10**9): every
  message before the replied step, uncut, still without "Orchestrator (thought)" and "Next speaker" lines. The header
  line "(oldest first; long messages are cut)" is kept verbatim so that only the history differs. Longest prompt
  58,453 characters (about 17k tokens), within every client's context; 22 of the 35 prompts differ from the truncated
  ones, 13 are identical (their history already fit).
- Judges: `replay6.judge_prompt` and schema unchanged. Both judges label every full-context reply: GPT-6.1-sol
  (Codex) and Opus 5.5 (Claude Code). Cross-vendor rule as in the paper (Opus judge for OpenAI replies, GPT-6.1-sol
  for Opus replies).
- Runs: run index 0 (one run per model and item, 105 replays). A second run (index 1) is added only if, after run 0
  and its judging, the study has spent at most USD 18 and the local time is before 06:00; then the analysis is
  reported for run 0 alone and for runs 0 and 1 pooled.
- Comparator: the truncated replay-002 replies of the same model, item and run index, with the stored labels of the
  same judge (GPT-6.1-sol judge on every cell; Opus judge on every OpenAI and Opus cell, replay-002 + xjudge-004).

## Measures (fixed now; `code/analyze005.py`, frozen)
Per rule (cross-vendor; GPT-6.1-sol judge for all; Opus judge for all), for full-context and truncated replies:
per-model and pooled frontier caveat-loss rate on the 35 items; historical-failure vs historical-keep counts and the
pooled odds ratio (0.5 added to each cell); cell-level agreement of full-context vs truncated loss (cross-vendor).

## Descriptive rule stated in advance (no GO decision)
Per single-judge rule (GPT-6.1-sol for all; Opus 5.5 for all), truncation is "material here" if the pooled frontier
loss rate moves by at least 10 percentage points (full minus truncated, same runs) or the lost-vs-kept odds ratio is on
the other side of 1 than the truncated odds ratio. Truncation is called **material** if this holds under both
judges; otherwise "not material". The cross-vendor rule is reported alongside. With one run on 35 items the odds ratio
is noisy; the rate change is the more stable measure, and both are reported as they come out.

## Operations
At most 2 concurrent calls from this study; before each call the script waits while other top-level CLI calls on the
machine exceed 6 (another study is running; machine-wide total <= 8). Stages run one at a time and one model per
process. Runaway cap USD 40 over all runs of this study (`spent_all`). Create-only run directories. Smoke first: one
item per replay model and both judges on those replies (`runs/smoke-*`, not reported). llm-run-lint on the fake run.

## Lint (before freeze)
Fake run: 105 replay + 210 judge prompts. 0 errors after review; 2 warnings R01-max-tokens-cli (not settable in the
frozen headless clients, as in replay-002; stop_reason recorded per call). R07 "placeholders" ({GB}, {Volume},
{image_path}, ...): every token occurs verbatim in the trace texts (checked by script), not template slots; accepted as
in replay-002 LINT-NOTES.
