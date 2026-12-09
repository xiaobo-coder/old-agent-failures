# Addendum xjudge-004: Opus 5.5 judge on the historical GPT-4o replies and on the remaining Opus 5.5 replies
(plan; written before any call; not data)

Date: 2026-12-08. Added after an internal review of the draft; new calls approved by the author. Exploratory
addition; no frozen replay-002 result changes.

## Calls
Judge: Claude Opus 5.5 (Claude Code `claude -p --bare`, effort high, no tools), `replay6.judge_prompt` and schema
unchanged (the same prompt and schema as every judge in replay-002).
1. `hist`: the original GPT-4o downstream message of each of the 47 screened items (text taken from the parsed trace
   exactly as the `orig` stage of replay-002 did). 47 calls.
2. `opuscells`: the replies of Opus 5.5 on the 47 screened items that the Opus judge did not label in replay-002
   (the 70% outside the blind second-judge sample). 98 calls.
At most 3 concurrent calls; runaway cap USD 15 (estimate 145 x 0.06 = USD 8.7). Create-only output dirs. 1-item smoke
first (`runs/smoke`, not reported). No other study is disturbed (ps checked).

## Measures (fixed now)
A. Agreement of the Opus historical label with the paper's historical label (GPT-6.1-sol judge, audit-corrected) and
   with the human label: raw agreement, Cohen's kappa, 2x2, on caveat loss (dropped|upgraded vs other).
B. Primary contrast re-run with the Opus historical label (comparator: Opus-lost vs Opus-kept items; current label:
   cross-vendor rule), pooled counts and the item-clustered logistic model; also with the human historical label.
C. Single-judge item-level kappas: with the Opus judge on every frontier reply and on the historical reply (all
   sources judged by Opus), in addition to the single-judge GPT-6.1-sol version computed from stored labels.
Interpretation is descriptive; no decision rule.

## Lint (before freeze)
0 errors, 1 warning (R01-max-tokens-cli: not settable in the frozen headless client, as in replay-002). Fake run: 47 + 98 = 145 jobs.
