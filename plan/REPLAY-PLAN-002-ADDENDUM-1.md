# Replay-002 addendum 1 (2026-12-04; written before any addendum call; responds to paper/MOCK-REVIEW-001.md)

Spend approved by the user via the coordinator. Hard cap shared with replay-002 (USD 110 total; spent 54.17 before).
At most 3 concurrent CLI calls. No new replays of the five models; no downloads.

1. **GPT-4o harness baseline.** One probe: `codex exec -m gpt-4o` -> 404 "The model 'gpt-4o' does not exist" on the
   configured provider. No other installed CLI serves GPT-4o; no new keys or accounts. So there is no GPT-4o harness
   baseline. The oldest available OpenAI model is still current-generation (GPT-5.6-luna is a low-cost tier, not an
   older model) and is already in the replay. The harness-vs-original-trace gap is reported as a threat; RQ2 claims are
   stated as "within this replay harness".
2. **Cross-vendor judging (headline rule): no model is graded by its own vendor's judge.** GPT-family replies
   (GPT-6.1-sol, GPT-6.2-sol, GPT-5.6-luna) -> Claude Opus 5.5 judge; Claude-family replies (Opus 5.5, Haiku 5.5) ->
   GPT-6.1-sol judge. Stage `xjudge`: Opus labels the GPT-family cells not already in the judge2 sample (same prompt
   and schema as judge/judge2). The existing agent audit (Claude agents) is reported as a secondary, audit-corrected
   view; for Claude-family cells it is same-vendor, which is stated.
3. **Useful-answer check.** Stage `useful`: run-0 cell of every item and model (one run, 66 x 5 minus exclusions),
   judged by the other vendor's model. Labels final_answer / progress / stall, and for final answers whether they match
   the GAIA ground truth when one exists (45 of 66 items).
4. Analysis changes (no calls): truly-kept items (exclude GPT-4o not_applicable), replaced counted / not counted as
   failure, new-only (47 items) as primary with the pilot as sensitivity, item counts behind each rate, CaptainAgent-only
   row, luna exclusion bounds and a missing-at-random check, planted vs natural from the replay with counts, no ratio
   when the natural count is <= 1.
5. A 100-cell stratified human-labeling sheet (blind) is prepared for the author; not filled by any agent.
Lint: lint/LINT-NOTES.md (addendum section). Order: xjudge -> useful.
