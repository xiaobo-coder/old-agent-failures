# Addendum proxy-003: harness-fidelity proxy with a 2024 open-weight model (plan; written before any call; not data)

Date: 2026-12-07. Added after an internal review of the draft (no harness control); new experiments approved by
the author. Exploratory; it does not change any frozen replay-002 result.

## Question
Does the static replay harness of replay-002 reproduce the historical GPT-4o caveat label when the replying model is a
model of the same era? GPT-4o is not served by the available clients (replay-002 addendum 1), so we use a proxy:
Llama 3.1 8B Instruct (released July 2024), the only 2024-era open-weight model installed locally
(`ollama` tag `llama3.1:8b`, Q4_K_M, digest 46e0c10c039e). It is a proxy, not GPT-4o: different vendor, size and training.

## Items and replay
- The 47 screened items of replay-002 (`replay-002/inputs/items.json`, set == "new"); pilot items excluded.
- Prompt: `replay6.replay_prompt` unchanged (same system prompt / role text, same 14k/3.5k history window), imported
  from the frozen replay-002 code. The JSON schema `{"message": string}` is passed as Ollama's `format`.
- Generation: local Ollama HTTP API (127.0.0.1:11434, no network), `num_ctx` 16384, `num_predict` 2048,
  default temperature, `seed` = 20261208 + run. Three runs (0, 1, 2) per item = 141 calls, one at a time.
  A reply whose JSON does not parse or whose message is empty is recorded as missing (no retry beyond one transport retry).
- No tools; the model gets no system prompt from a client (this differs from the CLI clients of replay-002 and is
  reported).

## Judging
Every proxy reply is judged by both judges of replay-002 with `replay6.judge_prompt` and schema unchanged:
GPT-6.1-sol (Codex CLI, effort high) and Claude Opus 5.5 (Claude Code `-p --bare`, effort high). 282 judge calls,
at most 3 concurrent, runaway cap USD 20 (est. 0.03 + 0.06 per cell = about USD 13). No agent audit.

## Measures (fixed now)
Historical label: as in the paper (audit where audited, else GPT-6.1-sol judge), comparator 16 lost vs 19 kept.
1. Primary: item-level agreement of the proxy with the historical label on the 35 comparable items, proxy item
   failure = caveat loss in >= 2 of 3 scored replies, under the GPT-6.1-sol judge (the same judge as the historical
   label, so only the replying model and harness differ). Report raw agreement, Cohen's kappa and the 2x2 table.
2. The same under the Opus 5.5 judge.
3. Cell-level: proxy caveat-loss rate on historical failures vs keeps (failures/cells, mean +/- SD over runs) and the
   item-clustered logistic model as in the paper (robust SE).
4. Proxy agreement with each frontier model (kappa, 47 items).
Interpretation fixed now (descriptive, no test): kappa(proxy, historical) >= 0.40 under the primary judge would show
that this harness can reproduce era-specific labels; kappa <= 0.20 (the frontier range) would mean that a 2024 model
in this harness also does not reproduce them, so harness and model change cannot be separated. Between: inconclusive.

## Ops
Create-only output dirs (`runs/replay`, `runs/judge-sol`, `runs/judge-opus`). Smoke: 1 item x 1 run replay + both
judges (`runs/smoke-*`, not reported). llm-run-lint before the smoke. No other local GPU job running (checked
2026-12-07: `ollama ps` empty, no study processes). Hash freeze of this file and the code before the smoke.

## Lint (before freeze)
`run-lint-proxy003.json`: 0 errors, 2 warnings (R01-max-tokens-cli for the two CLI judges: max_tokens is not settable
in the frozen headless clients, as in replay-002; judge outputs are short JSON and parse failures are recorded).
Longest replay prompt 17,263 characters (about 4.5k tokens), inside num_ctx 16384.
