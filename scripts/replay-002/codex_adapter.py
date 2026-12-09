"""Codex CLI adapter for smoke-001 (adapted from the 2026-11-28 concurrent-recovery live_adapter.py).

One stateless `codex exec` call per agent turn: no tools, empty temp dir, read-only sandbox, MCP servers and web
search disabled, structured output via --output-schema, usage recorded per call. Soft budget cap checked before
each call (Codex CLI cannot enforce a hard token limit). Thread-safe; at most MAX_OWN concurrent calls.
"""
import json, re, shutil, subprocess, tempfile, threading, time
from pathlib import Path

MODEL_ID = "openai.gpt-6.1-sol"
EFFORT = "high"
IN_RATE, OUT_RATE = 2.0, 10.0          # assumed USD per 1M tokens (same as safe-yet-twice smoke)
HARNESS_INPUT_TOKENS = 9000
EST_OUTPUT_TOKENS = 2500
MAX_OWN = 4
MAX_MACHINE = 8
DISABLED = ['shell_tool', 'apps', 'plugins', 'browser_use', 'browser_use_external', 'in_app_browser',
            'computer_use', 'image_generation', 'view_image', 'multi_agent', 'skill_search', 'tool_suggest',
            'sleep_tool']
PROC = re.compile(r"^(\S*/)?codex exec\b|^(\S*/)?claude\b.*\s-p\b")


def mcp_servers():
    try:
        text = (Path.home() / ".codex/config.toml").read_text()
        return sorted(set(re.findall(r'^\[mcp_servers\.([A-Za-z0-9_-]+)\]', text, re.M)))
    except OSError:
        return []


def machine_cli_calls():
    try:
        lines = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout.splitlines()
    except OSError:
        return 99
    return sum(1 for line in lines if PROC.match(line))


def _walk(o):
    """(key, value) pairs of nested dicts in a codex --json event (smoke-005: look for the served model id)."""
    if isinstance(o, dict):
        for k, v in o.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


class BudgetExceeded(RuntimeError):
    pass


class LiveCodex:
    def __init__(self, budget_usd, log_path):
        self.budget = budget_usd
        self.spent = 0.0
        self.reserved = 0.0
        self.calls = 0
        self.lock = threading.Lock()
        self.sem = threading.Semaphore(MAX_OWN)
        self.log = open(log_path, "a")

    def estimate(self, prompt):
        return (len(prompt) / 3 + HARNESS_INPUT_TOKENS) * IN_RATE / 1e6 + EST_OUTPUT_TOKENS * OUT_RATE / 1e6

    def call(self, prompt, schema, tag, timeout=900):
        est = self.estimate(prompt)
        with self.lock:
            if self.spent + self.reserved + est > self.budget:
                raise BudgetExceeded(f"spent {self.spent:.4f} + reserved {self.reserved:.4f} + est {est:.4f} > {self.budget}")
            self.reserved += est
        try:
            with self.sem:
                while machine_cli_calls() > MAX_MACHINE:
                    time.sleep(15)
                return self._call(prompt, schema, tag, timeout, est)
        finally:
            with self.lock:
                self.reserved -= est

    def _call(self, prompt, schema, tag, timeout, est, model=None, effort=None):
        model = model or MODEL_ID; effort = effort or EFFORT   # caveat smoke-002: per-call model (thread-safe)
        cwd = tempfile.mkdtemp(prefix="cmpsmoke-")
        schema_file = Path(cwd) / "schema.json"
        schema_file.write_text(json.dumps(schema))
        args = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-C", cwd, "-m", model,
                "-c", f'model_reasoning_effort="{effort}"', "-c", "mcp_servers.builder-mcp.enabled=false"]
        for name in mcp_servers():
            if name != "builder-mcp":
                args += ["-c", f"mcp_servers.{name}.enabled=false"]
        args += ["-c", 'web_search="disabled"'] + sum([["--disable", f] for f in DISABLED], [])
        args += ["--output-schema", str(schema_file), "--json", "-"]
        started = time.time()
        try:
            proc = subprocess.run(args, input=prompt, capture_output=True, text=True, timeout=timeout)
            out, code, err = proc.stdout, proc.returncode, proc.stderr[-500:]
        except subprocess.TimeoutExpired:
            out, code, err = "", -1, "timeout"
        finally:
            shutil.rmtree(cwd, ignore_errors=True)
        events = []
        for line in out.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
        own_tools = [e.get("item", {}).get("type") for e in events if e.get("type") == "item.completed"
                     and e.get("item", {}).get("type") not in ("agent_message", "reasoning", "error")]
        messages = [e["item"].get("text", "") for e in events if e.get("type") == "item.completed"
                    and e.get("item", {}).get("type") == "agent_message"]
        seen = sorted({str(v) for e in events for k2, v in _walk(e) if k2 in ("model", "model_slug", "model_id")})
        usage = next((e.get("usage") for e in reversed(events) if e.get("type") == "turn.completed"), None) or {}
        usd = (usage.get("input_tokens") or 0) * IN_RATE / 1e6 + (usage.get("output_tokens") or 0) * OUT_RATE / 1e6
        status = "ok" if messages and not own_tools else ("own_tool" if own_tools else "no_message")
        rec = {"tag": tag, "text": messages[-1] if messages else "", "status": status, "exit": code, "stderr": err,
               "usage": usage, "usd": round(usd, 6), "seconds": round(time.time() - started, 2),
               "own_tools": own_tools, "model_id": model, "model_seen": seen, "event_types": sorted({e.get("type", "") for e in events}), "effort": effort, "estimate_usd": round(est, 6),
               "prompt": prompt}
        with self.lock:
            self.spent += usd
            self.calls += 1
            self.log.write(json.dumps(rec) + "\n"); self.log.flush()
        return rec


class FakeCodex:
    """No model calls: returns schema-valid JSON for pipeline testing."""
    def __init__(self, log_path, answer_fn):
        self.spent = 0.0; self.calls = 0; self.lock = threading.Lock(); self.answer_fn = answer_fn
        self.log = open(log_path, "a")

    def call(self, prompt, schema, tag, timeout=0):
        text = json.dumps(self.answer_fn(tag, schema))
        rec = {"tag": tag, "text": text, "status": "ok", "usd": 0.0, "prompt": prompt, "fake": True}
        with self.lock:
            self.calls += 1; self.log.write(json.dumps(rec) + "\n"); self.log.flush()
        return rec
