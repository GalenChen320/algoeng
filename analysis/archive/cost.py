"""API cost of one agent run at the providers' official list prices (USD), used for $/task in Table 1.

Tokens are summed over the run's model requests, one `step_finish` event per request in
<trial>/agent/opencode.txt. OpenCode reports per request
    input (uncached prompt), cache.read, cache.write (prompt), output, reasoning,
with total = input + cache.read + cache.write + output + reasoning. Reasoning tokens are billed as
output. A few logs have one of these numbers masked as [REDACTED]; it is recovered from `total`.

Prices in USD per 1M tokens, checked on 2026-11-12:
  gpt-6.1-sol          platform.openai.com/docs/pricing (standard tier). Cache writes use the default
                       30-minute retention; the runs do not request the 12-hour one. A request with
                       > 272k prompt tokens is billed entirely at 2x (input, cache) and 1.5x (output);
                       cached tokens are counted towards the threshold.
  kimi-k3.1-pro        kimi.ai Kimi K3.1 Pro pricing page (USD); one rate at every prompt length.
  deepseek-v4.1-flash  api-docs.deepseek.com/quick_start/pricing. All requests are billed at the peak
                       rates (2x the off-peak rates), regardless of the time of the request.
  glm-5.3              docs.z.ai/guides/overview/pricing; one rate at every prompt length, cache
                       storage is free.
  grok-4.7             docs.x.ai/developers/pricing. A request whose prompt (incl. cached tokens) has
                       >= 200k tokens is billed entirely at the long-context rates.
  hy4                  tencentcloud.com TokenHub model prices (list price, CNY 6 / 0.3 / 18 converted
                       by TokenHub; the 50% promotion until 2026-12-31 is not applied).
  minimax-m3.1-flash   platform.minimax.io/docs/pricing/overview; no cache-write price is listed.
  claude-opus-5-5      platform.claude.com/docs/en/about-claude/pricing; 5-minute cache writes, one rate
                       over the full 1M context, thinking tokens billed as output.
"""

import json
import re
from pathlib import Path

# input, cache read, cache write, output (incl. reasoning)
PRICES = {
    "gpt-6.1-sol": (2.00, 0.10, 2.50, 10.00),
    "kimi-k3.1-pro": (2.00, 0.20, 2.00, 10.00),
    "deepseek-v4.1-flash": (0.30, 0.006, 0.30, 1.20),  # peak rates for every request
    "glm-5.3": (1.40, 0.26, 1.40, 4.40),
    "grok-4.7": (2.00, 0.50, 2.00, 6.00),  # x2 for long-context requests
    "hy4": (0.834, 0.042, 0.834, 2.501),
    "minimax-m3.1-flash": (0.15, 0.015, 0.15, 0.60),
    "claude-opus-5-5": (4.00, 0.20, 5.00, 20.00),
}
GROK_LONG = 200_000
GPT_LONG = 272_000
FIELDS = ("input", "read", "write", "output", "reasoning")
REDACTED = re.compile(r"\[REDACTED\]")


def steps(trial):
    """Yield (timestamp_ms, {input, read, write, output, reasoning}) per model request."""
    for line in open(Path(trial) / "agent/opencode.txt", errors="ignore"):
        if '"step_finish"' not in line[:60]:
            continue
        ev = json.loads(REDACTED.sub("null", line))
        if ev.get("type") != "step_finish":
            continue
        k = ev["part"]["tokens"]
        tok = {
            "input": k["input"],
            "read": k["cache"]["read"],
            "write": k["cache"]["write"],
            "output": k["output"],
            "reasoning": k.get("reasoning", 0),
        }
        total = k.get("total")  # absent in logs of older OpenCode versions
        missing = [f for f in FIELDS if tok[f] is None]
        if missing:
            assert len(missing) == 1 and total is not None, (trial, ev)
            tok[missing[0]] = total - sum(tok[f] for f in FIELDS if f != missing[0])
        assert total is None or total == sum(tok.values()), (trial, ev)
        yield ev["timestamp"], tok


def run_cost(model, trial):
    """Return (cost_usd, token totals) for one run."""
    p_in, p_read, p_write, p_out = PRICES[model]
    cost, tot = 0.0, dict.fromkeys(FIELDS, 0)
    for ts, t in steps(trial):
        for f in FIELDS:
            tot[f] += t[f]
        m_prompt = m_out = 1.0
        prompt = t["input"] + t["read"] + t["write"]
        if model == "grok-4.7" and prompt >= GROK_LONG:
            m_prompt = m_out = 2.0
        if model == "gpt-6.1-sol" and prompt > GPT_LONG:
            m_prompt, m_out = 2.0, 1.5
        cost += (
            m_prompt * (t["input"] * p_in + t["read"] * p_read + t["write"] * p_write)
            + m_out * (t["output"] + t["reasoning"]) * p_out
        ) / 1e6
    return cost, tot


def check_against_result(trial, tot):
    """The harness's result.json (when present) must agree: n_input = input + read, n_cache = read."""
    a = json.load(open(Path(trial) / "result.json")).get("agent_result") or {}
    if not a.get("n_input_tokens"):
        return False
    assert (a["n_input_tokens"], a["n_cache_tokens"], a["n_output_tokens"]) == (
        tot["input"] + tot["read"],
        tot["read"],
        tot["output"],
    ), (trial, a, tot)
    return True
