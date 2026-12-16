"""Configuration, proxy contracts for the two new models."""

import json
import shlex
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
from algoeng_harness.agent import OfflineOpenCode
from algoeng_harness.run_config import CACHE_TRIAL_HEADER, RunConfig, model_family
from fastapi.testclient import TestClient
from harbor.cli.jobs import parse_kwargs
from model_proxy import build_app

CASES = [
    ("grok-4.7", 500000, 499999, ("low", "medium", "high", "xhigh"), "max_tokens"),
    (
        "minimax-m3.1-flash",
        1000000,
        524288,
        ("low", "medium", "high", "xhigh", "max"),
        "max_completion_tokens",
    ),
]


class NewModelTests(unittest.TestCase):
    def test_all_efforts_and_payloads(self):
        for model, context, output, efforts, field in CASES:
            for prefix in ("", "vendor/"):
                for effort in efforts:
                    with self.subTest(model=prefix + model, effort=effort):
                        cfg = RunConfig.from_env(
                            {
                                "ALGOENG_MODEL": prefix + model,
                                "ALGOENG_HARNESS": "opencode",
                                "ALGOENG_HARNESS_VERSION": "1.19.5",
                                "ALGOENG_CONTEXT_WINDOW": str(context),
                                "ALGOENG_MAX_OUTPUT_TOKENS": str(output),
                                "ALGOENG_REASONING_EFFORT": effort.upper(),
                            }
                        )
                        self.assertEqual(cfg.reasoning_effort, effort)
                        self.assertEqual(cfg.protocol, "chat")
                        body = {
                            "model": cfg.model,
                            "messages": [],
                            "max_tokens": 1,
                            "max_completion_tokens": 2,
                            "thinking": {"type": "disabled"},
                            "reasoning": {"effort": "none"},
                            "reasoning_effort": "none",
                            "output_config": {"effort": "low"},
                            "reasoning_split": False,
                        }
                        before = json.dumps(body, sort_keys=True)
                        sent = cfg.apply_request(body, "chat")
                        self.assertEqual(sent[field], output)
                        self.assertEqual(sent["reasoning_effort"], effort)
                        self.assertNotIn(
                            "max_tokens"
                            if field == "max_completion_tokens"
                            else "max_completion_tokens",
                            sent,
                        )
                        self.assertNotIn("reasoning", sent)
                        self.assertNotIn("output_config", sent)
                        if model_family(model) == "minimax":
                            self.assertEqual(sent["thinking"], {"type": "adaptive"})
                            self.assertTrue(sent["reasoning_split"])
                        else:
                            self.assertNotIn("thinking", sent)
                        self.assertEqual(json.dumps(body, sort_keys=True), before)
                for invalid in ("default", "none", "minimal", "typo", *({"max"} - set(efforts))):
                    with self.assertRaises(ValueError):
                        replace(cfg, reasoning_effort=invalid).validate()
                with self.assertRaises(ValueError):
                    replace(cfg, harness="claude-code", max_output_tokens=64000).validate()
            self.assertNotEqual(model_family(model), "unknown")
            self.assertEqual(model_family(model.upper()), model_family(model))
            with self.assertRaises(ValueError):
                RunConfig(
                    model + "-unverified", "opencode", "1.19.5", context, output, efforts[-1]
                ).validate()

    def test_budget_guards_do_not_silently_clamp(self):
        cfg = RunConfig("grok-4.7", "opencode", "1.19.5", 500000, 500000, "xhigh")
        with self.assertRaisesRegex(ValueError, "shared input/output"):
            cfg.validate()
        self.assertEqual(cfg.max_output_tokens, 500000)
        with self.assertRaisesRegex(ValueError, "524288"):
            RunConfig("minimax-m3.1-flash", "opencode", "1.19.5", 1000000, 524289, "max").validate()

    def test_agent_registration(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            for model, context, output, efforts, field in CASES:
                cfg = RunConfig(model, "opencode", "1.19.5", context, output, efforts[-1])
                args = cfg.agent_args("http://127.0.0.1:12345")
                kwargs = parse_kwargs([args[i + 1] for i, v in enumerate(args) if v == "--ak"])
                agent = OfflineOpenCode(
                    logs_dir=Path(temporary) / model / "agent",
                    model_name="algoeng/" + model,
                    skip_model_parsing=True,
                    **kwargs,
                )
                parts = shlex.split(agent._build_register_config_command())
                native = json.loads(parts[parts.index("echo") + 1])
                spec = native["provider"]["algoeng"]["models"][model]
                expected_limits = {"context": context, "output": output}
                if model_family(model) == "grok":
                    expected_limits["input"] = context
                    self.assertEqual(native["compaction"], {"auto": True, "reserved": 20000})
                self.assertEqual(spec["limit"], expected_limits)
                self.assertTrue(spec["reasoning"])
                self.assertEqual(spec["interleaved"], {"field": "reasoning_content"})
                self.assertEqual(
                    native["provider"]["algoeng"]["options"]["headers"][CACHE_TRIAL_HEADER],
                    agent.cache_trial_id,
                )
                self.assertFalse(native["snapshot"])

    def test_proxy_stream_tools_and_cache_identity(self):
        for model, context, output, efforts, field in CASES:
            with (
                self.subTest(model=model),
                tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary,
            ):
                cfg = RunConfig(model, "opencode", "1.19.5", context, output, efforts[-1])
                captured = []
                history = [
                    {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "prior reasoning",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "read", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "fixture"},
                ]
                chunks = [
                    {
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"reasoning_content": "new reasoning"},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}
                        ],
                    },
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 5,
                            "prompt_tokens_details": {"cached_tokens": 80},
                        },
                    },
                ]
                wire = (
                    "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
                )

                async def handler(request):
                    captured.append(request)
                    return httpx.Response(
                        200, text=wire, headers={"Content-Type": "text/event-stream"}
                    )

                args = SimpleNamespace(
                    run_config=cfg,
                    allow_from="127.0.0.0/8",
                    concurrency=1,
                    rpm=0,
                    upstream="http://mock/standard",
                    key_file=Path(temporary) / "unused.env",
                    log=str(Path(temporary) / "log.jsonl"),
                    cache_task_id=True,
                    deadline=10,
                    read_timeout=2,
                    max_attempts=1,
                    log_every=1,
                    breaker_base=0.001,
                    breaker_max=0.001,
                    base_delay=0.001,
                    max_delay=0.001,
                    ping_sec=0.005,
                    dump_dir="",
                )
                upstream = httpx.AsyncClient(
                    base_url=args.upstream, transport=httpx.MockTransport(handler)
                )
                with TestClient(
                    build_app(args, SimpleNamespace(get=lambda: "fake-key"), upstream),
                    client=("127.0.0.1", 9999),
                ) as client:
                    for binding in ("a" * 32, "b" * 32, "a" * 32):
                        response = client.post(
                            "/v1/chat/completions",
                            headers={CACHE_TRIAL_HEADER: binding},
                            json={"model": model, "messages": history, "stream": True},
                        )
                        self.assertEqual(response.status_code, 200)
                        self.assertIn("[DONE]", response.text)
                        self.assertIn("new reasoning", response.text)
                    self.assertTrue(client.get("/healthz").json()["cache_task_id"])
                for request, binding in zip(captured, ("a" * 32, "b" * 32, "a" * 32)):
                    self.assertEqual(request.headers["Authorization"], "Bearer fake-key")
                    body = json.loads(request.content)
                    self.assertEqual(body["messages"], history)
                    self.assertEqual(body[field], output)
                    self.assertEqual(body["reasoning_effort"], efforts[-1])
                logs = [
                    json.loads(line)
                    for line in (Path(temporary) / "log.jsonl").read_text().splitlines()
                ]
                self.assertEqual(logs[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 80)


if __name__ == "__main__":
    unittest.main()
