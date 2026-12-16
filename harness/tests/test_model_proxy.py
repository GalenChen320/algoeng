import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx
from algoeng_harness.run_config import CACHE_TRIAL_HEADER, CLAUDE_ALIAS, RunConfig
from fastapi.testclient import TestClient
from model_proxy import KeyStore, build_app


class FakeKeys:
    def get(self):
        return "fake-test-key"


class EventStream(httpx.AsyncByteStream):
    def __init__(self, events, delay=0):
        self.events, self.delay = events, delay
        self.closed = False

    async def __aiter__(self):
        for event in self.events:
            await asyncio.sleep(self.delay)
            yield event

    async def aclose(self):
        self.closed = True


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.sent = []

    def proxy(
        self,
        handler,
        *,
        codex=False,
        opencode=False,
        effort="default",
        deadline=2,
        cache_enabled=True,
        config=None,
        keys=None,
    ):
        if config is not None:
            cfg = config
        elif opencode:
            cfg = RunConfig("deepseek-v4.1-flash", "opencode", "1.2.15", 1000000, 384000, effort)
        else:
            cfg = RunConfig(
                "gpt-test" if codex else "claude-opus-5-5",
                "codex" if codex else "claude-code",
                "2.1.312",
                200000,
                64000,
                effort,
            )
        args = SimpleNamespace(
            run_config=cfg,
            allow_from="127.0.0.0/8",
            concurrency=10,
            rpm=0,
            breaker_base=0.001,
            breaker_max=0.001,
            read_timeout=1,
            upstream="http://mock/standard",
            key_file=Path(self.tmp.name) / "fake.env",
            log=str(Path(self.tmp.name) / "log.jsonl"),
            cache_task_id=cache_enabled,
            deadline=deadline,
            dump_dir="",
            max_attempts=2,
            log_every=1,
            ping_sec=0.005,
            base_delay=0.001,
            max_delay=0.001,
        )

        async def capture(request):
            self.sent.append(request)
            return await handler(request)

        upstream = httpx.AsyncClient(base_url=args.upstream, transport=httpx.MockTransport(capture))
        app = build_app(args, keys or FakeKeys(), upstream_client=upstream)
        return TestClient(app, client=("127.0.0.1", 9999), headers={CACHE_TRIAL_HEADER: "a" * 32})

    def test_trial_identity_overrides_content_and_cli_sessions(self):
        async def handler(request):
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
            )

        for options, path, model in (
            ({}, "/v1/messages", CLAUDE_ALIAS),
            ({"opencode": True}, "/v1/chat/completions", "deepseek-v4.1-flash"),
            ({"codex": True}, "/v1/responses", "gpt-test"),
        ):
            with self.subTest(path=path), self.proxy(handler, **options) as client:
                self.sent.clear()
                for ctid, content, session in (
                    ("a" * 32, "same", "old"),
                    ("b" * 32, "same", "old"),
                    ("a" * 32, "compacted", "new"),
                ):
                    body = {
                        "model": model,
                        "metadata": {"user_id": session},
                        "prompt_cache_key": session,
                    }
                    body.update(
                        {"input": content}
                        if options.get("codex")
                        else {"messages": [{"role": "user", "content": content}]}
                    )
                    response = client.post(
                        path,
                        json=body,
                        headers={
                            CACHE_TRIAL_HEADER: ctid,
                            "session_id": session,
                            "x-opencode-session": session,
                            "Authorization": "Bearer client-placeholder",
                        },
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(self.sent[-1].headers["Authorization"], "Bearer fake-test-key")
                    self.assertNotIn(CACHE_TRIAL_HEADER, self.sent[-1].headers)
                    self.assertNotIn("session_id", self.sent[-1].headers)
                rows = [
                    json.loads(line)
                    for line in (Path(self.tmp.name) / "log.jsonl").read_text().splitlines()
                ]
                ids = ["a" * 32, "b" * 32, "a" * 32]
                self.assertEqual([r["ctid"] for r in rows[-3:]], ids)

    def test_missing_invalid_or_duplicate_trial_identity_fails_closed(self):
        async def handler(request):
            self.fail("unbound requests must not reach upstream")

        for options, path, model in (
            ({}, "/v1/messages", CLAUDE_ALIAS),
            ({"opencode": True}, "/v1/chat/completions", "deepseek-v4.1-flash"),
            ({"codex": True}, "/v1/responses", "gpt-test"),
        ):
            with self.subTest(path=path), self.proxy(handler, **options) as client:
                del client.headers[CACHE_TRIAL_HEADER]
                body = {
                    "model": model,
                    "messages": [],
                    "input": "hi",
                    "stream": True,
                    "metadata": {"user_id": "legacy"},
                    "prompt_cache_key": "legacy",
                }
                for headers in (
                    {},
                    {CACHE_TRIAL_HEADER: ""},
                    {CACHE_TRIAL_HEADER: "not-an-id"},
                    {CACHE_TRIAL_HEADER: "a" * 33},
                    {CACHE_TRIAL_HEADER: "g" * 32},
                    [(CACHE_TRIAL_HEADER, "a" * 32), (CACHE_TRIAL_HEADER, "b" * 32)],
                ):
                    response = client.post(path, json=body, headers=headers)
                    self.assertEqual(response.status_code, 400)
                    self.assertIn(CACHE_TRIAL_HEADER, response.json()["error"]["message"])
        self.assertEqual(self.sent, [])

    def test_trial_identity_survives_stream_retry(self):
        async def handler(request):
            if len(self.sent) == 1:
                return httpx.Response(429, text="rate limit")
            return httpx.Response(
                200,
                stream=EventStream(
                    [
                        b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                ),
            )

        with self.proxy(handler, opencode=True) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek-v4.1-flash",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            self.assertIn("[DONE]", response.text)
            self.assertNotIn("event: error", response.text)
        self.assertEqual(len(self.sent), 2)
        self.assertEqual({r.headers["Authorization"] for r in self.sent}, {"Bearer fake-test-key"})

    def test_explicit_cache_disable_does_not_require_trial_identity(self):
        async def handler(request):
            return httpx.Response(200, json={"choices": []})

        with self.proxy(handler, opencode=True, cache_enabled=False) as client:
            del client.headers[CACHE_TRIAL_HEADER]
            response = client.post(
                "/v1/chat/completions", json={"model": "deepseek-v4.1-flash", "messages": []}
            )
            self.assertEqual(response.status_code, 200)
        self.assertEqual(self.sent[0].headers["Authorization"], "Bearer fake-test-key")

    def test_health_identity_distinguishes_disabled_cache(self):
        async def handler(request):
            self.fail("health checks must not reach upstream")

        with self.proxy(handler) as client:
            enabled = client.get("/healthz").json()
        with self.proxy(handler, cache_enabled=False) as client:
            disabled = client.get("/healthz").json()
        self.assertTrue(enabled["cache_task_id"])
        self.assertFalse(disabled["cache_task_id"])
        self.assertNotEqual(enabled["runtime_identity"], disabled["runtime_identity"])

    def test_chat_policy_and_usage(self):
        async def handler(request):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 2,
                        "prompt_tokens_details": {"cached_tokens": 80},
                    },
                },
            )

        with self.proxy(handler, effort="high") as client:
            r = client.post(
                "/v1/messages",
                json={
                    "model": CLAUDE_ALIAS,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 32000,
                    "stream": False,
                },
                headers={"anthropic-beta": "ignored", "x-api-key": "placeholder"},
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["usage"]["cache_read_input_tokens"], 80)
            self.assertEqual(r.json()["model"], CLAUDE_ALIAS)
            self.assertEqual(self.sent[0].url.path, "/standard/v1/chat/completions")
            wire = json.loads(self.sent[0].content)
            self.assertEqual(wire["model"], "claude-opus-5-5")
            self.assertEqual(wire["max_tokens"], 64000)
            self.assertEqual(wire["output_config"], {"effort": "high"})
            self.assertNotIn("x-api-key", self.sent[0].headers)
            self.assertNotIn("anthropic-beta", self.sent[0].headers)
            self.assertIn("runtime_identity", client.get("/healthz").json())

    def test_exact_path_method_and_model_rejection(self):
        async def handler(request):
            self.fail("forbidden requests must never reach the upstream")

        with self.proxy(handler) as client:
            for path in ("/etc/passwd", "/evil/v1/messages", "/v1/responses", "/openapi.json"):
                self.assertEqual(client.post(path, json={}).status_code, 404)
            self.assertEqual(client.get("/v1/messages").status_code, 405)
            self.assertEqual(client.post("/v1/messages", json=[]).status_code, 400)
            self.assertEqual(client.post("/v1/messages", json={"model": "other"}).status_code, 400)
        self.assertEqual(self.sent, [])

    def test_native_responses_roundtrip(self):
        async def handler(request):
            self.assertEqual(request.url.path, "/standard/v1/responses")
            wire = json.loads(request.content)
            self.assertEqual(wire["max_output_tokens"], 64000)
            self.assertEqual(wire["reasoning"], {"effort": "high"})
            self.assertEqual(wire["input"][0]["type"], "function_call_output")
            return httpx.Response(
                200,
                json={
                    "object": "response",
                    "status": "completed",
                    "output": [],
                    "usage": {"input_tokens": 10},
                },
            )

        with self.proxy(handler, codex=True, effort="high") as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-test",
                    "input": [{"type": "function_call_output", "call_id": "call1", "output": "ok"}],
                },
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["object"], "response")
            self.assertEqual(client.post("/v1/messages", json={}).status_code, 404)

    def test_opencode_gpt_xhigh_responses_tools_and_stream(self):
        cfg = RunConfig("gpt-6.1-sol", "opencode", "1.19.5", 1050000, 128000, "xhigh")
        history = [{"type": "function_call_output", "call_id": "call1", "output": "ok"}]

        async def handler(request):
            self.assertEqual(request.url.path, "/standard/v1/responses")
            wire = json.loads(request.content)
            self.assertEqual(wire["model"], cfg.model)
            self.assertEqual(wire["reasoning"], {"effort": "xhigh"})
            self.assertEqual(wire["max_output_tokens"], 128000)
            self.assertEqual(wire["input"], history)
            self.assertEqual(wire["tools"][0]["name"], "bash")
            self.assertNotIn("reasoning_effort", wire)
            self.assertNotIn("max_tokens", wire)
            event = b'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"output_tokens":2}}}\n\n'
            return httpx.Response(200, stream=EventStream([event]))

        with self.proxy(handler, config=cfg) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": cfg.model,
                    "input": history,
                    "tools": [
                        {"type": "function", "name": "bash", "parameters": {"type": "object"}}
                    ],
                    "stream": True,
                    "reasoning": {"effort": "low"},
                    "max_tokens": 1,
                },
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("response.completed", response.text)
            self.assertNotIn("event: error", response.text)
            self.assertEqual(client.post("/v1/chat/completions", json={}).status_code, 404)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0].headers["Authorization"], "Bearer fake-test-key")

    def test_streaming_chat_keepalive_and_complete_usage(self):
        events = [
            b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\n',
            b"data: [DONE]\n\n",
        ]
        stream = EventStream(events, delay=0.015)

        async def handler(request):
            await asyncio.sleep(0.015)
            return httpx.Response(200, stream=stream)

        with self.proxy(handler) as client:
            response = client.post(
                "/v1/messages", json={"model": CLAUDE_ALIAS, "stream": True, "messages": []}
            )
            self.assertIn("event: ping", response.text)
            self.assertIn("event: message_stop", response.text)
            self.assertNotIn("event: error", response.text)
        self.assertTrue(stream.closed)
        rows = [
            json.loads(line)
            for line in (Path(self.tmp.name) / "log.jsonl").read_text().splitlines()
        ]
        self.assertEqual(rows[-1]["usage"]["prompt_tokens"], 10)
        self.assertEqual(rows[-1]["timing"], "complete_response")

    def test_responses_stream_uses_comments_not_anthropic_events(self):
        event = b'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10}}}\n\n'

        async def handler(request):
            await asyncio.sleep(0.015)
            return httpx.Response(200, stream=EventStream([event], 0.015))

        with self.proxy(handler, codex=True) as client:
            response = client.post(
                "/v1/responses", json={"model": "gpt-test", "stream": True, "input": "hi"}
            )
            self.assertIn(": keep-alive", response.text)
            self.assertIn("event: response.completed", response.text)
            self.assertNotIn("event: ping", response.text)
            self.assertNotIn("message_stop", response.text)

    def test_opencode_native_chat_preserves_tool_history(self):
        history = [
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "private prior reasoning",
                "tool_calls": [
                    {
                        "id": "call1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call1", "content": "ok"},
        ]

        async def handler(request):
            self.assertEqual(request.url.path, "/standard/v1/chat/completions")
            wire = json.loads(request.content)
            self.assertEqual(wire["messages"], history)
            self.assertEqual(wire["max_tokens"], 384000)
            self.assertEqual(wire["reasoning_effort"], "max")
            self.assertEqual(wire["thinking"], {"type": "enabled"})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": "done", "reasoning_content": "reasoning"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                },
            )

        with self.proxy(handler, opencode=True, effort="max") as client:
            for _ in range(2):
                response = client.post(
                    "/v1/chat/completions",
                    json={"model": "deepseek-v4.1-flash", "messages": history},
                    headers={"x-opencode-session": "test-session"},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    response.json()["choices"][0]["message"]["reasoning_content"], "reasoning"
                )
            for path in ("/v1/messages", "/v1/responses", "/evil/v1/chat/completions"):
                self.assertEqual(client.post(path, json={}).status_code, 404)
        self.assertEqual(
            self.sent[0].headers["Authorization"], self.sent[1].headers["Authorization"]
        )
        self.assertEqual("Bearer fake-test-key", self.sent[0].headers["Authorization"])

    def test_opencode_stream_preserves_done_and_usage(self):
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "thinking"}, "finish_reason": None}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "bash", "arguments": "{}"},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 90},
                },
            },
        ]
        events = [("data: " + json.dumps(c) + "\n\n").encode() for c in chunks] + [
            b"data: [DONE]\n\n"
        ]

        async def handler(request):
            self.assertTrue(json.loads(request.content)["stream_options"]["include_usage"])
            return httpx.Response(200, stream=EventStream(events, delay=0.01))

        with self.proxy(handler, opencode=True) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "deepseek-v4.1-flash", "messages": [], "stream": True},
            )
            payloads = [
                line[6:] for line in response.text.splitlines() if line.startswith("data: ")
            ]
            self.assertEqual(payloads[-1], "[DONE]")
            self.assertEqual([json.loads(p) for p in payloads[:-1]], chunks)
            self.assertNotIn("event: message_stop", response.text)
            self.assertNotIn("event: ping", response.text)
            self.assertIn(": keep-alive", response.text)
        rows = [
            json.loads(line)
            for line in (Path(self.tmp.name) / "log.jsonl").read_text().splitlines()
        ]
        self.assertEqual(rows[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 90)

    def test_opencode_truncated_stream_is_error(self):
        async def handler(request):
            return httpx.Response(
                200,
                stream=EventStream(
                    [b'data: {"choices":[{"delta":{"reasoning_content":"partial"}}]}\n\n']
                ),
            )

        with self.proxy(handler, opencode=True) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "deepseek-v4.1-flash", "messages": [], "stream": True},
            )
            self.assertIn("event: error", response.text)
            self.assertNotIn("[DONE]", response.text)
            self.assertEqual(client.get("/healthz").json()["failed"], 1)

    def test_truncated_stream_is_not_success(self):
        async def handler(request):
            return httpx.Response(
                200,
                stream=EventStream([b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n']),
            )

        with self.proxy(handler) as client:
            response = client.post(
                "/v1/messages", json={"model": CLAUDE_ALIAS, "stream": True, "messages": []}
            )
            self.assertIn("event: error", response.text)
            self.assertNotIn("message_stop", response.text)
            self.assertEqual(client.get("/healthz").json()["failed"], 1)

    def test_default_reasoning_omitted_and_deadline_cancels_upstream(self):
        cancelled = []

        async def handler(request):
            wire = json.loads(request.content)
            self.assertNotIn("reasoning", wire)
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.append(True)

        with self.proxy(handler, codex=True, deadline=0.05) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-test",
                    "input": "hi",
                    "stream": True,
                    "reasoning": {"effort": "high"},
                },
            )
            self.assertIn("event: error", response.text)
        self.assertEqual(cancelled, [True])

    def test_hy4_high_preserves_stream_and_tool_reasoning(self):
        cfg = RunConfig("hy4", "opencode", "1.19.5", 960000, 128000, "high")
        cfg.validate()
        history = [
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "test reasoning",
                "tool_calls": [
                    {
                        "id": "call1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call1", "content": "ok"},
        ]
        event = b'data: {"choices":[{"delta":{"reasoning_content":"continued"},"finish_reason":null}]}\n\ndata: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'

        async def handler(request):
            wire = json.loads(request.content)
            self.assertEqual(wire["reasoning_effort"], "high")
            self.assertEqual(wire["max_tokens"], 128000)
            self.assertEqual(wire["messages"], history)
            self.assertNotIn("thinking", wire)
            return httpx.Response(200, stream=EventStream([event]))

        with self.proxy(handler, config=cfg) as client:
            for _ in range(2):
                response = client.post(
                    "/v1/chat/completions",
                    json={"model": "hy4", "messages": history, "stream": True},
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn('"reasoning_content":"continued"', response.text)
                self.assertIn("[DONE]", response.text)
        self.assertEqual(len(self.sent), 2)

    def test_argon_stream_gateway_fields_and_tool_metadata_preserved(self):
        cfg = RunConfig("gemini-4-argon", "opencode", "1.19.5", 1048576, 65536, "high")
        cfg.validate()
        calls = [
            {"id": "c1", "type": "function", "function": {"name": "add_numbers", "arguments": "{}"}}
        ]
        history = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": calls,
                "provider_specific_fields": {"thought_signatures": ["test-signature"]},
            },
            {"role": "tool", "tool_call_id": "c1", "content": "5"},
        ]
        chunks = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": calls,
                            "provider_specific_fields": {"thought_signatures": ["test-signature"]},
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ]
        events = [("data: " + json.dumps(c) + "\n\n").encode() for c in chunks] + [
            b"data: [DONE]\n\n"
        ]

        async def handler(request):
            wire = json.loads(request.content)
            self.assertEqual(wire["model"], "gemini-4-argon")
            self.assertEqual(wire["max_completion_tokens"], 65536)
            self.assertEqual(
                wire["extra_body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"], "high"
            )
            self.assertNotIn("reasoning_effort", wire)
            self.assertNotIn("max_tokens", wire)
            self.assertEqual(wire["messages"], history)
            return httpx.Response(200, stream=EventStream(events))

        with self.proxy(handler, config=cfg) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": cfg.model, "messages": history, "stream": True},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn('"thought_signatures": ["test-signature"]', response.text)
            self.assertIn("[DONE]", response.text)
            self.assertEqual(client.get("/healthz").json()["failed"], 0)

    def test_key_reload_changes_next_request_not_inflight_retry(self):
        path = Path(self.tmp.name) / "rotating.env"
        path.write_text("ALGOENG_API_KEY=first-test-key\n")
        keys = KeyStore(path)

        async def handler(request):
            if len(self.sent) == 1:
                stamp = path.stat().st_mtime_ns
                path.write_text("ALGOENG_API_KEY=second-test-key\n")
                os.utime(path, ns=(stamp + 2000000000, stamp + 2000000000))
                return httpx.Response(429, text="rate limit")
            return httpx.Response(
                200,
                stream=EventStream(
                    [
                        b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                ),
            )

        with self.proxy(handler, opencode=True, keys=keys) as client:
            for _ in range(2):
                response = client.post(
                    "/v1/chat/completions",
                    json={"model": "deepseek-v4.1-flash", "messages": [], "stream": True},
                )
                self.assertIn("[DONE]", response.text)
        expected_keys = ["first-test-key", "first-test-key", "second-test-key"]
        self.assertEqual(
            [r.headers["Authorization"] for r in self.sent],
            ["Bearer " + key for key in expected_keys],
        )
        log = (Path(self.tmp.name) / "log.jsonl").read_text()
        rows = [json.loads(line) for line in log.splitlines()]
        self.assertEqual([r["ctid"] for r in rows], ["a" * 32] * 3)
        self.assertNotIn("first-test-key", log)
        self.assertNotIn("second-test-key", log)

    def test_failed_stream_retains_trial_id(self):
        async def handler(request):
            return httpx.Response(
                200,
                stream=EventStream([b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n']),
            )

        with self.proxy(handler, opencode=True) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "deepseek-v4.1-flash", "messages": [], "stream": True},
            )
            self.assertIn("event: error", response.text)
        row = json.loads((Path(self.tmp.name) / "log.jsonl").read_text().splitlines()[-1])
        self.assertTrue(row["failed"])
        self.assertEqual(row["ctid"], "a" * 32)


if __name__ == "__main__":
    unittest.main()
