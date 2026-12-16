"""Opt-in real OpenCode CLI test against a loopback-only fake Chat Completions API."""

import json
import os
import shlex
import signal
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from algoeng_harness.agent import OfflineOpenCode, verify_binary
from algoeng_harness.run_config import CACHE_TRIAL_HEADER, RunConfig
from harbor.cli.jobs import parse_kwargs


@unittest.skipUnless(os.environ.get("ALGOENG_TEST_OPENCODE_BINARY"), "native binary test is opt-in")
class NativeOpenCodeWindowTests(unittest.TestCase):
    def test_real_request_output_limit_and_resolved_model(self):
        self.check_model(
            RunConfig("deepseek-v4.1-flash", "opencode", "1.19.5", 1000000, 384000, "max")
        )

    def test_grok_request_output_limit_and_resolved_model(self):
        self.check_model(RunConfig("grok-4.7", "opencode", "1.19.5", 500000, 499999, "xhigh"))

    def test_minimax_request_output_limit_and_resolved_model(self):
        self.check_model(
            RunConfig("minimax-m3.1-flash", "opencode", "1.19.5", 1000000, 524288, "max")
        )

    def test_grok_native_tool_and_reasoning_history(self):
        self.check_model(
            RunConfig("grok-4.7", "opencode", "1.19.5", 500000, 499999, "xhigh"), use_tool=True
        )

    def test_minimax_native_tool_and_reasoning_history(self):
        self.check_model(
            RunConfig("minimax-m3.1-flash", "opencode", "1.19.5", 1000000, 524288, "max"),
            use_tool=True,
        )

    def check_model(self, cfg, use_tool=False):
        requests = []
        driver_processes = []
        argv_samples = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                requests.append((body, self.headers.get(CACHE_TRIAL_HEADER)))
                if driver_processes:
                    pid = driver_processes[-1].pid
                    child_path = Path(f"/proc/{pid}/task/{pid}/children")
                    children = child_path.read_text().split() if child_path.exists() else []
                    for current in [str(pid), *children]:
                        path = Path(f"/proc/{current}/cmdline")
                        try:
                            argv_samples.append(path.read_bytes())
                        except FileNotFoundError:
                            pass
                chunks = [
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": cfg.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "ok"},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": cfg.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 1,
                            "total_tokens": 101,
                        },
                    },
                ]
                if use_tool and body.get("tools"):
                    after_tool = any(m.get("role") == "tool" for m in body.get("messages", []))
                    chunks[0]["choices"][0]["delta"] = {
                        "role": "assistant",
                        "reasoning_content": "Inspect the fixture.",
                    }
                    chunks[1]["choices"][0].update(
                        delta={"content": "ok"}
                        if after_tool
                        else {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_fixture",
                                    "type": "function",
                                    "function": {
                                        "name": "read",
                                        "arguments": json.dumps(
                                            {"filePath": str(project / "input.txt")}
                                        ),
                                    },
                                }
                            ]
                        },
                        finish_reason="stop" if after_tool else "tool_calls",
                    )
                if body.get("stream"):
                    data = (
                        b"".join(
                            ("data: " + json.dumps(chunk) + "\n\n").encode() for chunk in chunks
                        )
                        + b"data: [DONE]\n\n"
                    )
                    mime = "text/event-stream"
                else:
                    data = json.dumps(
                        {
                            "id": "chatcmpl-test",
                            "object": "chat.completion",
                            "created": 0,
                            "model": cfg.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "ok"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 100,
                                "completion_tokens": 1,
                                "total_tokens": 101,
                            },
                        }
                    ).encode()
                    mime = "application/json"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary).resolve()
            project = root / "project"
            project.mkdir()
            (project / "input.txt").write_text("snapshot regression fixture\n")
            self.assertFalse((project / ".git").exists())
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                args = cfg.agent_args(f"http://127.0.0.1:{server.server_port}")
                kwargs = parse_kwargs([args[i + 1] for i, a in enumerate(args) if a == "--ak"])
                config_path = root / ".config/opencode/opencode.json"
                config_path.parent.mkdir(parents=True)
                env = dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--ae")
                env.update(
                    {
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": str(root),
                        "XDG_CONFIG_HOME": str(root / ".config"),
                        "XDG_CACHE_HOME": str(root / "cache"),
                        "XDG_DATA_HOME": str(root / "data"),
                        "XDG_STATE_HOME": str(root / "state"),
                        "TMPDIR": str(root),
                        "NO_PROXY": "127.0.0.1,localhost",
                        "OPENCODE_FAKE_VCS": "git",
                    }
                )
                binary = os.environ["ALGOENG_TEST_OPENCODE_BINARY"]
                verify_binary(binary, cfg.version, "opencode")
                bindings = []
                for trial in ("trial-a", "trial-b", "trial-a"):
                    agent = OfflineOpenCode(
                        logs_dir=root / trial / "agent",
                        extra_env=env,
                        model_name=args[args.index("-m") + 1],
                        skip_model_parsing=True,
                        **kwargs,
                    )
                    parts = shlex.split(agent._build_register_config_command())
                    config = json.loads(parts[parts.index("echo") + 1])
                    self.assertIs(config["snapshot"], False)
                    config_path.write_text(json.dumps(config))
                    requests.clear()
                    argv_samples.clear()
                    prompt = (
                        "Read input.txt, then reply ok."
                        if use_tool
                        else "Reply ok; do not use tools."
                    )
                    instruction = agent.render_instruction(
                        prompt
                        + "\nFiles: solve.sage.py pcmax_driver bpf_highs.py\nPreserve 'quotes', $variables and 中文."
                    )
                    prompt_file = root / f"input-{len(bindings)}.txt"
                    prompt_file.write_bytes(instruction.encode())
                    prompt_file.chmod(0o400)
                    raw_command = (
                        f"{shlex.quote(binary)} run --model {shlex.quote(config['model'])} --format=json"
                        f" -- {shlex.quote(instruction)} 2>&1 </dev/null | tee {shlex.quote(str(root / 'output.txt'))}"
                    )
                    command = "set -o pipefail; " + agent._stdin_command(raw_command, prompt_file)
                    process = subprocess.Popen(
                        ["bash", "-c", command],
                        env=env,
                        cwd=project,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=True,
                    )
                    driver_processes.append(process)
                    try:
                        stdout, stderr = process.communicate(timeout=90)
                    finally:
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.communicate()
                    result = subprocess.CompletedProcess([], process.returncode, stdout, stderr)
                    self.assertEqual(result.returncode, 0, (result.stderr + result.stdout)[-1500:])
                    self.assertTrue(argv_samples, "missing process argument observations")
                    for pattern in (b"solve.sage.py", b"pcmax_driver", b"bpf_highs.py"):
                        self.assertFalse(any(pattern in argv for argv in argv_samples))
                    self.assertTrue(any(b"opencode" in argv for argv in argv_samples))
                    self.assertTrue(
                        any(
                            message.get("role") == "user" and message.get("content") == instruction
                            for body, _ in requests
                            for message in body.get("messages", [])
                        ),
                        "the exact instruction must reach the model via stdin",
                    )
                    self.assertNotIn("EPIPE", result.stderr + result.stdout)
                    events = [
                        json.loads(line)
                        for line in result.stdout.splitlines()
                        if line.startswith("{")
                    ]
                    self.assertEqual(events[-1]["type"], "step_finish")
                    self.assertEqual(events[-1]["part"]["reason"], "stop")
                    self.assertTrue(requests, "OpenCode exited without calling the configured API")
                    self.assertEqual({header for _, header in requests}, {agent.cache_trial_id})
                    bindings.append(requests[0][1])
                    bodies = [body for body, _ in requests]
                    self.assertTrue(all(r["model"] == cfg.model for r in bodies))
                    model_requests = [r for r in bodies if r.get("tools")]
                    self.assertTrue(model_requests, "missing main agent request")
                    self.assertTrue(
                        all(r.get("max_tokens") == cfg.max_output_tokens for r in model_requests),
                        [
                            (r.get("max_tokens"), r.get("max_completion_tokens"))
                            for r in model_requests
                        ],
                    )
                    if use_tool:
                        self.assertTrue(
                            any(
                                e["type"] == "tool_use"
                                and e["part"]["tool"] == "read"
                                and e["part"]["state"]["status"] == "completed"
                                for e in events
                            )
                        )
                        followups = [
                            body
                            for body in model_requests
                            if any(m.get("role") == "tool" for m in body["messages"])
                        ]
                        self.assertTrue(followups)
                        self.assertTrue(
                            any(
                                m.get("reasoning_content") == "Inspect the fixture."
                                for m in followups[-1]["messages"]
                            )
                        )
                        self.assertTrue(all(body.get("stream") is True for body in model_requests))
                self.assertEqual(bindings[0], bindings[2])
                self.assertNotEqual(bindings[0], bindings[1])
                models = subprocess.run(
                    [binary, "models", "algoeng", "--verbose"],
                    env=env,
                    cwd=project,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(models.returncode, 0, models.stderr[-1000:])
                start = models.stdout.index("{")
                resolved, _ = json.JSONDecoder().raw_decode(models.stdout[start:])
                self.assertEqual(resolved["limit"]["context"], cfg.context_window)
                self.assertEqual(resolved["limit"]["output"], cfg.max_output_tokens)
                print(
                    f"OpenCode native check: {cfg.model}; context={cfg.context_window}, output={cfg.max_output_tokens}; actual request budget matches"
                )
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
