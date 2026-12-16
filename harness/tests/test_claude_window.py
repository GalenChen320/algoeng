"""Optional native-CLI check using a loopback-only fake Anthropic server."""

import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from algoeng_harness.agent import OfflineClaudeCode
from algoeng_harness.anthropic_bridge import StreamTranslator
from algoeng_harness.run_config import CACHE_TRIAL_HEADER, RunConfig
from harbor.cli.jobs import parse_kwargs


@unittest.skipUnless(os.environ.get("ALGOENG_TEST_CLAUDE_BINARY"), "native binary test is opt-in")
class NativeClaudeWindowTests(unittest.TestCase):
    def test_configured_window_and_actual_request_cap(self):
        requests = []
        config = RunConfig("claude-opus-5-5", "claude-code", "2.1.312", 500000, 48000, "default")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(
                    self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}"
                )
                if self.path.startswith("/v1/messages") and "count_tokens" not in self.path:
                    requests.append((body, self.headers.get(CACHE_TRIAL_HEADER)))
                    tr = StreamTranslator(config.client_model, 100)
                    data = b"".join(
                        [
                            *tr.feed(
                                {
                                    "choices": [
                                        {"delta": {"content": "ok"}, "finish_reason": "stop"}
                                    ],
                                    "usage": {"prompt_tokens": 100, "completion_tokens": 1},
                                }
                            ),
                            *tr.finish(),
                        ]
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                else:
                    data = b'{"input_tokens":100}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as root:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                args = config.agent_args(f"http://127.0.0.1:{server.server_port}")
                native_env = dict(
                    args[i + 1].split("=", 1) for i, v in enumerate(args) if v == "--ae"
                )
                kwargs = parse_kwargs([args[i + 1] for i, v in enumerate(args) if v == "--ak"])
                agent = OfflineClaudeCode(
                    logs_dir=Path(root) / "trial-a/agent",
                    model_name=config.client_model,
                    extra_env=native_env,
                    **kwargs,
                )
                env = {
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": root,
                    "CLAUDE_CONFIG_DIR": str(Path(root) / "config"),
                    "TMPDIR": root,
                    "NO_PROXY": "127.0.0.1,localhost",
                    **agent._extra_env,
                }
                result = subprocess.run(
                    [
                        os.environ["ALGOENG_TEST_CLAUDE_BINARY"],
                        "-p",
                        "Reply ok.",
                        "--model",
                        config.client_model,
                        "--output-format",
                        "json",
                        "--tools",
                        "",
                        "--setting-sources",
                        "",
                    ],
                    env=env,
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                self.assertEqual(result.returncode, 0, result.stderr[:500] + result.stdout[-500:])
                self.assertTrue(requests, "CLI made no Messages request")
                self.assertEqual({header for _, header in requests}, {agent.cache_trial_id})
                self.assertTrue(all(r["model"] == config.client_model for r, _ in requests))
                self.assertTrue(all(r["max_tokens"] == 48000 for r, _ in requests))
                record = json.loads(result.stdout)
                self.assertEqual(record["modelUsage"][config.client_model]["contextWindow"], 500000)
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
