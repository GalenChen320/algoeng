import asyncio
import json
import shlex
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from algoeng_harness.agent import (
    CLAUDE_WINDOW_FEATURES,
    OfflineClaudeCode,
    OfflineCodex,
    OfflineOpenCode,
    find_binary,
    verify_binary,
    verify_claude_window_support,
)
from algoeng_harness.run_config import CACHE_TRIAL_HEADER, RunConfig
from harbor.cli.jobs import parse_kwargs


class OfflineAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def binary(self, relative, output):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nprintf '%s\\n' '" + output + "'\n")
        path.chmod(0o700)
        return path

    def test_exact_cache_selection(self):
        wanted = self.binary("1.2.3/claude", "1.2.3 (Claude Code)")
        self.binary("9.9.9/claude", "9.9.9 (Claude Code)")
        with patch.dict("os.environ", {"ALGOENG_AGENT_DIR": str(self.root)}, clear=True):
            self.assertEqual(Path(find_binary("1.2.3")), wanted.resolve())
            with self.assertRaises(RuntimeError):
                find_binary("1.2.4")
            with self.assertRaises(ValueError):
                find_binary("latest")

    def test_explicit_binary_version_mismatch(self):
        binary = self.binary("claude", "1.2.3 (Claude Code)")
        with self.assertRaises(RuntimeError):
            verify_binary(binary, "1.2.4", "claude-code")
        codex = self.binary("codex", "codex-cli 0.118.0")
        self.assertEqual(verify_binary(codex, "0.118.0", "codex"), "0.118.0")

    def test_window_feature_guard(self):
        path = self.root / "features"
        path.write_text(" ".join(CLAUDE_WINDOW_FEATURES))
        self.assertEqual(verify_claude_window_support(path), CLAUDE_WINDOW_FEATURES)
        path.write_text("CLAUDE_CODE_MAX_OUTPUT_TOKENS")
        with self.assertRaises(RuntimeError):
            verify_claude_window_support(path)

    def test_generated_options_are_accepted_by_real_harbor_cli(self):
        from harbor.cli.main import app
        from typer.main import get_command

        command = get_command(app).commands["run"]
        cfg = RunConfig("deepseek-v4.1-flash", "opencode", "1.19.5", 1000000, 384000, "max")
        args = cfg.agent_args("http://localhost:8800")
        with command.make_context("run", args) as ctx:
            self.assertTrue(ctx.params["skip_model_parsing"])

    def test_harbor_parses_options_for_both_agents(self):
        for cls, model in ((OfflineClaudeCode, "claude-opus-5-5"), (OfflineCodex, "gpt-test")):
            cfg = RunConfig(
                model,
                "codex" if cls is OfflineCodex else "claude-code",
                "2.1.312",
                200000,
                64000,
                "default",
            )
            args = cfg.agent_args("http://localhost:8800")
            kwargs = parse_kwargs([args[i + 1] for i, value in enumerate(args) if value == "--ak"])
            agent = cls(logs_dir=self.root, model_name=cfg.client_model, **kwargs)
            self.assertEqual(agent._version, "2.1.312")
            self.assertIsNone(agent.options.reasoning_effort)
            if cls is OfflineCodex:
                native = agent._build_effective_config("http://localhost:8800/v1")
                self.assertEqual(native["model_context_window"], 200000)
                self.assertEqual(native["model_auto_compact_token_limit"], 136000)
            with self.assertRaises(ValueError):
                cls(logs_dir=self.root, model_name=cfg.client_model)

    def test_opencode_cache_and_native_command(self):
        binary = self.binary("1.2.15/opencode", "1.2.15")
        with patch.dict("os.environ", {"ALGOENG_OPENCODE_DIR": str(self.root)}, clear=True):
            self.assertEqual(find_binary("1.2.15", "opencode"), str(binary.resolve()))
            with self.assertRaises(RuntimeError):
                find_binary("1.2.16", "opencode")
        agent = OfflineOpenCode(
            logs_dir=self.root,
            model_name="algoeng/deepseek-v4.1-flash",
            version="1.2.15",
            skip_model_parsing=True,
        )
        instruction = agent.render_instruction("Reply ok")
        command = (
            "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; opencode --model=algoeng/deepseek-v4.1-flash run --format=json"
            f" -- {shlex.quote(instruction)} 2>&1 </dev/null | stdbuf -oL tee /logs/agent/opencode.txt"
        )
        agent._upload_agent_owned_file = AsyncMock()
        agent.exec_as_root = AsyncMock()
        environment = SimpleNamespace(
            exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="oom_kill 0\n"))
        )
        with patch(
            "harbor.agents.installed.base.BaseInstalledAgent.exec_as_agent", new_callable=AsyncMock
        ) as execute:
            execute.return_value = SimpleNamespace(return_code=0)
            asyncio.run(agent.exec_as_agent(environment, command))
        actual = execute.call_args.args[1]
        self.assertIn("/installed-agent/opencode --model=", actual)
        self.assertNotIn("nvm", actual)
        self.assertNotIn("npm", actual)
        self.assertNotIn("node", actual)
        self.assertIn("/installed-agent/opencode", agent.get_version_command())
        with self.assertRaises(RuntimeError):
            asyncio.run(agent.acp_install(SimpleNamespace()))

    def test_opencode_harbor_config(self):
        import json
        import shlex

        cfg = RunConfig("deepseek-v4.1-flash", "opencode", "1.2.15", 1000000, 384000, "max")
        args = cfg.agent_args("http://localhost:8800")
        kwargs = parse_kwargs([args[i + 1] for i, v in enumerate(args) if v == "--ak"])
        agent = OfflineOpenCode(
            logs_dir=self.root,
            model_name=args[args.index("-m") + 1],
            skip_model_parsing=True,
            **kwargs,
        )
        self.assertEqual(agent._execution_model_name(), "algoeng/deepseek-v4.1-flash")
        self.assertIsNone(agent.options.reasoning_effort)
        command = agent._build_register_config_command()
        parts = shlex.split(command)
        native = json.loads(parts[parts.index("echo") + 1])
        self.assertIs(native["snapshot"], False)
        self.assertEqual(
            native["provider"]["algoeng"]["models"][cfg.model]["limit"]["output"], 384000
        )
        self.assertEqual(
            native["provider"]["algoeng"]["options"]["baseURL"], "http://localhost:8800/v1"
        )

    def test_trial_cache_binding_is_stable_and_private_to_each_agent(self):
        for cls, model, harness in (
            (OfflineOpenCode, "deepseek-v4.1-flash", "opencode"),
            (OfflineCodex, "gpt-test", "codex"),
            (OfflineClaudeCode, "claude-opus-5-5", "claude-code"),
        ):
            with self.subTest(harness=harness):
                cfg = RunConfig(model, harness, "1.19.5", 200000, 64000, "default")
                args = cfg.agent_args("http://localhost:8800")
                kwargs = parse_kwargs(
                    [args[i + 1] for i, value in enumerate(args) if value == "--ak"]
                )
                extra_env = dict(
                    args[i + 1].split("=", 1) for i, value in enumerate(args) if value == "--ae"
                )
                existing = {"X-Keep": "kept", "X-AlgoEng-Trial-Id": "stale"}
                if harness == "opencode":
                    kwargs["opencode_config"]["provider"]["algoeng"]["options"]["headers"] = (
                        existing
                    )
                elif harness == "codex":
                    kwargs["config"]["model_providers"]["algoeng"]["http_headers"] = existing
                else:
                    extra_env["ANTHROPIC_CUSTOM_HEADERS"] = (
                        "X-Keep: kept\nX-AlgoEng-Trial-Id: stale"
                    )
                original = deepcopy((kwargs, extra_env))
                agents = [
                    cls(
                        logs_dir=self.root / path,
                        model_name=args[args.index("-m") + 1],
                        skip_model_parsing=True,
                        extra_env=extra_env,
                        **kwargs,
                    )
                    for path in (
                        "job-a/trial-a/agent",
                        "job-a/trial-b/agent",
                        "job-b/trial-a/agent",
                        "job-a/trial-a/agent",
                    )
                ]
                self.assertEqual(len({agent.cache_trial_id for agent in agents}), 3)
                self.assertEqual(agents[0].cache_trial_id, agents[-1].cache_trial_id)
                for agent in agents:
                    self.assertRegex(agent.cache_trial_id, r"^[0-9a-f]{32}$")
                    if harness == "opencode":
                        parts = shlex.split(agent._build_register_config_command())
                        native = json.loads(parts[parts.index("echo") + 1])
                        headers = native["provider"]["algoeng"]["options"]["headers"]
                        self.assertEqual(
                            native["provider"]["algoeng"]["models"][model]["limit"]["output"], 64000
                        )
                    elif harness == "codex":
                        native = agent._build_effective_config("http://localhost:8800/v1")
                        headers = native["model_providers"]["algoeng"]["http_headers"]
                        self.assertEqual(native["model_context_window"], 200000)
                    else:
                        headers = dict(
                            line.split(": ", 1)
                            for line in agent._extra_env["ANTHROPIC_CUSTOM_HEADERS"].splitlines()
                        )
                    self.assertEqual(
                        headers, {"X-Keep": "kept", CACHE_TRIAL_HEADER: agent.cache_trial_id}
                    )
                self.assertEqual((kwargs, extra_env), original)

    def test_file_stdin_for_opencode_and_codex_resume(self):
        prompt = (
            "Use solve.sage.py, pcmax_driver, and bpf_highs.py.\n'quotes' $(not-executed) 中文\n"
        )
        for cls in (OfflineOpenCode, OfflineCodex):
            for resume in (False, True):
                with self.subTest(cls=cls.__name__, resume=resume):
                    agent = cls(
                        logs_dir=self.root,
                        model_name="algoeng/test",
                        version="1.19.5",
                        skip_model_parsing=True,
                    )
                    instruction = agent.render_instruction(prompt)
                    prefix = (
                        (
                            "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; opencode --model=algoeng/test run --format=json "
                            + ("--continue " if resume else "")
                        )
                        if cls is OfflineOpenCode
                        else (
                            "if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; CODEX_API_KEY= codex exec "
                            + ("resume --last " if resume else "")
                            + "--model test --json "
                        )
                    )
                    command = (
                        prefix
                        + "--thinking -- "
                        + shlex.quote(instruction)
                        + " 2>&1 </dev/null | tee /logs/agent/output.txt"
                    )
                    seen = []

                    async def upload(environment, local, remote):
                        seen.append((local.read_bytes(), local.stat().st_mode & 0o777, remote))

                    agent._upload_agent_owned_file = AsyncMock(side_effect=upload)
                    agent.exec_as_root = AsyncMock()
                    environment = SimpleNamespace(
                        exec=AsyncMock(
                            return_value=SimpleNamespace(return_code=0, stdout="oom_kill 0\n")
                        )
                    )
                    with patch(
                        "harbor.agents.installed.base.BaseInstalledAgent.exec_as_agent",
                        new_callable=AsyncMock,
                    ) as execute:
                        execute.return_value = SimpleNamespace(return_code=0)
                        asyncio.run(
                            agent.exec_as_agent(
                                environment, command, env={"TEST": "kept"}, timeout_sec=100
                            )
                        )
                    actual = execute.call_args.args[1]
                    self.assertEqual(seen[0][0], instruction.encode())
                    self.assertEqual(seen[0][1], 0o600)
                    for word in (
                        "solve.sage.py",
                        "pcmax_driver",
                        "bpf_highs.py",
                        "$(not-executed)",
                    ):
                        self.assertNotIn(word, actual)
                    self.assertIn("<" + seen[0][2], actual)
                    self.assertNotIn("</dev/null", actual)
                    self.assertIn(" -- - 2>&1 " if cls is OfflineCodex else " -- 2>&1 ", actual)
                    self.assertEqual(execute.call_args.kwargs["env"], {"TEST": "kept"})
                    self.assertEqual(execute.call_args.kwargs["timeout_sec"], 100)
                    self.assertTrue(
                        any(
                            "chmod 0400 " in call.kwargs["command"]
                            for call in agent.exec_as_root.call_args_list
                        )
                    )
                    self.assertEqual(
                        agent.exec_as_root.call_args.kwargs["command"], "rm -f " + seen[0][2]
                    )
                    self.assertFalse(list(self.root.glob(".prompt-*")))
                    diagnostic = json.loads((self.root / "agent-exit.json").read_text())
                    self.assertEqual(diagnostic["exit_code"], 0)
                    self.assertEqual(diagnostic["oom_kill_delta"], 0)

    def test_unknown_launch_shape_fails_closed_before_upload(self):
        agent = OfflineOpenCode(
            logs_dir=self.root, model_name="algoeng/test", version="1.19.5", skip_model_parsing=True
        )
        agent.render_instruction("secret task marker")
        agent._upload_agent_owned_file = AsyncMock()
        command = "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; opencode --model=algoeng/test run --format=json changed-format"
        with self.assertRaisesRegex(RuntimeError, "format changed"):
            asyncio.run(agent.exec_as_agent(SimpleNamespace(), command))
        agent._upload_agent_owned_file.assert_not_called()

    def test_real_harbor_opencode_run_reaches_file_stdin(self):
        from harbor.models.agent.context import AgentContext

        cfg = RunConfig("deepseek-v4.1-flash", "opencode", "1.19.5", 1000000, 384000, "max")
        args = cfg.agent_args("http://localhost:8800")
        kwargs = parse_kwargs([args[i + 1] for i, a in enumerate(args) if a == "--ak"])
        env = dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--ae")
        agent = OfflineOpenCode(
            logs_dir=self.root,
            model_name="algoeng/deepseek-v4.1-flash",
            extra_env=env,
            skip_model_parsing=True,
            **kwargs,
        )
        agent._upload_agent_owned_file = AsyncMock()
        agent.exec_as_root = AsyncMock()
        environment = SimpleNamespace(
            exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="oom_kill 0\n"))
        )
        with patch(
            "harbor.agents.installed.base.BaseInstalledAgent.exec_as_agent", new_callable=AsyncMock
        ) as execute:
            execute.return_value = SimpleNamespace(return_code=0)
            asyncio.run(agent.run("The baseline is solve.sage.py", environment, AgentContext()))
        launch = execute.call_args.args[1]
        self.assertNotIn("solve.sage.py", launch)
        self.assertIn("/installed-agent/input-", launch)
        self.assertEqual(agent._instruction, agent._run_instruction)
        agent._upload_agent_owned_file.assert_awaited_once()

    def test_signal_and_oom_diagnostics_preserve_original_failure(self):
        from harbor.agents.installed.base import NonZeroAgentExitCodeError

        for code, kills in ((137, 0), (137, 1), (143, 0)):
            with self.subTest(code=code, kills=kills):
                agent = OfflineOpenCode(
                    logs_dir=self.root,
                    model_name="algoeng/test",
                    version="1.19.5",
                    skip_model_parsing=True,
                )
                instruction = agent.render_instruction("do work")
                command = (
                    "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; opencode --model=algoeng/test run "
                    f"-- {shlex.quote(instruction)} 2>&1 </dev/null | tee /logs/agent/output.txt"
                )
                agent._upload_agent_owned_file = AsyncMock()
                agent.exec_as_root = AsyncMock()
                environment = SimpleNamespace(
                    exec=AsyncMock(
                        side_effect=[
                            SimpleNamespace(return_code=0, stdout="oom_kill 2\n"),
                            SimpleNamespace(return_code=0, stdout=f"oom_kill {2 + kills}\n"),
                        ]
                    )
                )
                error = NonZeroAgentExitCodeError(f"Command failed (exit {code}): native launch")
                with patch(
                    "harbor.agents.installed.base.BaseInstalledAgent.exec_as_agent",
                    new_callable=AsyncMock,
                ) as execute:
                    execute.side_effect = error
                    with self.assertRaises(NonZeroAgentExitCodeError) as raised:
                        asyncio.run(agent.exec_as_agent(environment, command))
                self.assertIs(raised.exception, error)
                diagnostic = json.loads((self.root / "agent-exit.json").read_text())
                self.assertEqual(diagnostic["exit_code"], code)
                self.assertEqual(diagnostic["oom_kill_delta"], kills)
                self.assertIn("unknown", diagnostic["oom_victim"])
                self.assertTrue(agent.exec_as_root.call_args.kwargs["command"].startswith("rm -f "))

    def test_prompt_snapshot_is_not_changed_during_await(self):
        agent = OfflineOpenCode(
            logs_dir=self.root, model_name="algoeng/test", version="1.19.5", skip_model_parsing=True
        )
        instruction = agent.render_instruction("first instruction")
        command = (
            "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; opencode --model=algoeng/test run "
            f"-- {shlex.quote(instruction)} 2>&1 </dev/null | tee /logs/agent/output.txt"
        )
        uploaded = []

        async def sample(environment):
            agent.render_instruction("second instruction")
            return {"available": True, "oom_kill": 0}

        async def upload(environment, local, remote):
            uploaded.append(local.read_text())

        agent._memory_events = AsyncMock(side_effect=sample)
        agent._upload_agent_owned_file = AsyncMock(side_effect=upload)
        agent.exec_as_root = AsyncMock()
        with patch(
            "harbor.agents.installed.base.BaseInstalledAgent.exec_as_agent", new_callable=AsyncMock
        ) as execute:
            execute.return_value = SimpleNamespace(return_code=0)
            asyncio.run(agent.exec_as_agent(SimpleNamespace(), command))
        self.assertEqual(uploaded, [instruction])

    def test_changed_prefix_cannot_fall_back_to_prompt_argv(self):
        for cls, launch in (
            (OfflineOpenCode, "/installed-agent/opencode --model=algoeng/test run "),
            (OfflineCodex, "/installed-agent/codex exec "),
        ):
            agent = cls(
                logs_dir=self.root,
                model_name="algoeng/test",
                version="1.19.5",
                skip_model_parsing=True,
            )
            instruction = agent.render_instruction("do not expose this prompt")
            command = (
                launch
                + "-- "
                + shlex.quote(instruction)
                + " 2>&1 </dev/null | tee /logs/agent/output.txt"
            )
            with patch(
                "harbor.agents.installed.base.BaseInstalledAgent.exec_as_agent",
                new_callable=AsyncMock,
            ) as execute:
                with self.assertRaisesRegex(RuntimeError, "prefix"):
                    asyncio.run(agent.exec_as_agent(SimpleNamespace(), command))
                execute.assert_not_called()

    def test_cancellation_during_cleanup_does_not_replace_signal_error(self):
        from harbor.agents.installed.base import NonZeroAgentExitCodeError

        for failure in (
            None,
            NonZeroAgentExitCodeError("Command failed (exit 137): test"),
            asyncio.CancelledError(),
        ):
            agent = OfflineOpenCode(
                logs_dir=self.root,
                model_name="algoeng/test",
                version="1.19.5",
                skip_model_parsing=True,
            )
            instruction = agent.render_instruction("task")
            command = (
                "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; opencode --model=algoeng/test run "
                f"-- {shlex.quote(instruction)} 2>&1 </dev/null | tee /logs/agent/output.txt"
            )
            agent._upload_agent_owned_file = AsyncMock()
            agent.exec_as_root = AsyncMock()

            async def run_test():
                sampling = asyncio.Event()
                finish = asyncio.Event()
                calls = 0

                async def memory(environment):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        sampling.set()
                        await finish.wait()
                    return {"available": True, "oom_kill": 0}

                agent._memory_events = AsyncMock(side_effect=memory)
                with patch(
                    "harbor.agents.installed.base.BaseInstalledAgent.exec_as_agent",
                    new_callable=AsyncMock,
                ) as execute:
                    execute.side_effect = failure
                    execute.return_value = SimpleNamespace(return_code=0)
                    task = asyncio.create_task(agent.exec_as_agent(SimpleNamespace(), command))
                    await sampling.wait()
                    task.cancel()
                    await asyncio.sleep(0)
                    task.cancel()
                    finish.set()
                    with self.assertRaises(
                        type(failure) if failure is not None else asyncio.CancelledError
                    ) as raised:
                        await task
                    if failure is not None:
                        self.assertIs(raised.exception, failure)
                self.assertTrue(agent.exec_as_root.call_args.kwargs["command"].startswith("rm -f "))

            asyncio.run(run_test())

    def test_install_verifies_remote_binary(self):
        for cls, version_output in (
            (OfflineClaudeCode, "1.2.3 (Claude Code)"),
            (OfflineCodex, "codex-cli 1.2.3"),
            (OfflineOpenCode, "1.2.3"),
        ):
            agent = cls(logs_dir=self.root, model_name="test", version="1.2.3")
            agent.exec_as_root = AsyncMock()
            agent._upload_agent_owned_file = AsyncMock()
            agent.exec_as_agent = AsyncMock(
                return_value=SimpleNamespace(return_code=0, stdout=version_output, stderr="")
            )
            with patch("algoeng_harness.agent.find_binary", return_value=str(self.root / "fake")):
                asyncio.run(agent.install(SimpleNamespace()))
            self.assertEqual(agent._upload_agent_owned_file.await_count, 1)
            command = agent.exec_as_agent.call_args.kwargs["command"]
            self.assertIn("/installed-agent/", command)
            self.assertIn("--version", command)
            agent.exec_as_agent = AsyncMock(
                return_value=SimpleNamespace(return_code=0, stdout="9.9.9", stderr="")
            )
            with (
                patch("algoeng_harness.agent.find_binary", return_value=str(self.root / "fake")),
                self.assertRaises(RuntimeError),
            ):
                asyncio.run(agent.install(SimpleNamespace()))


if __name__ == "__main__":
    unittest.main()
