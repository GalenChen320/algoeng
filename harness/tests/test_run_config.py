import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from algoeng_harness.launch import jobs_directory, runtime_identity, validate_extra
from algoeng_harness.launch import main as launch_main
from algoeng_harness.run_config import CLAUDE_ALIAS, RunConfig, parse_token_count


def make_config(model="glm-5.3", **changes):
    env = {
        "ALGOENG_MODEL": model,
        "ALGOENG_HARNESS": "claude-code",
        "ALGOENG_HARNESS_VERSION": "2.1.312",
        "ALGOENG_CONTEXT_WINDOW": "200000",
        "ALGOENG_MAX_OUTPUT_TOKENS": "64000",
        "ALGOENG_REASONING_EFFORT": "default",
    }
    env.update(changes)
    return RunConfig.from_env(env)


class ConfigurationTests(unittest.TestCase):
    def test_immediate_default_and_explicit_deferred(self):
        env = {
            "ALGOENG_MODEL": "kimi-k3.1-pro",
            "ALGOENG_HARNESS": "opencode",
            "ALGOENG_HARNESS_VERSION": "1.19.5",
            "ALGOENG_CONTEXT_WINDOW": "1m",
            "ALGOENG_MAX_OUTPUT_TOKENS": "128k",
            "ALGOENG_REASONING_EFFORT": "max",
            "ALGOENG_API_BASE": "http://localhost:9999",
            "ALGOENG_ENV_FILE": "/unused.env",
        }
        for mode in (None, "deferred", "immediate"):
            values = dict(env)
            if mode:
                values["ALGOENG_EVALUATION_MODE"] = mode
            with patch.dict("os.environ", values, clear=True), redirect_stdout(StringIO()) as out:
                self.assertEqual(launch_main(["--dry-run", "--job-name", "test-mode"]), 0)
            manifest = json.loads(out.getvalue())
            self.assertEqual(manifest["evaluation_mode"], mode or "immediate")
            self.assertEqual(manifest["submission_schema"], 2)

    def test_jobs_directory_resolution(self):
        root = Path(__file__).resolve().parents[2]
        self.assertEqual(jobs_directory({}), root / ".algoeng/runs")
        self.assertEqual(
            jobs_directory({"ALGOENG_JOBS_DIR": str(root / "runs/deepseek-v4.1-flash")}),
            root / "runs/deepseek-v4.1-flash",
        )
        self.assertEqual(
            jobs_directory(
                {
                    "ALGOENG_ENV_FILE": str(root / ".env.deepseek"),
                    "ALGOENG_JOBS_DIR": "runs/deepseek-v4.1-flash",
                }
            ),
            root / "runs/deepseek-v4.1-flash",
        )
        with self.assertRaisesRegex(ValueError, "ALGOENG_JOBS_DIR"):
            jobs_directory({"ALGOENG_JOBS_DIR": " "})

    def test_proxy_identity_changes_with_output_directory(self):
        cfg = make_config()
        with patch.dict("os.environ", {"ALGOENG_JOBS_DIR": "/data/old-runs"}):
            old = runtime_identity(cfg, "http://upstream", "file.env", 10, 300)
        with patch.dict("os.environ", {"ALGOENG_JOBS_DIR": "/data/new-runs"}):
            new = runtime_identity(cfg, "http://upstream", "file.env", 10, 300)
        self.assertNotEqual(old, new)

    def test_proxy_identity_requires_cache_isolation(self):
        cfg = make_config()
        enabled = runtime_identity(cfg, "http://upstream", "file.env", 10, 300)
        self.assertEqual(
            enabled,
            runtime_identity(cfg, "http://upstream", "file.env", 10, 300, cache_task_id=True),
        )
        self.assertNotEqual(
            enabled,
            runtime_identity(cfg, "http://upstream", "file.env", 10, 300, cache_task_id=False),
        )

    def test_explicit_selection(self):
        for model in ("gpt-test", "openai/gpt-test", "GPT-test"):
            cfg = make_config(model, ALGOENG_HARNESS="codex", ALGOENG_HARNESS_VERSION="0.118.0")
            self.assertEqual(cfg.harness, "codex")
            self.assertIn("version=0.118.0", cfg.agent_args("http://localhost:8800"))
            self.assertEqual(make_config(model).harness, "claude-code")
        for model in ("glm-5.3", "kimi-k3.1-pro", "deepseek-v4.1-flash", "claude-opus-5-5"):
            self.assertEqual(make_config(model).harness, "claude-code")
        prefixed = make_config(
            "openai/gpt-test", ALGOENG_HARNESS="codex", ALGOENG_HARNESS_VERSION="0.118.0"
        )
        self.assertEqual(prefixed.client_model, "gpt-test")
        self.assertEqual(
            prefixed.apply_request({"model": "gpt-test"}, "responses")["model"], "openai/gpt-test"
        )

    def test_auto_and_missing_harness_rejected(self):
        for model in ("gpt-test", "glm-5.3"):
            for value in ("auto", "AUTO", "", " "):
                with (
                    self.subTest(model=model, value=value),
                    self.assertRaisesRegex(ValueError, "ALGOENG_HARNESS"),
                ):
                    make_config(model, ALGOENG_HARNESS=value)
            env = {"ALGOENG_MODEL": model, "ALGOENG_HARNESS_VERSION": "2.1.312"}
            with self.assertRaisesRegex(ValueError, "ALGOENG_HARNESS must be explicitly set"):
                RunConfig.from_env(env)
        with self.assertRaisesRegex(ValueError, "ALGOENG_HARNESS_VERSION must be explicitly set"):
            make_config(ALGOENG_HARNESS_VERSION="")

    def test_missing_invalid_and_conflicting_settings_fail(self):
        for changes in (
            {"ALGOENG_HARNESS_VERSION": "latest"},
            {"ALGOENG_CONTEXT_WINDOW": ""},
            {"ALGOENG_CONTEXT_WINDOW": "64000"},
            {"ALGOENG_MAX_OUTPUT_TOKENS": "128001"},
            {"ALGOENG_REASONING_EFFORT": "typo"},
            {"ALGOENG_AGENT": "codex"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                make_config(**changes)
        with self.assertRaises(ValueError):
            make_config("gemini-4-argon", ALGOENG_REASONING_EFFORT="high")

    def test_claude_window_overrides_known_and_unknown_models(self):
        for model in ("glm-5.3", "claude-opus-5-5"):
            cfg = make_config(model)
            args = cfg.agent_args("http://localhost:8800")
            env = dict(args[i + 1].split("=", 1) for i, value in enumerate(args) if value == "--ae")
            self.assertEqual(args[args.index("-m") + 1], CLAUDE_ALIAS)
            self.assertIn("version=2.1.312", args)
            self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "200000")
            self.assertEqual(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "64000")
            self.assertEqual(env["CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT"], "1")
            self.assertIn("reasoning_effort=null", args)

    def test_codex_configuration(self):
        cfg = make_config(
            "gpt-test",
            ALGOENG_HARNESS="codex",
            ALGOENG_HARNESS_VERSION="0.118.0",
            ALGOENG_REASONING_EFFORT="high",
        )
        args = cfg.agent_args("http://localhost:8800")
        native = json.loads(
            next(s.removeprefix("config=") for s in args if s.startswith("config="))
        )
        self.assertIn("algoeng_harness.agent:OfflineCodex", args)
        self.assertEqual(native["model_context_window"], 200000)
        self.assertEqual(native["model_auto_compact_token_limit"], 136000)
        self.assertEqual(native["model_reasoning_effort"], "high")
        self.assertEqual(native["model_providers"]["algoeng"]["wire_api"], "responses")

    def test_token_suffixes(self):
        for text, expected in (
            ("1m", 1000000),
            ("384k", 384000),
            ("1M", 1000000),
            ("384K", 384000),
            ("1000000", 1000000),
            ("1.5m", 1500000),
            (" 64k ", 64000),
            ("0.001k", 1),
        ):
            self.assertEqual(parse_token_count(text, "window"), expected)
        for invalid in ("0", "-1m", "NaN", "inf", "384kb", "1e6", "1kk", "0.1", "1.0001k", ""):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_token_count(invalid, "window")

    def test_opencode_configuration_and_deepseek_max(self):
        cfg = make_config(
            "deepseek-v4.1-flash",
            ALGOENG_HARNESS="opencode",
            ALGOENG_HARNESS_VERSION="1.2.15",
            ALGOENG_CONTEXT_WINDOW="1m",
            ALGOENG_MAX_OUTPUT_TOKENS="384k",
            ALGOENG_REASONING_EFFORT="max",
        )
        self.assertEqual((cfg.context_window, cfg.max_output_tokens), (1000000, 384000))
        self.assertEqual(cfg.protocol, "chat")
        args = cfg.agent_args("http://localhost:8800")
        self.assertIn("algoeng_harness.agent:OfflineOpenCode", args)
        self.assertEqual(args[args.index("-m") + 1], "algoeng/deepseek-v4.1-flash")
        self.assertIn("--skip-model-parsing-and-provider-mapping", args)
        native = json.loads(
            next(
                s.removeprefix("opencode_config=") for s in args if s.startswith("opencode_config=")
            )
        )
        self.assertEqual(native["model"], native["small_model"])
        self.assertIs(native["snapshot"], False)
        self.assertEqual(native["enabled_providers"], ["algoeng"])
        provider = native["provider"]["algoeng"]
        self.assertEqual(provider["npm"], "@ai-sdk/openai-compatible")
        model = provider["models"][cfg.model]
        self.assertEqual(model["limit"], {"context": 1000000, "output": 384000})
        self.assertEqual(model["interleaved"], {"field": "reasoning_content"})
        env = dict(args[i + 1].split("=", 1) for i, v in enumerate(args) if v == "--ae")
        self.assertEqual(env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"], "384000")
        self.assertEqual(env["OPENCODE_DISABLE_PROJECT_CONFIG"], "1")
        sent = cfg.apply_request({"model": cfg.model, "max_tokens": 32000}, "chat")
        self.assertEqual(sent["max_tokens"], 384000)
        self.assertEqual(sent["reasoning_effort"], "max")
        self.assertEqual(sent["thinking"], {"type": "enabled"})
        equivalent = replace(cfg, context_window=parse_token_count("1000000", "input"))
        self.assertEqual(cfg.fingerprint(), equivalent.fingerprint())
        with self.assertRaisesRegex(ValueError, "v1"):
            replace(cfg, version="2.1.312").validate()
        with self.assertRaisesRegex(ValueError, "128000"):
            replace(cfg, harness="claude-code").validate()

    def test_kimi_k31_native_reasoning_efforts(self):
        for model in ("kimi-k3.1-pro", "vendor/kimi-k3.1-pro"):
            for effort in ("default", "low", "high", "max"):
                cfg = make_config(
                    model,
                    ALGOENG_HARNESS="opencode",
                    ALGOENG_HARNESS_VERSION="1.19.5",
                    ALGOENG_CONTEXT_WINDOW="1048576",
                    ALGOENG_MAX_OUTPUT_TOKENS="131072",
                    ALGOENG_REASONING_EFFORT=effort,
                )
                sent = cfg.apply_request({"model": model, "reasoning_effort": "medium"}, "chat")
                self.assertEqual(sent["max_tokens"], 131072)
                self.assertEqual(
                    sent.get("reasoning_effort"), None if effort == "default" else effort
                )
                self.assertNotIn("thinking", sent)
                for invalid in ("medium", "none", "xhigh"):
                    with self.assertRaisesRegex(ValueError, "reasoning mapping"):
                        replace(cfg, reasoning_effort=invalid).validate()
        with self.assertRaisesRegex(ValueError, "reasoning mapping"):
            make_config("kimi-other", ALGOENG_REASONING_EFFORT="max")

    def test_opencode_three_models_highest_configured_effort(self):
        for model, effort in (
            ("glm-5.3", "max"),
            ("vendor/glm-5.3", "max"),
            ("gpt-6.1-sol", "xhigh"),
            ("claude-opus-5-5", "max"),
        ):
            with self.subTest(model=model, effort=effort):
                cfg = make_config(
                    model,
                    ALGOENG_HARNESS="opencode",
                    ALGOENG_HARNESS_VERSION="1.19.5",
                    ALGOENG_CONTEXT_WINDOW="1m",
                    ALGOENG_MAX_OUTPUT_TOKENS="128k",
                    ALGOENG_REASONING_EFFORT=effort,
                )
                self.assertEqual(cfg.protocol, "responses" if model.startswith("gpt-") else "chat")
                args = cfg.agent_args("http://localhost:8800")
                self.assertIn("algoeng_harness.agent:OfflineOpenCode", args)
                native = json.loads(
                    next(
                        s.removeprefix("opencode_config=")
                        for s in args
                        if s.startswith("opencode_config=")
                    )
                )
                self.assertEqual(
                    native["provider"]["algoeng"]["npm"],
                    "@ai-sdk/openai"
                    if cfg.protocol == "responses"
                    else "@ai-sdk/openai-compatible",
                )
                sent = cfg.apply_request(
                    {"model": model, "reasoning_effort": "low", "max_tokens": 1}, cfg.protocol
                )
                if cfg.protocol == "responses":
                    self.assertEqual(sent["reasoning"], {"effort": "xhigh"})
                    self.assertEqual(sent["max_output_tokens"], 128000)
                    self.assertNotIn("max_tokens", sent)
                    self.assertNotIn("reasoning_effort", sent)
                    continue
                if model.startswith("claude-"):
                    self.assertEqual(sent["thinking"], {"type": "adaptive"})
                    self.assertEqual(sent["output_config"], {"effort": "max"})
                    self.assertNotIn("reasoning_effort", sent)
                else:
                    self.assertEqual(sent["reasoning_effort"], effort)
                self.assertEqual(
                    sent["max_completion_tokens" if model.startswith("gpt-") else "max_tokens"],
                    128000,
                )
        with self.assertRaisesRegex(ValueError, "reasoning mapping"):
            make_config("glm-other", ALGOENG_REASONING_EFFORT="max")

    def test_opencode_preserves_provider_prefixed_model_id(self):
        cfg = make_config(
            "vendor/deepseek-v4.1-flash",
            ALGOENG_HARNESS="opencode",
            ALGOENG_HARNESS_VERSION="1.2.15",
        )
        args = cfg.agent_args("http://localhost:8800")
        self.assertEqual(args[args.index("-m") + 1], "algoeng/vendor/deepseek-v4.1-flash")
        self.assertEqual(cfg.client_model, "vendor/deepseek-v4.1-flash")
        self.assertEqual(cfg.apply_request({"model": cfg.client_model}, "chat")["model"], cfg.model)

    def test_default_strips_client_reasoning_and_maps_real_model(self):
        cfg = make_config("claude-opus-5-5")
        body = {
            "model": CLAUDE_ALIAS,
            "max_tokens": 32000,
            "thinking": {"type": "enabled"},
            "output_config": {"effort": "high"},
            "reasoning_effort": "high",
        }
        sent = cfg.apply_request(body, "chat")
        self.assertEqual(sent["model"], "claude-opus-5-5")
        self.assertEqual(sent["max_tokens"], 64000)
        self.assertFalse({"thinking", "output_config", "reasoning_effort"} & sent.keys())
        self.assertIn("thinking", body)
        with self.assertRaises(ValueError):
            cfg.apply_request({"model": "another-model"}, "chat")

    def test_explicit_reasoning_mappings(self):
        cfg = make_config("claude-opus-5-5", ALGOENG_REASONING_EFFORT="high")
        sent = cfg.apply_request({"model": CLAUDE_ALIAS}, "chat")
        self.assertEqual(sent["thinking"], {"type": "adaptive"})
        self.assertEqual(sent["output_config"], {"effort": "high"})
        self.assertNotIn("reasoning_effort", sent)
        for model in ("deepseek-v4.1-flash", "kimi-k3.1-pro", "glm-5.3"):
            cfg = make_config(model, ALGOENG_REASONING_EFFORT="low")
            self.assertEqual(
                cfg.apply_request({"model": CLAUDE_ALIAS}, "chat")["reasoning_effort"], "low"
            )
        cfg = make_config(
            "gpt-test",
            ALGOENG_HARNESS="codex",
            ALGOENG_HARNESS_VERSION="0.118.0",
            ALGOENG_REASONING_EFFORT="high",
        )
        sent = cfg.apply_request({"model": "gpt-test", "reasoning": {"effort": "low"}}, "responses")
        self.assertEqual(sent["reasoning"], {"effort": "high"})
        self.assertEqual(sent["max_output_tokens"], 64000)
        self.assertNotIn("max_tokens", sent)
        self.assertNotIn(
            "reasoning", replace(cfg, reasoning_effort="default").apply_request(sent, "responses")
        )

    def test_no_hidden_cli_overrides(self):
        self.assertEqual(validate_extra(["--job-name", "test", "-i", "sea2024_022"]), "test")
        for args in (
            ["-m", "other"],
            ["--ae=X=y"],
            ["--ak", "version=latest"],
            ["--effort", "high"],
            ["--job-name", "duplicate"],
        ):
            with self.assertRaises(ValueError):
                validate_extra(["--job-name", "test", *args])

    def test_fingerprint_includes_every_budget_and_proxy_configuration(self):
        cfg = make_config()
        original = cfg.fingerprint()
        for field, value in (
            ("model", "kimi-k3.1-pro"),
            ("version", "2.1.313"),
            ("context_window", 300000),
            ("max_output_tokens", 100000),
            ("reasoning_effort", "high"),
            ("harness", "codex"),
        ):
            self.assertNotEqual(original, replace(cfg, **{field: value}).fingerprint())
        a = runtime_identity(cfg, "http://upstream", "file.env", 10, 300)
        self.assertNotEqual(a, runtime_identity(cfg, "http://other", "file.env", 10, 300))
        self.assertNotEqual(a, runtime_identity(cfg, "http://upstream", "other.env", 10, 300))

    def test_hy4_highest_effort_and_reasoning_history(self):
        for model in ("hy4", "vendor/hy4", "HY4"):
            cfg = make_config(
                model,
                ALGOENG_HARNESS="opencode",
                ALGOENG_HARNESS_VERSION="1.19.5",
                ALGOENG_CONTEXT_WINDOW="960000",
                ALGOENG_MAX_OUTPUT_TOKENS="128k",
                ALGOENG_REASONING_EFFORT="high",
            )
            args = cfg.agent_args("http://localhost:8800")
            native = json.loads(
                next(a.split("=", 1)[1] for a in args if a.startswith("opencode_config="))
            )
            provider = native["provider"]["algoeng"]
            self.assertEqual(provider["npm"], "@ai-sdk/openai-compatible")
            self.assertEqual(
                provider["models"][model]["limit"], {"context": 960000, "output": 128000}
            )
            self.assertIs(provider["models"][model]["reasoning"], True)
            self.assertEqual(
                provider["models"][model]["interleaved"], {"field": "reasoning_content"}
            )
            sent = cfg.apply_request(
                {"model": model, "reasoning_effort": "low", "max_tokens": 1}, "chat"
            )
            self.assertEqual(sent["reasoning_effort"], "high")
            self.assertEqual(sent["max_tokens"], 128000)
            self.assertNotIn("thinking", sent)
            self.assertEqual(cfg.protocol, "chat")
            for effort in ("default", "low", "medium", "max", "xhigh"):
                with self.assertRaisesRegex(ValueError, "reasoning mapping"):
                    replace(cfg, reasoning_effort=effort).validate()
        for model in ("hy", "hy40", "hy4-other", "unknown"):
            with self.assertRaisesRegex(ValueError, "reasoning mapping"):
                make_config(model, ALGOENG_REASONING_EFFORT="high")

    def test_argon_opencode_thinking_levels_and_gateway_mapping(self):
        for model in ("gemini-4-argon", "vendor/gemini-4-argon"):
            for effort in ("low", "medium", "high", "HIGH"):
                cfg = make_config(
                    model,
                    ALGOENG_HARNESS="opencode",
                    ALGOENG_HARNESS_VERSION="1.19.5",
                    ALGOENG_CONTEXT_WINDOW="1048576",
                    ALGOENG_MAX_OUTPUT_TOKENS="65536",
                    ALGOENG_REASONING_EFFORT=effort,
                )
                original = {
                    "model": model,
                    "stream": True,
                    "max_tokens": 1,
                    "max_completion_tokens": 2,
                    "reasoning_effort": "low",
                    "thinking": {"type": "enabled"},
                    "extra_body": {
                        "custom": True,
                        "generationConfig": {
                            "maxOutputTokens": 3,
                            "responseMimeType": "text/plain",
                            "thinkingConfig": {"thinkingBudget": 5, "includeThoughts": True},
                        },
                    },
                }
                before = json.dumps(original, sort_keys=True)
                sent = cfg.apply_request(original, "chat")
                self.assertEqual(json.dumps(original, sort_keys=True), before)
                self.assertEqual(sent["max_completion_tokens"], 65536)
                self.assertNotIn("max_tokens", sent)
                self.assertNotIn("reasoning_effort", sent)
                self.assertNotIn("thinking", sent)
                self.assertTrue(sent["extra_body"]["custom"])
                generation = sent["extra_body"]["generationConfig"]
                self.assertEqual(
                    generation["thinkingConfig"],
                    {"includeThoughts": True, "thinkingLevel": effort.lower()},
                )
                self.assertNotIn("maxOutputTokens", generation)
                args = cfg.agent_args("http://localhost:18866")
                native = json.loads(
                    next(a.split("=", 1)[1] for a in args if a.startswith("opencode_config="))
                )
                provider = native["provider"]["algoeng"]
                self.assertEqual(provider["npm"], "@ai-sdk/openai-compatible")
                self.assertEqual(
                    provider["models"][model]["limit"], {"context": 1048576, "output": 65536}
                )
                self.assertEqual(native["enabled_providers"], ["algoeng"])
                self.assertEqual(native["model"], "algoeng/" + model)
                self.assertFalse(native["autoupdate"])
                self.assertFalse(native["snapshot"])
                self.assertEqual(cfg.protocol, "chat")
                for invalid in ("default", "minimal", "max", "xhigh"):
                    with self.assertRaisesRegex(ValueError, "reasoning mapping"):
                        replace(cfg, reasoning_effort=invalid).validate()
        with self.assertRaisesRegex(ValueError, "reasoning mapping"):
            make_config(
                "gemini-other",
                ALGOENG_HARNESS="opencode",
                ALGOENG_HARNESS_VERSION="1.19.5",
                ALGOENG_REASONING_EFFORT="high",
            )


if __name__ == "__main__":
    unittest.main()
