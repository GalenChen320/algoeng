"""Explicit, non-secret experiment configuration shared by launcher and proxy."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Mapping

CLAUDE_ALIAS = "algoeng-managed-model"
CACHE_TRIAL_HEADER = "x-algoeng-trial-id"
CONFIG_REVISION = 10


def parse_token_count(value: str, name: str) -> int:
    """Decimal token units: k=1000, m=1000000, case-insensitive."""
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([kKmM]?)", value.strip())
    if not match:
        raise ValueError(f"{name} must be a token count such as 200000, 384k, or 1m")
    number = Decimal(match[1]) * {"": 1, "k": 1000, "m": 1000000}[match[2].lower()]
    if number <= 0 or number != number.to_integral_value():
        raise ValueError(f"{name} must resolve to a positive integer token count")
    return int(number)


def model_family(model: str) -> str:
    name = model.rsplit("/", 1)[-1].lower()
    if name == "hy4":
        return "hy4"
    if name == "grok-4.7":
        return "grok"
    if name == "minimax-m3.1-flash":
        return "minimax"
    for prefix, family in (
        ("gpt-", "gpt"),
        ("claude-", "claude"),
        ("deepseek-", "deepseek"),
        ("kimi-", "kimi"),
        ("glm-", "glm"),
        ("gemini-", "gemini"),
    ):
        if name.startswith(prefix):
            return family
    return "unknown"


@dataclass(frozen=True)
class RunConfig:
    model: str
    harness: str
    version: str
    context_window: int
    max_output_tokens: int
    reasoning_effort: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "RunConfig":
        def required(key: str) -> str:
            value = env.get(key, "").strip()
            if not value:
                raise ValueError(f"{key} must be explicitly set")
            return value

        model = required("ALGOENG_MODEL")
        harness = required("ALGOENG_HARNESS").lower()
        harness = {"claudecode": "claude-code"}.get(harness, harness)
        version = required("ALGOENG_HARNESS_VERSION")
        context = parse_token_count(required("ALGOENG_CONTEXT_WINDOW"), "ALGOENG_CONTEXT_WINDOW")
        output = parse_token_count(
            required("ALGOENG_MAX_OUTPUT_TOKENS"), "ALGOENG_MAX_OUTPUT_TOKENS"
        )
        cfg = cls(
            model, harness, version, context, output, required("ALGOENG_REASONING_EFFORT").lower()
        )
        cfg.validate()
        if env.get("ALGOENG_AGENT"):
            raise ValueError("ALGOENG_AGENT is obsolete; select ALGOENG_HARNESS instead")
        return cfg

    def validate(self) -> None:
        if self.harness not in {"claude-code", "codex", "opencode"}:
            raise ValueError(
                "ALGOENG_HARNESS must explicitly select claude-code, codex, or opencode; auto is not supported"
            )
        if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?", self.version):
            raise ValueError("ALGOENG_HARNESS_VERSION must be an exact release, not latest/stable")
        if not self.model or self.model == CLAUDE_ALIAS or "[" in self.model:
            raise ValueError(
                "ALGOENG_MODEL must be the real upstream model ID without window suffixes"
            )
        if not 0 < self.max_output_tokens < self.context_window:
            raise ValueError("require 0 < MAX_OUTPUT_TOKENS < CONTEXT_WINDOW (shared input/output)")
        if self.harness == "claude-code" and self.max_output_tokens > 128000:
            raise ValueError(
                "Claude Code's managed-model output ceiling is 128000; refusing a silent clamp"
            )
        if self.harness == "codex" and model_family(self.model) != "gpt":
            raise ValueError("Codex is currently configured only for GPT via native Responses API")
        if self.harness == "opencode" and not self.version.startswith("1."):
            raise ValueError(
                "OpenCode adapter uses the v1 config schema; select an exact compatible 1.x version"
            )
        family = model_family(self.model)
        supported = {
            "claude": {"default", "low", "medium", "high", "xhigh", "max"},
            "gpt": {"default", "none", "minimal", "low", "medium", "high", "xhigh"},
            "deepseek": {"default", "low", "medium", "high", "max"},
            "kimi": {"default", "low", "medium", "high"},
            "glm": {"default", "low", "medium", "high"},
            "hy4": {"high"},
            "grok": {"low", "medium", "high", "xhigh"},
            "minimax": {"low", "medium", "high", "xhigh", "max"},
        }
        if family in {"grok", "minimax"} and self.harness != "opencode":
            raise ValueError("Grok and MiniMax currently require the OpenCode harness")
        if family == "minimax" and self.max_output_tokens > 524288:
            raise ValueError("MiniMax-M3.1-Flash output ceiling is 524288; refusing a silent clamp")
        if self.model.rsplit("/", 1)[-1].lower() == "kimi-k3.1-pro":
            supported["kimi"] = {"default", "low", "high", "max"}
        if self.model.rsplit("/", 1)[-1].lower() == "glm-5.3":
            supported["glm"].add("max")
        if self.model.rsplit("/", 1)[-1].lower() == "gemini-4-argon" and self.harness == "opencode":
            supported["gemini"] = {"low", "medium", "high"}
        if self.reasoning_effort not in supported.get(family, {"default"}):
            raise ValueError(f"unimplemented reasoning mapping: {family}/{self.reasoning_effort}")

    @property
    def client_model(self) -> str:
        if self.harness == "opencode":
            return self.model
        return CLAUDE_ALIAS if self.harness == "claude-code" else self.model.rsplit("/", 1)[-1]

    @property
    def protocol(self) -> str:
        if self.harness == "opencode" and self.model.rsplit("/", 1)[-1].lower() == "gpt-6.1-sol":
            return "responses"
        return {"claude-code": "messages", "codex": "responses", "opencode": "chat"}[self.harness]

    def public(self) -> dict:
        return {
            "revision": CONFIG_REVISION,
            **asdict(self),
            "client_model": self.client_model,
            "protocol": self.protocol,
        }

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.public(), sort_keys=True).encode()).hexdigest()

    def agent_args(self, proxy_url: str) -> list[str]:
        adapter = {
            "claude-code": "OfflineClaudeCode",
            "codex": "OfflineCodex",
            "opencode": "OfflineOpenCode",
        }[self.harness]
        selector = f"algoeng/{self.model}" if self.harness == "opencode" else self.client_model
        args = [
            "-a",
            f"algoeng_harness.agent:{adapter}",
            "-m",
            selector,
            "--ak",
            f"version={self.version}",
            "--ak",
            "reasoning_effort=null",
        ]
        if self.harness == "claude-code":
            env = {
                "ANTHROPIC_BASE_URL": proxy_url,
                "ANTHROPIC_AUTH_TOKEN": "placeholder",
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": self.client_model,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": self.client_model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": self.client_model,
                "CLAUDE_CODE_SUBAGENT_MODEL": self.client_model,
                "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(self.context_window),
                "CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT": "1",
                "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(self.max_output_tokens),
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "DISABLE_AUTOUPDATER": "1",
                "API_TIMEOUT_MS": "1800000",
            }
        elif self.harness == "opencode":
            model = {
                "id": self.model,
                "name": self.model,
                "limit": {"context": self.context_window, "output": self.max_output_tokens},
            }
            if model_family(self.model) in {"deepseek", "kimi", "glm", "hy4", "grok", "minimax"}:
                model["reasoning"] = True
                model["interleaved"] = {"field": "reasoning_content"}
            config = {
                "model": selector,
                "small_model": selector,
                "autoupdate": False,
                "snapshot": False,
                "enabled_providers": ["algoeng"],
                "plugin": [],
                "provider": {
                    "algoeng": {
                        "npm": "@ai-sdk/openai"
                        if self.protocol == "responses"
                        else "@ai-sdk/openai-compatible",
                        "name": "AlgoEng proxy",
                        "options": {"baseURL": proxy_url + "/v1", "apiKey": "placeholder"},
                        "models": {self.model: model},
                    }
                },
            }
            if model_family(self.model) == "grok":
                model["limit"]["input"] = self.context_window
                config["compaction"] = {"auto": True, "reserved": 20000}
            args += [
                "--skip-model-parsing-and-provider-mapping",
                "--ak",
                "opencode_config=" + json.dumps(config, separators=(",", ":")),
            ]
            env = {
                "OPENAI_API_KEY": "placeholder",
                "OPENAI_BASE_URL": proxy_url + "/v1",
                "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX": str(self.max_output_tokens),
                "OPENCODE_DISABLE_AUTOUPDATE": "1",
                "OPENCODE_DISABLE_MODELS_FETCH": "1",
                "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
                "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
                "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
                "OPENCODE_DISABLE_CLAUDE_CODE": "1",
                "XDG_CACHE_HOME": "/logs/agent/opencode/cache",
            }
        else:
            config = {
                "model_provider": "algoeng",
                "model_context_window": self.context_window,
                "model_auto_compact_token_limit": self.context_window - self.max_output_tokens,
                "model_providers": {
                    "algoeng": {
                        "name": "AlgoEng proxy",
                        "wire_api": "responses",
                        "base_url": proxy_url + "/v1",
                        "env_key": "OPENAI_API_KEY",
                    }
                },
            }
            if self.reasoning_effort != "default":
                config["model_reasoning_effort"] = self.reasoning_effort
            args += ["--ak", "config=" + json.dumps(config, separators=(",", ":"))]
            env = {"OPENAI_BASE_URL": proxy_url + "/v1", "OPENAI_API_KEY": "placeholder"}
        for key, value in env.items():
            args += ["--ae", f"{key}={value}"]
        return args

    def apply_request(self, body: dict, protocol: str) -> dict:
        """Set upstream policy explicitly; never inherit an SDK's hidden defaults."""
        out = dict(body)
        if out.get("model") not in {self.model, self.client_model}:
            raise ValueError("request model does not match the configured experiment")
        out["model"] = self.model
        for key in ("thinking", "output_config", "reasoning_effort", "reasoning"):
            out.pop(key, None)
        if protocol == "responses":
            out.pop("max_tokens", None)
            out["max_output_tokens"] = self.max_output_tokens
            if self.reasoning_effort != "default":
                out["reasoning"] = {"effort": self.reasoning_effort}
        elif protocol == "chat":
            out.pop("max_tokens", None)
            out.pop("max_completion_tokens", None)
            argon = (
                self.harness == "opencode"
                and self.model.rsplit("/", 1)[-1].lower() == "gemini-4-argon"
            )
            output_key = (
                "max_completion_tokens"
                if model_family(self.model) in {"gpt", "minimax"} or argon
                else "max_tokens"
            )
            out[output_key] = self.max_output_tokens
            if argon:
                extra = dict(out.get("extra_body") or {})
                generation = dict(extra.get("generationConfig") or {})
                thinking = dict(generation.get("thinkingConfig") or {})
                thinking.pop("thinkingBudget", None)
                thinking["thinkingLevel"] = self.reasoning_effort
                generation.pop("maxOutputTokens", None)
                generation["thinkingConfig"] = thinking
                extra["generationConfig"] = generation
                out["extra_body"] = extra
            elif model_family(self.model) == "minimax":
                out["thinking"] = {"type": "adaptive"}
                out["reasoning_effort"] = self.reasoning_effort
                out["reasoning_split"] = True
            elif self.reasoning_effort != "default":
                if model_family(self.model) == "claude":
                    out["thinking"] = {"type": "adaptive"}
                    out["output_config"] = {"effort": self.reasoning_effort}
                else:
                    out["reasoning_effort"] = self.reasoning_effort
                    if model_family(self.model) == "deepseek":
                        out["thinking"] = {"type": "enabled"}
        else:
            raise ValueError(f"unsupported upstream protocol: {protocol}")
        return out
