"""Version-pinned, offline Claude Code, Codex and OpenCode drivers for Harbor.

Only self-contained binaries are uploaded; task runtimes and package managers are
left untouched. Both the host binary and the installed sandbox binary must report
the requested exact version. There is no latest-version or PATH fallback.

Claude: $ALGOENG_CLAUDE_BINARY or $ALGOENG_AGENT_DIR/<version>/claude.
Codex: $ALGOENG_CODEX_BINARY or $ALGOENG_CODEX_DIR/<version>/codex.
OpenCode: $ALGOENG_OPENCODE_BINARY or $ALGOENG_OPENCODE_DIR/<version>/opencode.
Default cache roots are ~/.cache/algoeng/{claude-code,codex,opencode}.
Harbor's native execution, session handling and trajectory conversion are reused.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.opencode import OpenCode
from harbor.environments.base import BaseEnvironment

from .run_config import CACHE_TRIAL_HEADER

DEFAULT_DIR = str(Path.home() / ".cache/algoeng/claude-code")
DEFAULT_CODEX_DIR = str(Path.home() / ".cache/algoeng/codex")
DEFAULT_OPENCODE_DIR = str(Path.home() / ".cache/algoeng/opencode")
REMOTE_PATH = PurePosixPath("/installed-agent/claude")
CODEX_REMOTE_PATH = PurePosixPath("/installed-agent/codex")
OPENCODE_REMOTE_PATH = PurePosixPath("/installed-agent/opencode")
_VERSION_PATTERN = (
    r"[0-9]+\.[0-9]+\.[0-9]+"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
_VERSION_TIMEOUT = 30
_CLAUDE_PATH_PREFIX = 'export PATH="$HOME/.local/bin:$PATH"; '
_CODEX_NVM_PREFIX = "if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; "
CLAUDE_WINDOW_FEATURES = frozenset(
    {
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
        "CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    }
)


def verify_claude_window_support(path: str | Path) -> frozenset[str]:
    """Check embedded override symbols, separately from executable version checks.

    This is a static compatibility guard, not proof that runtime overrides work.
    It never executes the binary or changes the requested model configuration.
    """
    binary = Path(path).expanduser().resolve()
    missing = {feature.encode("ascii"): feature for feature in CLAUDE_WINDOW_FEATURES}
    overlap = max(map(len, missing)) - 1
    tail = b""
    try:
        with binary.open("rb") as stream:
            while missing and (chunk := stream.read(1024 * 1024)):
                data = tail + chunk
                missing = {needle: name for needle, name in missing.items() if needle not in data}
                tail = data[-overlap:]
    except OSError as exc:
        raise RuntimeError(f"Cannot inspect Claude Code binary {binary}: {exc}") from exc
    if missing:
        raise RuntimeError(
            f"Claude Code binary {binary} lacks required window override symbols: "
            + ", ".join(sorted(missing.values()))
        )
    return CLAUDE_WINDOW_FEATURES


def _require_version(version: str | None, harness: str) -> str:
    if harness not in ("claude-code", "codex", "opencode"):
        raise ValueError(f"Unsupported offline harness: {harness!r}")
    if not isinstance(version, str) or not re.fullmatch(_VERSION_PATTERN, version):
        raise ValueError(
            f"{harness} requires an exact version (for example 1.2.3), "
            f"not {version!r}; latest, ranges and automatic cache selection are disabled"
        )
    return version


def _parse_binary_version(output: str, harness: str) -> str:
    if harness == "claude-code":
        pattern = rf"(?:claude(?: code)?\s+)?v?({_VERSION_PATTERN})(?:\s+\(Claude Code\))?"
    elif harness == "codex":
        pattern = rf"(?:codex(?:-cli)?\s+)?v?({_VERSION_PATTERN})"
    elif harness == "opencode":
        pattern = rf"(?:opencode\s+)?v?({_VERSION_PATTERN})"
    else:
        raise ValueError(f"Unsupported offline harness: {harness!r}")
    versions = {
        match.group(1)
        for line in output.splitlines()
        if (match := re.fullmatch(pattern, line.strip(), re.IGNORECASE))
    }
    if len(versions) != 1:
        raise RuntimeError(f"Cannot determine a unique {harness} version from --version output")
    return versions.pop()


def verify_binary(path: str | Path, version: str, harness: str = "claude-code") -> str:
    """Run only --version locally and return the verified exact version."""
    expected = _require_version(version, harness)
    binary = Path(path).expanduser().resolve()
    if not binary.is_file():
        raise RuntimeError(f"{harness} binary does not exist: {binary}")
    if not os.access(binary, os.X_OK):
        raise RuntimeError(f"{harness} binary is not executable: {binary}")
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            cwd=str(binary.parent),
            env={
                **os.environ,
                "DISABLE_AUTOUPDATER": "1",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            },
            capture_output=True,
            text=True,
            timeout=_VERSION_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Cannot verify {harness} binary {binary}: {exc}") from exc
    if result.returncode != 0:
        raise RuntimeError(
            f"{harness} binary {binary} --version failed with exit {result.returncode}"
        )
    actual = _parse_binary_version(f"{result.stdout}\n{result.stderr}", harness)
    if actual != expected:
        raise RuntimeError(
            f"{harness} version mismatch at {binary}: expected {expected}, got {actual}"
        )
    return actual


def find_binary(version: str, harness: str = "claude-code") -> str:
    """Find and verify exactly one requested cache entry, never a newer version."""
    version = _require_version(version, harness)
    if harness == "claude-code":
        explicit = os.environ.get("ALGOENG_CLAUDE_BINARY")
        root = os.environ.get("ALGOENG_AGENT_DIR") or DEFAULT_DIR
        filename = "claude"
    elif harness == "codex":
        explicit = os.environ.get("ALGOENG_CODEX_BINARY")
        root = os.environ.get("ALGOENG_CODEX_DIR") or DEFAULT_CODEX_DIR
        filename = "codex"
    else:
        explicit = os.environ.get("ALGOENG_OPENCODE_BINARY")
        root = os.environ.get("ALGOENG_OPENCODE_DIR") or DEFAULT_OPENCODE_DIR
        filename = "opencode"
    binary = (
        Path(explicit).expanduser() if explicit else Path(root).expanduser() / version / filename
    )
    binary = binary.resolve()
    verify_binary(binary, version, harness)
    return str(binary)


class _OfflineBinaryAgent:
    _harness: str
    _remote_path: PurePosixPath

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        _require_version(self._version, self._harness)
        identity = "algoeng-trial-v1\0" + str(Path(self.logs_dir).expanduser().resolve())
        self.cache_trial_id = hashlib.sha256(identity.encode()).hexdigest()[:32]
        self._bind_cache_trial()
        self.logger.info("cache trial binding: %s", self.cache_trial_id)

    def _bind_cache_trial(self) -> None:
        """Bind to Harbor's job/trial/agent path, never CLI session or prompt contents."""
        if self._harness == "claude-code":
            headers = self._extra_env.get("ANTHROPIC_CUSTOM_HEADERS", "").splitlines()
            headers = [
                line
                for line in headers
                if line.partition(":")[0].strip().lower() != CACHE_TRIAL_HEADER
            ]
            headers.append(f"{CACHE_TRIAL_HEADER}: {self.cache_trial_id}")
            self._extra_env["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join(headers)
            return
        if self._harness == "opencode":
            self._opencode_config = deepcopy(self._opencode_config)
            provider = self._opencode_config.get("provider", {}).get("algoeng")
            target = provider.setdefault("options", {}) if provider is not None else None
            field = "headers"
        else:
            self._base_config = deepcopy(self._base_config)
            target = self._base_config.get("model_providers", {}).get("algoeng")
            field = "http_headers"
        if target is not None:
            headers = {
                key: value
                for key, value in target.get(field, {}).items()
                if key.lower() != CACHE_TRIAL_HEADER
            }
            target[field] = {**headers, CACHE_TRIAL_HEADER: self.cache_trial_id}

    async def install(self, environment: BaseEnvironment) -> None:
        version = _require_version(self._version, self._harness)
        local = await asyncio.to_thread(find_binary, version, self._harness)
        remote = self._remote_path.as_posix()
        self.logger.info("installing %s %s offline from %s", self._harness, version, local)
        await self.exec_as_root(environment, command="mkdir -p /installed-agent")
        await self._upload_agent_owned_file(environment, Path(local), remote)
        await self.exec_as_root(environment, command=f"chmod 0755 {shlex.quote(remote)}")
        result = await self.exec_as_agent(
            environment,
            command=self.get_version_command(),
            cwd="/installed-agent",
            timeout_sec=_VERSION_TIMEOUT,
        )
        if result.return_code != 0:
            raise RuntimeError(f"Sandbox {self._harness} --version failed")
        actual = self.parse_version(f"{result.stdout or ''}\n{result.stderr or ''}")
        if actual != version:
            raise RuntimeError(
                f"Sandbox {self._harness} version mismatch: expected {version}, got {actual}"
            )

    def get_version_command(self) -> str:
        prefix = "DISABLE_AUTOUPDATER=1 " if self._harness == "claude-code" else ""
        return f"{prefix}{shlex.quote(self._remote_path.as_posix())} --version"

    def parse_version(self, stdout: str) -> str:
        return _parse_binary_version(stdout, self._harness)

    def render_instruction(self, instruction: str) -> str:
        rendered = super().render_instruction(instruction)
        self._run_instruction = rendered
        return rendered

    def _stdin_command(
        self, command: str, path: PurePosixPath, instruction: str | None = None
    ) -> str:
        if instruction is None:
            instruction = getattr(self, "_run_instruction", None)
        if not isinstance(instruction, str) or not instruction or "\0" in instruction:
            raise RuntimeError("Native CLI launch requires a rendered instruction")
        marker = f" -- {shlex.quote(instruction)} 2>&1 </dev/null | "
        if command.count(marker) != 1:
            raise RuntimeError(
                "Harbor CLI command format changed; refusing to expose the instruction in argv"
            )
        stdin_arg = "- " if self._harness == "codex" else ""
        return command.replace(marker, f" -- {stdin_arg}2>&1 <{shlex.quote(path.as_posix())} | ", 1)

    async def _memory_events(self, environment: BaseEnvironment) -> dict:
        try:
            result = await asyncio.wait_for(
                environment.exec("cat /sys/fs/cgroup/memory.events", user="root", timeout_sec=5),
                timeout=6,
            )
            if result.return_code != 0:
                return {"available": False}
            values = dict(line.split() for line in (result.stdout or "").splitlines())
            return {"available": True, **{key: int(value) for key, value in values.items()}}
        except Exception as exc:
            return {"available": False, "error_type": type(exc).__name__}

    async def _exec_with_prompt_file(self, environment, command, *, env, cwd, timeout_sec):
        instruction = getattr(self, "_run_instruction", None)
        remote = self._remote_path.parent / ("input-" + uuid.uuid4().hex + ".txt")
        command = self._stdin_command(command, remote, instruction)
        before = await self._memory_events(environment)
        error = None
        returned_code = None
        try:
            Path(self.logs_dir).mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".prompt-", dir=self.logs_dir) as temporary:
                local = Path(temporary) / "input.txt"
                local.write_bytes(instruction.encode("utf-8"))
                local.chmod(0o600)
                await self._upload_agent_owned_file(environment, local, remote.as_posix())
            await self.exec_as_root(
                environment, command=f"chmod 0400 {shlex.quote(remote.as_posix())}"
            )
            result = await super().exec_as_agent(
                environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec
            )
            returned_code = result.return_code
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            cleanup = asyncio.create_task(
                self._finish_prompt_file(environment, remote, before, error, returned_code)
            )
            cancelled = None
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError as exc:
                    cancelled = exc
            try:
                cleanup.result()
            except asyncio.CancelledError as exc:
                cancelled = exc
            if cancelled is not None and error is None:
                raise cancelled

    async def _finish_prompt_file(self, environment, remote, before, error, returned_code):
        try:
            after = await self._memory_events(environment)
            match = re.search(r"Command failed \(exit (-?\d+)\)", str(error)) if error else None
            exit_code = int(match.group(1)) if match else returned_code
            delta = (
                after.get("oom_kill", 0) - before.get("oom_kill", 0)
                if before.get("available") and after.get("available")
                else None
            )
            diagnostic = {
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "harness": self._harness,
                "version": self._version,
                "prompt_transport": "file_stdin",
                "exception_type": type(error).__name__ if error else None,
                "exit_code": exit_code,
                "memory_events_before": before,
                "memory_events_after": after,
                "oom_kill_delta": delta,
                "oom_victim": "unknown; cgroup counters do not identify the killed process",
            }
            path = Path(self.logs_dir) / "agent-exit.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(diagnostic, indent=2) + "\n")
            temporary.replace(path)
        except (Exception, asyncio.CancelledError) as exc:
            self.logger.warning(
                "Could not record native CLI exit diagnostics: %s", type(exc).__name__
            )
        finally:
            try:
                await asyncio.wait_for(
                    self.exec_as_root(
                        environment,
                        command=f"rm -f {shlex.quote(remote.as_posix())}",
                        timeout_sec=10,
                    ),
                    timeout=12,
                )
            except (Exception, asyncio.CancelledError) as exc:
                self.logger.warning(
                    "Could not remove native CLI input file: %s", type(exc).__name__
                )

    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        remote = shlex.quote(self._remote_path.as_posix())
        path_prefix = 'export PATH="/installed-agent:$PATH"; '
        if self._harness == "claude-code" and command.startswith(_CLAUDE_PATH_PREFIX):
            command = command.removeprefix(_CLAUDE_PATH_PREFIX)
            command = command.replace(
                "claude --verbose --output-format=stream-json ",
                f"{remote} --verbose --output-format=stream-json ",
                1,
            )
            command = path_prefix + "export DISABLE_AUTOUPDATER=1; " + command
        elif self._harness == "codex" and command.startswith(_CODEX_NVM_PREFIX):
            command = command.removeprefix(_CODEX_NVM_PREFIX)
            command = path_prefix + command.replace("codex exec ", f"{remote} exec ", 1)
        elif self._harness == "opencode" and command.startswith(
            "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; "
        ):
            command = command.removeprefix("[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; ")
            command = path_prefix + command.replace("opencode --model=", f"{remote} --model=", 1)
        if self._harness in {"opencode", "codex"}:
            native_launch = re.search(
                r"(?:^|[;\s])(?:/installed-agent/)?(?:opencode\s+--model=|codex\s+exec\b)", command
            )
            if native_launch:
                if not command.startswith(path_prefix) or not (
                    f"{remote} --model=" in command or f"{remote} exec " in command
                ):
                    raise RuntimeError(
                        "Unrecognized native CLI launch prefix; refusing prompt argv fallback"
                    )
                return await self._exec_with_prompt_file(
                    environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec
                )
        return await super().exec_as_agent(
            environment, command, env=env, cwd=cwd, timeout_sec=timeout_sec
        )

    async def acp_install(self, environment: BaseEnvironment) -> None:
        raise RuntimeError("Offline agents support native CLI execution only, not ACP installation")


class OfflineClaudeCode(_OfflineBinaryAgent, ClaudeCode):
    _harness = "claude-code"
    _remote_path = REMOTE_PATH

    @staticmethod
    def name() -> str:
        return "algoeng-claude-code"


class OfflineOpenCode(_OfflineBinaryAgent, OpenCode):
    _harness = "opencode"
    _remote_path = OPENCODE_REMOTE_PATH

    @staticmethod
    def name() -> str:
        return "algoeng-opencode"


class OfflineCodex(_OfflineBinaryAgent, Codex):
    _harness = "codex"
    _remote_path = CODEX_REMOTE_PATH

    @staticmethod
    def name() -> str:
        return "algoeng-codex"

    def _resolve_auth_json_path(self) -> Path | None:
        force_auth = (self._get_env("CODEX_FORCE_AUTH_JSON") or "").strip().lower()
        if self._get_env("CODEX_AUTH_JSON_PATH") or force_auth not in (
            "",
            "0",
            "false",
            "no",
            "off",
        ):
            raise ValueError(
                "Offline Codex does not upload host auth.json; use provider API credentials"
            )
        return None
