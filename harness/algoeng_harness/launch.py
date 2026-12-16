"""Validated launch planning; --dry-run performs no network or Docker operations."""

from __future__ import annotations

import hashlib
import importlib.metadata
import ipaddress
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import ProxyHandler, build_opener

from dotenv import dotenv_values

from .run_config import RunConfig

HERE = Path(__file__).resolve().parents[1]


def jobs_directory(env: dict) -> Path:
    value = env.get("ALGOENG_JOBS_DIR", str(HERE.parent / ".algoeng/runs")).strip()
    if not value:
        raise ValueError("ALGOENG_JOBS_DIR must not be empty")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(env.get("ALGOENG_ENV_FILE", str(HERE.parent / ".env"))).resolve().parent / path
    return path.resolve()


def runtime_identity(
    config: RunConfig,
    upstream: str,
    key_file: str,
    concurrency: int,
    rpm: float,
    *,
    cache_task_id: bool = True,
) -> str:
    sources = {
        str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            HERE / "model_proxy.py",
            Path(__file__),
            HERE / "algoeng_harness/run_config.py",
            HERE / "algoeng_harness/anthropic_bridge.py",
            HERE / "algoeng_harness/agent.py",
            HERE / "run.sh",
            HERE / "algoeng_harness/environment.py",
            HERE / "algoeng_harness/submission.py",
            HERE / "algoeng_harness/cpus.py",
            HERE / "algoeng_harness/memory.py",
            HERE / "algoeng_harness/shared_submission.py",
        )
    }
    value = {
        "config": config.public(),
        "upstream": upstream.rstrip("/"),
        "jobs_dir": str(jobs_directory(os.environ)),
        "key_file": str(Path(key_file).resolve()),
        "concurrency": concurrency,
        "rpm": float(rpm),
        "sources": sources,
        "cache_task_id": cache_task_id,
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_extra(extra: list[str]) -> str:
    blocked = {
        "-a",
        "--agent",
        "-m",
        "--model",
        "--ak",
        "--agent-kwarg",
        "--ae",
        "--agent-env",
        "--effort",
        "--base-url",
        "--api-key",
        "--api-format",
        "--config",
        "-c",
        "--skip-credential-checks",
        "--disable-verification",
        "--enable-verification",
    }
    for arg in extra:
        if arg.split("=", 1)[0] in blocked or any(
            arg.startswith(short) and arg != short for short in ("-a", "-m")
        ):
            raise ValueError(
                f"{arg}: configure the model and agent through .env, not CLI overrides"
            )
    names = []
    for i, arg in enumerate(extra):
        if arg == "--job-name" and i + 1 < len(extra):
            names.append(extra[i + 1])
        elif arg.startswith("--job-name="):
            names.append(arg.split("=", 1)[1])
    if (
        len(names) != 1
        or not names[0]
        or Path(names[0]).name != names[0]
        or names[0] in {".", ".."}
    ):
        raise ValueError("supply exactly one --job-name with a plain directory name")
    return names[0]


def health(url: str) -> dict | None:
    try:
        with build_opener(ProxyHandler({})).open(url + "/healthz", timeout=3) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def main(argv: list[str] | None = None) -> int:
    proc = None
    extra = list(sys.argv[1:] if argv is None else argv)
    dry_run = "--dry-run" in extra
    extra = [a for a in extra if a != "--dry-run"]
    try:
        config = RunConfig.from_env(os.environ)
        evaluation_mode = os.environ.get("ALGOENG_EVALUATION_MODE", "immediate")
        if evaluation_mode not in {"deferred", "immediate"}:
            raise ValueError("ALGOENG_EVALUATION_MODE must be deferred or immediate")
        name = validate_extra(extra)
        host = os.environ.get("ALGOENG_PROXY_HOST", "127.0.0.1")
        port = int(os.environ.get("ALGOENG_PROXY_PORT", "8800"))
        concurrency = int(os.environ.get("ALGOENG_PROXY_CONCURRENCY", "1"))
        rpm = float(os.environ.get("ALGOENG_PROXY_RPM", "300"))
        if not 0 < port < 65536 or not 1 <= concurrency <= 50 or rpm < 0:
            raise ValueError("invalid proxy port, concurrency, or RPM")
        address = ipaddress.IPv4Address(host)
        if not address.is_private or address.is_unspecified:
            raise ValueError("Choose a private Docker bridge IPv4 address for ALGOENG_PROXY_HOST")
        url = f"http://{host}:{port}"
        upstream = os.environ.get("ALGOENG_API_BASE", "").rstrip("/")
        parsed_url = urlparse(upstream)
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.hostname
            or parsed_url.username is not None
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise ValueError("ALGOENG_API_BASE must be an HTTP(S) URL without embedded credentials")
        if parsed_url.scheme == "http" and parsed_url.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise ValueError("Use HTTPS for a remote API endpoint")
        if upstream.endswith("/v1"):
            raise ValueError("Set ALGOENG_API_BASE to the base URL before /v1")
        key_file = os.environ["ALGOENG_ENV_FILE"]
        jobs = jobs_directory(os.environ)
        os.environ["ALGOENG_JOBS_DIR"] = str(jobs)
        identity = runtime_identity(config, upstream, key_file, concurrency, rpm)
        command = [
            str(HERE / "run.sh"),
            *config.agent_args(url),
            "--allow-agent-host",
            host,
            *extra,
        ]
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "configuration": config.public(),
            "runtime_identity": identity,
            "harbor_version": importlib.metadata.version("harbor"),
            "jobs_dir": str(jobs),
            "job_dir": str(jobs / name),
            "evaluation_mode": evaluation_mode,
            "submission_schema": 2,
            "command": command,
        }
        if dry_run:
            print(json.dumps(manifest, indent=2))
            return 0
        if not dotenv_values(key_file, interpolate=False).get("ALGOENG_API_KEY"):
            raise ValueError("ALGOENG_API_KEY is required")
        if address.is_loopback or not os.environ.get("ALGOENG_PROXY_ALLOW_FROM"):
            raise ValueError(
                "Configure the Docker bridge IP and ALGOENG_PROXY_ALLOW_FROM before a live job"
            )
        if not 1 <= int(os.environ.get("ALGOENG_N_CONCURRENT", "1")) <= 50:
            raise ValueError("Select 1 to 50 concurrent trials")
        if parsed_url.hostname.endswith(".invalid"):
            raise ValueError("Set a real ALGOENG_API_BASE in the environment file")
        from .agent import find_binary, verify_claude_window_support

        binary = find_binary(config.version, harness=config.harness)
        if config.harness == "claude-code":
            verify_claude_window_support(binary)
        manifest["binary_sha256"] = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
        manifest["binary_path"] = binary
        snapshot = jobs / f"{name}.configuration.json"
        if (jobs / name).exists() or snapshot.exists():
            raise ValueError(
                f"job {name} already exists; use a new name to preserve historical results"
            )
        jobs.mkdir(parents=True, exist_ok=True)
        current = health(url)
        if current is not None:
            raise ValueError("proxy port is already in use, choose another ALGOENG_PROXY_PORT")
        proxy_cmd = [
            "taskset",
            "-c",
            os.environ.get("ALGOENG_HOST_CPUS", "0"),
            sys.executable,
            str(HERE / "model_proxy.py"),
            "--host",
            host,
            "--port",
            str(port),
            "--upstream",
            upstream,
            "--key-file",
            key_file,
            "--concurrency",
            str(concurrency),
            "--rpm",
            str(rpm),
            "--log",
            str(jobs / "model_proxy.jsonl"),
        ]
        with (jobs / "model_proxy.log").open("ab") as log:
            proc = subprocess.Popen(
                proxy_cmd,
                stdout=log,
                stderr=log,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        for _ in range(30):
            current = health(url)
            if current or proc.poll() is not None:
                break
            time.sleep(1)
        if proc.poll() is not None or not current or current.get("runtime_identity") != identity:
            if proc.poll() is None:
                proc.terminate()
            raise ValueError("Proxy startup failed. Check model_proxy.log")
        with snapshot.open("x") as f:
            json.dump(manifest, f, indent=2)
        print("Effective configuration: " + json.dumps(config.public()), flush=True)
        print(f"Configuration snapshot: {snapshot}", flush=True)
        child_env = dict(os.environ)
        for key in list(child_env):
            if key.startswith(
                ("ANTHROPIC_", "OPENAI_", "CODEX_", "CLAUDE_CODE_", "OPENCODE_")
            ) or key in {
                "MAX_THINKING_TOKENS",
                "DISABLE_COMPACT",
                "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE",
                "ALGOENG_API_KEY",
            }:
                child_env.pop(key, None)
        return subprocess.run(command, env=child_env, check=False).returncode
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        print(f"agent_run: {exc}", file=sys.stderr)
        return 2
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    os.environ.pop("ALGOENG_API_KEY", None)
    env_file = Path(os.environ.get("ALGOENG_ENV_FILE", HERE.parent / ".env")).resolve()
    if not env_file.is_file():
        sys.exit("Create .env from .env.example or set ALGOENG_ENV_FILE")
    for key, value in dotenv_values(env_file, interpolate=False).items():
        if key.startswith("ALGOENG_") and key != "ALGOENG_API_KEY" and value is not None:
            os.environ[key] = value
    os.environ["ALGOENG_ENV_FILE"] = str(env_file)
    raise SystemExit(main())
