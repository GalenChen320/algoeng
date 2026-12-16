#!/usr/bin/env python3
"""Evaluate frozen submissions without running an agent or connecting a model.

python harness/evaluate.py RUN_OR_TRIAL --check
python harness/evaluate.py RUN_OR_TRIAL --output .algoeng/runs/evaluations/batch-001 --rounds 3
Each --output must be new. No existing submission or evaluation is overwritten.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from contextlib import ExitStack, asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from algoeng_harness import memory
from algoeng_harness.cpus import (
    allocatable_cores,
    parse_cpu_list,
    require_healthy_pool,
    try_acquire,
)
from algoeng_harness.environment import PinnedDockerEnvironment
from algoeng_harness.images import image_exists
from algoeng_harness.submission import materialize_submission, validate_submission
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.task import Task
from harbor.models.trial.config import TrialConfig
from harbor.tasks.client import TaskDownloadResult
from harbor.trial.errors import EnvironmentStartTimeoutError
from harbor.trial.regrade import RegradeTrial

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def discover(source: Path) -> list[Path]:
    source = source.resolve()
    if (source / "manifest.json").is_file() and (source / "payload.tar").is_file():
        return [source]
    if (
        (source / "submission").is_dir()
        or (source / "config.json").is_file()
        and "__" in source.name
    ):
        return [source / "submission"]
    if not source.is_dir():
        raise ValueError("Source must be a submission, trial, or job directory")
    trials = [
        p
        for p in sorted(source.iterdir())
        if p.is_dir()
        and (
            (p / "config.json").is_file()
            or (p / "result.json").is_file()
            or (p / "submission").is_dir()
        )
    ]
    if not trials:
        raise ValueError(
            "No trial submissions found; legacy jobs must be explicitly imported, not silently re-frozen"
        )
    result = source / "result.json"
    if result.exists():
        expected = json.loads(result.read_text()).get("n_total_trials")
        if expected is not None and len(trials) != expected:
            raise ValueError(
                f"Job is incomplete: expected {expected} trial directories, found {len(trials)}"
            )
    return [p / "submission" for p in trials]


class FrozenArtifactUploader:
    """Preserve recorded symlinks and executable modes; never dereference host links."""

    def __init__(self, frozen_root: Path, entries: list[dict]):
        self.root = frozen_root
        self.entries = entries

    async def upload_artifacts(self, target_env, artifacts_dir, **kwargs):
        for entry in self.entries:
            if entry["source"] not in {"/app", "/logs/artifacts"} or entry.get("service") not in (
                None,
                "main",
            ):
                raise ValueError("Unsupported artifact destination or service")
            source = self.root / entry["destination"]
            target = entry["source"]
            if (
                entry["status"] not in {"ok", "empty"}
                or target == "/app"
                and entry["status"] != "ok"
            ):
                raise ValueError("Incomplete artifact collection")
            if entry["status"] == "empty":
                cleared = await target_env.empty_dirs([target], chmod=True)
                if cleared is None or cleared.return_code != 0:
                    raise RuntimeError(f"Cannot clear frozen artifact destination: {target}")
                continue
            if not source.is_dir() or source.is_symlink():
                raise ValueError(f"Missing recorded artifact directory: {target}")
            with tempfile.TemporaryDirectory(
                dir=artifacts_dir.parent, prefix=".upload-"
            ) as temporary:
                archive = Path(temporary) / "artifact.tar"
                await asyncio.to_thread(self._pack, source, archive)
                remote = "/tmp/.algoeng-evaluation-" + uuid.uuid4().hex + ".tar"
                try:
                    await target_env.upload_file(source_path=archive, target_path=remote)
                    cleared = await target_env.empty_dirs([target], chmod=True)
                    if cleared is None or cleared.return_code != 0:
                        raise RuntimeError(f"Cannot clear frozen artifact destination: {target}")
                    result = await target_env.service_exec(
                        f"tar xf {shlex.quote(remote)} --no-same-owner --same-permissions -C {shlex.quote(target)}",
                        service="main",
                        user="root",
                        timeout_sec=600,
                    )
                    if result.return_code != 0:
                        raise RuntimeError(
                            "Frozen artifact extraction failed: "
                            + str(result.stderr or result.stdout)[-500:]
                        )
                finally:
                    await target_env.service_exec(
                        f"rm -f {shlex.quote(remote)}", service="main", user="root", timeout_sec=60
                    )

    @staticmethod
    def _pack(source, archive):
        with tarfile.open(archive, "w", dereference=False) as tar:
            tar.add(source, arcname=".", recursive=True)


async def settle(task):
    """Finish owned background work before propagating cancellation."""
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception:
            break
    if cancelled is not None:
        if not task.cancelled():
            task.exception()
        raise cancelled
    return task.result()


class EvaluationAdmission:
    """FIFO within one batch; hold real shared reservations before starting Docker."""

    def __init__(self, poll_sec=2):
        self.queue = asyncio.Lock()
        self.poll_sec = poll_sec

    @staticmethod
    def release_unstarted(env):
        try:
            env._release()
        finally:
            memory.release(env._lease_dir, env.session_id)
            if hasattr(env, "_evaluation_admitted"):
                del env._evaluation_admitted

    @staticmethod
    def try_reserve(env):
        require_healthy_pool(env._lease_dir)
        pool = allocatable_cores(env._host_cpus)
        if not pool:
            raise ValueError("No allocatable physical cores for evaluation")
        amount = env._memory_reservation_mb()
        if amount > env._mem_budget_mb:
            raise ValueError("Evaluation memory request exceeds the resource pool budget")
        if memory.host_available_mb() < amount + 4096:
            return False
        ids = subprocess.run(
            ["docker", "ps", "-q"], capture_output=True, text=True, check=True, timeout=30
        ).stdout.split()
        busy = set()
        if ids:
            inspected = subprocess.run(
                ["docker", "inspect", "--format", "{{.HostConfig.CpusetCpus}}", *ids],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if inspected.returncode:
                current = subprocess.run(
                    ["docker", "ps", "-q"], capture_output=True, text=True, check=True, timeout=30
                ).stdout.split()
                errors = inspected.stderr.strip().splitlines()
                if (
                    set(ids) - set(current)
                    and errors
                    and all(
                        "No such object:" in line or "No such container:" in line for line in errors
                    )
                ):
                    return False
                raise RuntimeError("Cannot inspect active containers for evaluation admission")
            cpusets = inspected.stdout.splitlines()
            if len(cpusets) != len(ids) or any(not cpuset.strip() for cpuset in cpusets):
                raise RuntimeError("Cannot safely admit evaluation alongside unpinned containers")
            for cpuset in cpusets:
                busy.update(parse_cpu_list(cpuset))
        if not memory.try_reserve(env._lease_dir, env.session_id, amount, env._mem_budget_mb):
            return False
        env._mem_reserved_mb = amount
        try:
            env._lease = try_acquire(env._lease_dir, pool, env.session_id, busy)
            return env._lease is not None
        finally:
            if env._lease is None:
                memory.release(env._lease_dir, env.session_id)

    async def acquire(self, env):
        if not isinstance(env, PinnedDockerEnvironment) or env._lease is not None:
            raise ValueError("Evaluation admission requires an unstarted pinned environment")
        async with self.queue:
            try:
                while True:
                    operation = asyncio.create_task(asyncio.to_thread(self.try_reserve, env))
                    if await settle(operation):
                        env._evaluation_admitted = (env.session_id, env._mem_reserved_mb)
                        return
                    await asyncio.sleep(self.poll_sec)
            except BaseException:
                await settle(asyncio.create_task(asyncio.to_thread(self.release_unstarted, env)))
                raise


class FrozenEvaluationTrial(RegradeTrial):
    """Verifier-only replay with resource waiting outside Harbor's startup timeout."""

    def __init__(self, config, *, task, frozen_root, manifest, admission=None, on_phase=None):
        self.frozen_root = frozen_root
        self.submission_manifest = manifest
        self.admission = admission or EvaluationAdmission()
        self.on_phase = on_phase or (lambda **values: None)
        super().__init__(
            config,
            _task=task,
            _task_download_result=TaskDownloadResult(
                path=task.task_dir, download_time_sec=0, cached=True
            ),
            _source_trial_dir=frozen_root,
        )

    async def _prepare(self):
        if self.config.verifier.disable or self.task.has_steps:
            raise ValueError("Frozen evaluation requires an enabled, single-step verifier")
        self._artifact_handler = FrozenArtifactUploader(
            self.frozen_root, self.submission_manifest["artifact_entries"]
        )

    @asynccontextmanager
    async def _separate_verifier_env(self, definition, *, key, plan):
        if plan.verifier_env_baseline is None:
            raise RuntimeError("Separate verifier requires a baseline network policy")
        env = EnvironmentFactory.create_environment_from_config(
            config=self.config.environment.model_copy(update={"extra_docker_compose": []}),
            stream=False,
            environment_dir=definition.directory,
            enable_environment_dir_upload=not definition.bundled_tests,
            environment_name=self.task.short_name,
            session_id=self._separate_verifier_session_id(key),
            trial_paths=self.paths,
            task_env_config=definition.config,
            logger=self.logger,
            auto_mounts=self._verifier_env_mounts(definition.config),
            network_policy=plan.verifier_env_baseline,
            phase_network_policies=[plan.verifier_phase],
        )
        env.context_id = self._id
        self._validate_separate_verifier_env_policies(env, plan=plan)
        queued = time.monotonic()
        self.on_phase(phase="waiting_resources", resource_wait_started_at=now())
        await self.admission.acquire(env)
        start_attempted = False
        try:
            self.on_phase(phase="starting_verifier", resource_wait_sec=time.monotonic() - queued)
            start_attempted = True
            timeout_scope = asyncio.timeout(self._environment_build_timeout_sec)
            try:
                async with timeout_scope:
                    await env.start(force_build=False)
            except asyncio.TimeoutError as exc:
                if timeout_scope.expired():
                    raise EnvironmentStartTimeoutError(
                        f"Verifier environment start timed out after {self._environment_build_timeout_sec} seconds"
                    ) from exc
                raise EnvironmentStartTimeoutError(
                    f"Verifier environment failed to start: {exc}"
                ) from exc
            self.on_phase(phase="verifying")
            yield env
        finally:
            if start_attempted:
                await settle(asyncio.create_task(env.stop(delete=self.config.environment.delete)))
            else:
                await settle(
                    asyncio.create_task(asyncio.to_thread(self.admission.release_unstarted, env))
                )


def trial_config(manifest, task_path, output, trial_name, host_cpus, rounds):
    verifier = {"import_path": "algoeng_harness.verifier:AlgoEngVerifier", "disable": False}
    if rounds is not None:
        verifier["env"] = {"ALGOENG_ROUNDS": str(rounds)}
    return TrialConfig.model_validate(
        {
            "task": {"path": str(task_path)},
            "trial_name": trial_name,
            "trials_dir": str(output),
            "environment_build_timeout_multiplier": 4,
            "agent": {"name": "nop"},
            "environment": {
                "import_path": "algoeng_harness.environment:PinnedDockerEnvironment",
                "delete": True,
                "kwargs": {
                    "host_cpus": host_cpus,
                    "image_id": manifest["image_id"],
                    "freeze_submission": False,
                    "acquire_timeout_sec": 6900,
                },
            },
            "verifier": verifier,
            "source_trial": {"action": "regrade", "type": "local", "path": str(task_path.parent)},
        }
    )


async def evaluate_one(source, output, index, host_cpus, rounds, *, admission=None, on_update=None):
    row = {
        "submission": str(source),
        "state": "running",
        "started_at": now(),
        "reward": None,
        "phase": "preparing",
    }

    def progress(**values):
        row.update(values)
        if on_update:
            on_update(row)

    progress()
    manifest = None
    trial_dir = None
    try:
        manifest = await asyncio.to_thread(validate_submission, source)
        row.update(
            submission_id=manifest["submission_id"],
            task=manifest["task_name"],
            source_trial=manifest["source_trial"],
            image_id=manifest["image_id"],
        )
        if not image_exists(manifest["image_id"]):
            raise RuntimeError(
                "Frozen image is unavailable; no automatic rebuild or pull is allowed"
            )
        name = manifest["task_short_name"] + "__" + uuid.uuid4().hex[:8]
        trial_dir = output / name
        with tempfile.TemporaryDirectory(dir=output, prefix=f".replay-{index}-") as temporary:
            root = Path(temporary) / "frozen"
            await asyncio.to_thread(materialize_submission, source, root)
            task = Task(root / "task")
            if task.name != manifest["task_name"]:
                raise ValueError("Frozen task identity mismatch")
            config = trial_config(manifest, task.task_dir, output, name, host_cpus, rounds)
            trial = FrozenEvaluationTrial(
                config,
                task=task,
                frozen_root=root,
                manifest=manifest,
                admission=admission,
                on_phase=progress,
            )
            result = await trial.run()
            progress(phase="finalizing")
            rewards = result.verifier_result.rewards if result.verifier_result else None
            cleanup_path = trial_dir / "cleanup-verifier.json"
            cleanup = json.loads(cleanup_path.read_text()) if cleanup_path.exists() else {}
            if cleanup.get("state") != "stopped" and rewards is not None:
                row["observed_rewards"] = rewards
                row["cleanup_error"] = cleanup.get("error", "Verifier shutdown was not confirmed")
                rewards = None
            row.update(
                state="completed" if rewards is not None else "infrastructure_failed",
                trial=name,
                rewards=rewards,
                reward=(rewards or {}).get("reward"),
                correct=(rewards or {}).get("correct"),
                exception_type=result.exception_info.exception_type
                if result.exception_info
                else None,
            )
            source_result = Path(manifest["source_trial"]) / "result.json"
            try:
                if source_result.is_file():
                    original = json.loads(source_result.read_text())
                    row["source_agent_end"] = {
                        "timing": original.get("agent_execution"),
                        "exception_type": (original.get("exception_info") or {}).get(
                            "exception_type"
                        ),
                    }
            except (OSError, ValueError, TypeError, AttributeError):
                row["source_metadata_warning"] = (
                    "Original run metadata is unreadable; evaluation result is unaffected"
                )
            atomic_json(trial_dir / "evaluation.json", row)
        await asyncio.to_thread(validate_submission, source)
    except asyncio.CancelledError:
        row.update(state="cancelled", finished_at=now())
        if trial_dir and trial_dir.exists():
            atomic_json(trial_dir / "evaluation.json", row)
        raise
    except Exception as exc:
        row.update(state="infrastructure_failed", error=f"{type(exc).__name__}: {exc}", reward=None)
    row["finished_at"] = now()
    if trial_dir and trial_dir.exists():
        atomic_json(trial_dir / "evaluation.json", row)
    return row


async def evaluate_batch(sources, output, concurrency, host_cpus, rounds):
    if concurrency < 1:
        raise ValueError("Evaluation concurrency must be positive")
    semaphore = asyncio.Semaphore(concurrency)
    admission = EvaluationAdmission()
    rows = [{"submission": str(p), "state": "pending", "reward": None} for p in sources]
    started = now()
    framework_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            HERE / "algoeng_harness/environment.py",
            HERE / "algoeng_harness/verifier.py",
            HERE / "algoeng_harness/submission.py",
            HERE / "algoeng_harness/shared_submission.py",
            HERE / "algoeng_harness/memory.py",
            HERE / "algoeng_harness/cpus.py",
        )
    }

    def report():
        atomic_json(
            output / "evaluation.json",
            {
                "schema_version": 1,
                "started_at": started,
                "finished_at": now()
                if all(r["state"] not in {"pending", "running"} for r in rows)
                else None,
                "concurrency": concurrency,
                "rounds_override": rounds,
                "host": {
                    "hostname": platform.node(),
                    "kernel": platform.release(),
                    "host_cpus": host_cpus,
                },
                "harbor_version": importlib.metadata.version("harbor"),
                "framework_sha256": framework_hashes,
                "results": rows,
            },
        )

    async def run(index, source):
        def progress(row):
            rows[index] = dict(row)
            report()

        try:
            async with semaphore:
                rows[index]["state"] = "running"
                report()
                rows[index] = await evaluate_one(
                    source,
                    output,
                    index,
                    host_cpus,
                    rounds,
                    admission=admission,
                    on_update=progress,
                )
        except asyncio.CancelledError:
            rows[index].update(state="cancelled", finished_at=now())
            raise
        finally:
            report()

    report()
    workers = [asyncio.create_task(run(i, p)) for i, p in enumerate(sources)]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        for worker in workers:
            if not worker.done():
                worker.cancel()
        await settle(asyncio.gather(*workers, return_exceptions=True))
        raise
    return 1 if any(r["state"] != "completed" for r in rows) else 0


def discover_sources(roots):
    sources = [source for root in roots for source in discover(root)]
    identities = [source.resolve() for source in sources]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate submissions across evaluation sources")
    return sources


def metadata_hashes(sources):
    paths = set()
    for source in sources:
        for directory in (source, source.parent, source.parent.parent):
            paths.update(p for p in directory.glob("*.json") if p.is_file())
    result = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            result[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


async def run_cli_batch(sources, output, concurrency, host_cpus, rounds):
    owner = asyncio.current_task()
    loop = asyncio.get_running_loop()
    signalled = False

    def cancel_once():
        nonlocal signalled
        if not signalled:
            signalled = True
            owner.cancel()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, cancel_once)
    try:
        return await evaluate_batch(sources, output, concurrency, host_cpus, rounds)
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "source", type=Path, nargs="+", help="One or more frozen submissions, trials or jobs"
    )
    parser.add_argument("--output", type=Path, help="New evaluation batch directory; never reused")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate frozen submissions without running containers",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--expected-trials", type=int, help="Refuse to run if the discovered trial count differs"
    )
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--host-cpus", default="0")
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.concurrency <= 50 or args.rounds is not None and args.rounds < 1:
            raise ValueError("concurrency must be between 1 and 50 and rounds must be positive")
        sources = discover_sources(args.source)
        if args.expected_trials is not None and (
            args.expected_trials < 1 or len(sources) != args.expected_trials
        ):
            raise ValueError(f"Expected {args.expected_trials} submissions, found {len(sources)}")
        if args.check:
            checks = []
            for source in sources:
                try:
                    manifest = validate_submission(source)
                    if not image_exists(manifest["image_id"]):
                        raise ValueError("Frozen image missing")
                    checks.append(
                        {
                            "submission": str(source),
                            "state": "ready",
                            "id": manifest["submission_id"],
                        }
                    )
                except Exception as exc:
                    checks.append(
                        {"submission": str(source), "state": "unavailable", "error": str(exc)}
                    )
            print(json.dumps(checks, indent=2))
            return int(any(c["state"] != "ready" for c in checks))
        if args.output is None:
            raise ValueError("--output is required unless --check is used")
        output = args.output.resolve()
        for source_root in [p.resolve() for p in args.source] + [p.resolve() for p in sources]:
            if (
                output == source_root
                or output.is_relative_to(source_root)
                or source_root.is_relative_to(output)
            ):
                raise ValueError("Evaluation output must not overlap or contain the source")
        if args.concurrency > len(allocatable_cores(args.host_cpus)):
            raise ValueError("Requested evaluation concurrency exceeds available physical cores")
        if output.exists():
            raise FileExistsError("Evaluation output already exists")
        with ExitStack() as stack:
            global_lock = HERE.parent / ".algoeng/runs/.evaluation.lock"
            global_lock.parent.mkdir(parents=True, exist_ok=True)
            held = stack.enter_context(global_lock.open("a"))
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for job in sorted({p.parent.parent for p in sources if p.name == "submission"}):
                held = stack.enter_context(
                    (job.parent / ("." + job.name + ".writer.lock")).open("a")
                )
                fcntl.flock(held, fcntl.LOCK_SH | fcntl.LOCK_NB)
            original = metadata_hashes(sources)
            require_healthy_pool("/tmp/algoeng-cpu-leases")
            os.sched_setaffinity(0, parse_cpu_list(args.host_cpus))
            output.mkdir(parents=True, exist_ok=False)
            atomic_json(
                output / "sources.json",
                {
                    "created_at": now(),
                    "inputs": [str(p.resolve()) for p in args.source],
                    "sources": [str(p) for p in sources],
                    "count": len(sources),
                    "concurrency": args.concurrency,
                    "rounds_override": args.rounds,
                    "host_cpus": args.host_cpus,
                    "source_metadata_sha256": original,
                    "agent_outcome_filter": None,
                },
            )
            state = {
                "stage": "running",
                "started_at": now(),
                "pid": os.getpid(),
                "count": len(sources),
                "concurrency": args.concurrency,
            }
            atomic_json(output / "controller.json", state)
            try:
                rc = asyncio.run(
                    run_cli_batch(sources, output, args.concurrency, args.host_cpus, args.rounds)
                )
                state.update(stage="completed" if rc == 0 else "needs_review", exit_code=rc)
            except BaseException as exc:
                interrupted = isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError))
                state.update(
                    stage="interrupted" if interrupted else "failed",
                    error_type=type(exc).__name__,
                    exit_code=130 if interrupted else 2,
                )
                print(f"evaluate: {type(exc).__name__}", file=sys.stderr)
            finally:
                try:
                    state["source_metadata_unchanged"] = metadata_hashes(sources) == original
                except (OSError, ValueError):
                    state["source_metadata_unchanged"] = False
                if not state["source_metadata_unchanged"]:
                    state.update(stage="needs_review", exit_code=2)
                state["finished_at"] = now()
                atomic_json(output / "controller.json", state)
            return state["exit_code"]
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
