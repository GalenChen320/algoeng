"""Harbor Docker environment that pins each sandbox to its own physical core.

Use with Harbor:  -e algoeng_harness.environment:PinnedDockerEnvironment  (see harness/run.sh)

Harbor creates the agent environment and the separate verifier environment from the same
environment config, so both phases of a trial go through this class. In "separate" verifier mode
the agent environment is stopped before the verifier environment starts, so a trial holds at
most one core at a time and `--n-concurrent <= number of allocatable cores` never waits.

What it adds on top of DockerEnvironment:
  * start(): lease one free physical core (cpus.py), put `cpuset: <both siblings>` into the
    resource compose override next to Harbor's own `cpus` (1) / `mem_limit`, and after the
    container is up check that the container really sees exactly that core; stop(): release.
  * The task's verifier harness (tests/harness.py) `taskset`s the solver to the last CPU of the
    container's affinity, i.e. one sibling of the leased core.
  * Uses the image prebuilt by harness/prebuild.py (tag algoeng/<task>:<content hash>) instead of
    building during the run: a `docker build` is not confined by any cpuset and would disturb
    sandboxes being timed on other cores.
  * Appends one record per environment to <trial_dir>/cpu_pinning.jsonl.
  * The egress-control sidecar Harbor adds for network_mode = no-network is pinned to host_cpus.
  * Fixes two bugs of Harbor's artifact collection (`download_dir_with_exclusions`) that break the
    separate verifier even for an unmodified workspace:
      - GNU tar `--exclude=build` is unanchored and also drops e.g. /app/adapter/build; the
        task.toml patterns are meant relative to the artifact root, so they are anchored here;
      - extraction used tarfile's `data` filter, which aborts on any absolute symlink inside the
        workspace (alenex2025_014 ships one) and leaves a partial copy; `tar` filter is used
        instead (still refuses members/links that would be written outside the target).

Environment kwargs (--ek key=value):
  host_cpus            CPUs reserved for the host; their physical cores are never leased (0)
  lease_dir            directory of the lease lock files (/tmp/algoeng-cpu-leases)
  acquire_timeout_sec  how long start() waits for memory + a free core (1500; must stay below
                       Harbor's environment start timeout, 1800 s for these tasks)
  require_prebuilt     fail if the prebuilt image is missing instead of building (true)
  mem_budget_mb        total memory all sandboxes may reserve (host MemTotal - 8 GB)
  mem_estimates        JSON {task: mb} to reserve instead of the declared memory_mb (memory.py)
  cgroup_parent        optional parent cgroup for each Docker container
"""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import subprocess
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

from harbor.environments.docker.docker import (
    DockerEnvironment,
    _sanitize_docker_compose_project_name,
)

from algoeng_harness import memory
from algoeng_harness.cpus import (
    DEFAULT_HOST_CPUS,
    DEFAULT_LEASE_DIR,
    CoreLease,
    acquire,
    allocatable_cores,
    format_cpu_list,
    parse_cpu_list,
)
from algoeng_harness.images import image_exists, image_tag


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


class PinnedDockerEnvironment(DockerEnvironment):
    def __init__(
        self,
        environment_dir,
        environment_name,
        session_id,
        trial_paths,
        task_env_config,
        *args,
        host_cpus: str = DEFAULT_HOST_CPUS,
        lease_dir: str = DEFAULT_LEASE_DIR,
        acquire_timeout_sec: float = 1500,
        require_prebuilt: bool | str = True,
        mem_budget_mb: int | str | None = None,
        mem_estimates: str | None = None,
        cgroup_parent: str = "",
        freeze_submission: bool | str = False,
        image_id: str | None = None,
        **kwargs,
    ):
        self._freeze_submission = _as_bool(freeze_submission)
        self._submission_capture = None
        self._submission_attempted = False
        self._submission_started = False
        self._task_dir = Path(environment_dir).resolve().parent
        self._trial_dir = Path(trial_paths.trial_dir)
        self._image_id = image_id
        if image_id:
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) or not image_exists(image_id):
                raise RuntimeError(
                    "Frozen submission image is missing or invalid; rebuilding is not allowed"
                )
            task_env_config = task_env_config.model_copy(update={"docker_image": image_id})
        self._host_cpus = str(host_cpus)
        self._cgroup_parent = str(cgroup_parent or "")
        self._lease_dir = str(lease_dir)
        self._acquire_timeout_sec = float(acquire_timeout_sec)
        self._mem_budget_mb = (
            int(mem_budget_mb) if mem_budget_mb else memory.host_memory_mb() - 8192
        )
        self._mem_estimates_path = mem_estimates or None
        self._mem_reserved_mb = 0
        self._task_name = Path(environment_dir).resolve().parent.name
        self._lease: CoreLease | None = None
        self._pinning_log = Path(trial_paths.trial_dir) / "cpu_pinning.jsonl"
        self._prebuilt_tag: str | None = None

        if not task_env_config.docker_image:
            tag = image_tag(Path(environment_dir))
            if image_exists(tag):
                task_env_config = task_env_config.model_copy(update={"docker_image": tag})
                self._prebuilt_tag = tag
            elif _as_bool(require_prebuilt):
                raise RuntimeError(
                    f"prebuilt image {tag} for {environment_name} not found; run "
                    f"`python harness/prebuild.py` first (or pass --ek require_prebuilt=false)"
                )

        if self._freeze_submission:
            if not task_env_config.docker_image:
                raise RuntimeError("Submission capture requires a prebuilt image")
            self._image_id = subprocess.check_output(
                ["docker", "image", "inspect", "--format", "{{.Id}}", task_env_config.docker_image],
                text=True,
                timeout=60,
            ).strip()
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", self._image_id):
                raise RuntimeError("Cannot resolve submission image ID")
            task_env_config = task_env_config.model_copy(update={"docker_image": self._image_id})
        super().__init__(
            environment_dir,
            environment_name,
            session_id,
            trial_paths,
            task_env_config,
            *args,
            **kwargs,
        )

        cpus = self._effective_cpus
        if cpus is None or float(cpus) != 1.0:
            raise ValueError(
                f"{environment_name}: PinnedDockerEnvironment only supports "
                f"single-core tasks, got cpus={cpus}"
            )

    @property
    def _phase(self) -> str:
        return "verifier" if "__verifier__" in self.session_id else "agent"

    def _record(self, event: str, **extra) -> None:
        if self._lease is None:
            return
        row = {
            "event": event,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "phase": self._phase,
            "session_id": self.session_id,
            "cpu": self._lease.cpu,
            "core": format_cpu_list(self._lease.core),
            "image": self._prebuilt_tag,
            **extra,
        }
        try:
            self._pinning_log.parent.mkdir(parents=True, exist_ok=True)
            with self._pinning_log.open("a") as f:
                f.write(json.dumps(row) + "\n")
        except OSError as e:
            self.logger.warning(f"could not write {self._pinning_log}: {e}")

    def _release(self) -> None:
        if self._lease is not None and self._lease.held:
            self._record("release")
            self._lease.release()
        self._lease = None

    async def _write_resources_compose_file(self) -> Path:
        path = await super()._write_resources_compose_file()
        if self._lease is None:
            raise RuntimeError("resource compose file requested before a core was leased")
        doc = json.loads(path.read_text())
        services = doc.setdefault("services", {})
        main = services.setdefault("main", {})
        main["cpuset"] = self._lease.cpuset
        if self._cgroup_parent:
            main["cgroup_parent"] = self._cgroup_parent
        if self._enable_egress_control:
            # The egress sidecar is idle but health-checked every second; keep it off the
            # measurement cores.
            services.setdefault(self._EGRESS_CONTROL_SERVICE_NAME, {})["cpuset"] = format_cpu_list(
                parse_cpu_list(self._host_cpus)
            )
        path.write_text(json.dumps(doc, indent=2))
        return path

    async def _verify_pinning(self) -> None:
        res = await self.exec("grep '^Cpus_allowed_list' /proc/self/status", timeout_sec=60)
        text = (res.stdout or "").partition(":")[2].strip()
        got = parse_cpu_list(text) if text else set()
        if got != set(self._lease.core):
            raise RuntimeError(
                f"{self.session_id}: container CPU affinity is {text or '?'}, "
                f"expected {self._lease.cpuset} (rc={res.return_code}, "
                f"stderr={(res.stderr or '').strip()[-200:]})"
            )

    def _memory_reservation_mb(self) -> int:
        declared = int(self._effective_memory_mb or 0)
        if self._mem_estimates_path:
            try:
                est = json.loads(Path(self._mem_estimates_path).read_text())
            except (OSError, ValueError) as e:
                raise RuntimeError(f"cannot read mem_estimates {self._mem_estimates_path}: {e}")
            if self._task_name in est:
                return max(1, min(declared or 1 << 30, int(est[self._task_name])))
        return max(1, declared)

    async def _download_dir_with_exclusions_impl(
        self, *, source_dir: str, target_dir, exclude: list[str], service: str | None
    ) -> None:
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)
        patterns = []
        for p in exclude:
            p = p.strip()
            while p.startswith("./"):
                p = p[2:]
            p = p.strip("/")
            if p:
                patterns.append(f"--exclude={shlex.quote('./' + p)}")
        remote_tar = f"/tmp/.hb-transfer-{uuid.uuid4()}.tar.gz"
        res = await self.service_exec(
            f"tar czf {shlex.quote(remote_tar)} --anchored {' '.join(patterns)} "
            f"-C {shlex.quote(source_dir)} .",
            service=service,
            timeout_sec=600,
            user="root",
        )
        if res.return_code != 0:
            raise RuntimeError(
                f"Failed to create transfer archive for {source_dir!r} with code "
                f"{res.return_code}: {res.stderr or res.stdout or 'no output'}"
            )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                local_tar = Path(tmp) / "transfer.tar.gz"
                await self.service_download_file(
                    source_path=remote_tar, target_path=local_tar, service=service
                )

                def tar_filter(member, dest):
                    if member.isdev():
                        return None
                    return tarfile.tar_filter(member, dest)

                with tarfile.open(local_tar, "r:gz") as tf:
                    tf.extractall(path=target, filter=tar_filter)
        finally:
            cleanup = await self.service_exec(
                f"rm -f {shlex.quote(remote_tar)}", service=service, timeout_sec=120, user="root"
            )
            if cleanup.return_code != 0:
                self.logger.warning(f"Failed to remove transfer archive {remote_tar!r}")

    async def start(self, force_build: bool):
        if self._freeze_submission and self._phase == "agent":
            from .submission import prepare_capture

            self._submission_capture = await asyncio.to_thread(
                prepare_capture, self._task_dir, self._image_id
            )
        pool = allocatable_cores(self._host_cpus)
        if not pool:
            raise RuntimeError(f"no allocatable physical cores outside host_cpus={self._host_cpus}")
        admitted = getattr(self, "_evaluation_admitted", None)
        if admitted is not None:
            if (
                admitted != (self.session_id, self._memory_reservation_mb())
                or self._lease is None
                or not self._lease.held
                or self._lease.owner != self.session_id
                or self._lease.core not in pool
                or self._mem_reserved_mb != admitted[1]
                or self._freeze_submission
            ):
                raise RuntimeError("Invalid evaluation resource reservation")
            del self._evaluation_admitted
        else:
            self._mem_reserved_mb = self._memory_reservation_mb()
            await memory.reserve(
                self._lease_dir,
                self.session_id,
                self._mem_reserved_mb,
                self._mem_budget_mb,
                timeout_sec=self._acquire_timeout_sec,
                logger=self.logger,
            )
            try:
                if self._lease is None or not self._lease.held:
                    self._lease = await acquire(
                        self._lease_dir,
                        pool,
                        owner=self.session_id,
                        timeout_sec=self._acquire_timeout_sec,
                        logger=self.logger,
                    )
            except BaseException:
                memory.release(self._lease_dir, self.session_id)
                raise
        self.logger.info(
            f"{self.session_id} ({self._phase}): pinned to physical core "
            f"{self._lease.cpuset}, memory reserved {self._mem_reserved_mb} MB"
        )
        try:
            await super().start(force_build)
            await self._verify_pinning()
        except BaseException as e:
            self._record("start_failed", error=f"{type(e).__name__}: {e}"[:500])
            raise
        self._submission_started = True
        self._record("start", mem_reserved_mb=self._mem_reserved_mb, image_id=self._image_id)

    def _cleanup_record(self, value):
        path = self._trial_dir / f"cleanup-{self._phase}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value) + "\n")
        temporary.replace(path)

    async def _confirm_stopped(self):
        project = _sanitize_docker_compose_project_name(self.session_id)
        query = [
            "docker",
            "ps",
            "--no-trunc",
            "--filter",
            f"label=com.docker.compose.project={project}",
            "--format",
            "{{.ID}}",
        ]
        running = (
            await asyncio.to_thread(subprocess.check_output, query, text=True, timeout=30)
        ).split()
        if running:
            if not all(re.fullmatch(r"[0-9a-f]{64}", cid) for cid in running):
                raise RuntimeError("Invalid container IDs in cleanup response")
            await asyncio.to_thread(
                subprocess.run,
                ["docker", "kill", *running],
                capture_output=True,
                text=True,
                timeout=60,
            )
            remaining = (
                await asyncio.to_thread(subprocess.check_output, query, text=True, timeout=30)
            ).split()
            if remaining:
                raise RuntimeError(
                    f"Container shutdown unconfirmed for {project}; resources quarantined"
                )
        self._cleanup_record({"state": "stopped", "project": project, "forced_stop": bool(running)})

    async def stop(self, delete: bool):
        stopped = False
        try:
            try:
                await super().stop(delete)
            finally:
                try:
                    await self._confirm_stopped()
                    stopped = True
                except BaseException as exc:
                    project = _sanitize_docker_compose_project_name(self.session_id)
                    record = {
                        "state": "failed",
                        "project": project,
                        "error": str(exc),
                        "session_id": self.session_id,
                        "trial_dir": str(self._trial_dir),
                    }
                    quarantine = Path(self._lease_dir) / f"quarantine-{project}.json"
                    quarantine.parent.mkdir(parents=True, exist_ok=True)
                    quarantine.write_text(json.dumps(record) + "\n")
                    self._cleanup_record(record)
                    raise
            if (
                self._freeze_submission
                and self._phase == "agent"
                and not self._submission_attempted
            ):
                self._submission_attempted = True
                try:
                    if not self._submission_started or self._submission_capture is None:
                        raise RuntimeError(
                            "Agent environment never started; no complete submission to freeze"
                        )
                    from .submission import freeze_submission

                    await asyncio.to_thread(
                        freeze_submission, self._trial_dir, self._task_dir, self._submission_capture
                    )
                except Exception as exc:
                    path = self._trial_dir / "submission-status.json"
                    path.write_text(
                        json.dumps(
                            {
                                "state": "failed",
                                "error": str(exc),
                                "evaluation_status": "not_available",
                            }
                        )
                        + "\n"
                    )
                    raise
        finally:
            if stopped:
                self._release()
                memory.release(self._lease_dir, self.session_id)
