"""Host CPU topology and exclusive physical-core leases.

Allocation unit is a physical core. A sandbox's cpuset is the whole core (all SMT siblings) while
its CPU quota stays at the task's `cpus` (1), so no two sandboxes ever share a physical core.
Inside, the task harness pins the timed solver with `taskset` to the last CPU of its affinity
(the higher sibling); the harness itself (memory sampler, judge) runs on the other sibling.
Giving the container both siblings is also required by tasks whose solver refuses to start on a
single visible CPU (alenex2026_013: MT-KaHyPar reads the cgroup cpuset via hwloc and needs >= 2;
in the tasks' reference setup the container sees all host CPUs and only the solver is taskset).

Leases are `flock`s on one file per core under `lease_dir`. They work across Harbor processes and
are released by the kernel if the holder dies. Before handing out a core, the cpusets of running
Docker containers are checked as well, so a container orphaned by a crashed Harbor process is
not doubled up on.

CLI:
  python -m algoeng_harness.cpus slots  [--host-cpus 0-1]   number of allocatable cores
  python -m algoeng_harness.cpus status [--host-cpus 0-1] [--lease-dir DIR]
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

SYS_CPU = Path("/sys/devices/system/cpu")
DEFAULT_LEASE_DIR = "/tmp/algoeng-cpu-leases"
DEFAULT_HOST_CPUS = "0"


def require_healthy_pool(lease_dir: str | Path) -> None:
    if any(Path(lease_dir).glob("quarantine-*.json")):
        raise RuntimeError(
            "Resource pool quarantined after unconfirmed container shutdown; inspect quarantine records before resuming"
        )


def parse_cpu_list(text: str) -> set[int]:
    """'0-3,8,10-11' -> {0, 1, 2, 3, 8, 10, 11}."""
    cpus: set[int] = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def format_cpu_list(cpus) -> str:
    return ",".join(str(c) for c in sorted(cpus))


def physical_cores() -> list[tuple[int, ...]]:
    """Online logical CPUs grouped by physical core, sorted by lowest CPU number."""
    online = parse_cpu_list((SYS_CPU / "online").read_text())
    cores: set[tuple[int, ...]] = set()
    for cpu in online:
        sib = SYS_CPU / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        group = parse_cpu_list(sib.read_text()) & online if sib.exists() else {cpu}
        cores.add(tuple(sorted(group)))
    return sorted(cores)


def allocatable_cores(host_cpus: str = DEFAULT_HOST_CPUS) -> list[tuple[int, ...]]:
    """Physical cores that contain none of the CPUs reserved for the host."""
    reserved = parse_cpu_list(host_cpus)
    return [core for core in physical_cores() if not reserved.intersection(core)]


def docker_container_cpusets() -> dict[str, str]:
    """Running container name -> its cpuset ('' if unpinned). Best effort."""
    try:
        ids = subprocess.run(
            ["docker", "ps", "-q"], capture_output=True, text=True, timeout=30, check=True
        ).stdout.split()
        if not ids:
            return {}
        out = subprocess.run(
            ["docker", "inspect", "--format", "{{.Name}}\t{{.HostConfig.CpusetCpus}}", *ids],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    result = {}
    for line in out.splitlines():
        name, _, cpuset = line.partition("\t")
        result[name.lstrip("/")] = cpuset.strip()
    return result


@dataclass
class CoreLease:
    core: tuple[int, ...]
    cpu: int  # lowest sibling (for logs)
    owner: str
    path: Path
    _fd: int | None = field(default=None, repr=False)

    @property
    def cpuset(self) -> str:
        """The whole physical core: all SMT siblings."""
        return format_cpu_list(self.core)

    @property
    def held(self) -> bool:
        return self._fd is not None

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            os.ftruncate(self._fd, 0)
        except OSError:
            pass
        os.close(self._fd)  # closing the descriptor drops the flock
        self._fd = None


def _lock_path(lease_dir: Path, core: tuple[int, ...]) -> Path:
    return lease_dir / f"core-{core[0]:03d}.lock"


def try_acquire(
    lease_dir: str | Path,
    cores: list[tuple[int, ...]],
    owner: str,
    busy_cpus: set[int] = frozenset(),
) -> CoreLease | None:
    lease_dir = Path(lease_dir)
    lease_dir.mkdir(parents=True, exist_ok=True)
    require_healthy_pool(lease_dir)
    for core in cores:
        if busy_cpus.intersection(core):
            continue
        path = _lock_path(lease_dir, core)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        info = {
            "owner": owner,
            "pid": os.getpid(),
            "cpu": core[0],
            "core": list(core),
            "since": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        os.ftruncate(fd, 0)
        os.pwrite(fd, (json.dumps(info) + "\n").encode(), 0)
        return CoreLease(core=core, cpu=core[0], owner=owner, path=path, _fd=fd)
    return None


async def acquire(
    lease_dir: str | Path,
    cores: list[tuple[int, ...]],
    owner: str,
    timeout_sec: float,
    poll_sec: float = 2.0,
    logger=None,
) -> CoreLease:
    """Wait until a core is free. Raises TimeoutError after `timeout_sec`."""
    deadline = time.monotonic() + timeout_sec
    warned = False
    while True:
        cpusets = await asyncio.to_thread(docker_container_cpusets)
        busy: set[int] = set()
        for cs in cpusets.values():
            if cs:
                busy |= parse_cpu_list(cs)
        lease = try_acquire(lease_dir, cores, owner, busy)
        if lease is not None:
            return lease
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"no free physical core for {owner} after {timeout_sec:.0f}s "
                f"(pool: {len(cores)} cores; lower --n-concurrent)"
            )
        if not warned and logger is not None:
            logger.warning(f"all {len(cores)} pinned cores are busy; {owner} is waiting")
            warned = True
        await asyncio.sleep(poll_sec)


def lease_status(lease_dir: str | Path, cores: list[tuple[int, ...]]) -> list[dict]:
    lease_dir = Path(lease_dir)
    rows = []
    for core in cores:
        path = _lock_path(lease_dir, core)
        row = {"core": list(core), "cpu": core[0], "held": False}
        if path.exists():
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                row["held"] = True
                try:
                    row.update(json.loads(path.read_text() or "{}"))
                except ValueError:
                    pass
            finally:
                os.close(fd)
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m algoeng_harness.cpus")
    ap.add_argument("command", choices=["slots", "status"])
    ap.add_argument("--host-cpus", default=DEFAULT_HOST_CPUS)
    ap.add_argument("--lease-dir", default=DEFAULT_LEASE_DIR)
    args = ap.parse_args()
    cores = allocatable_cores(args.host_cpus)
    if args.command == "slots":
        print(len(cores))
        return
    for row in lease_status(args.lease_dir, cores):
        state = (
            f"{row.get('owner')} (pid {row.get('pid')}, since {row.get('since')})"
            if row["held"]
            else "free"
        )
        print(f"core {format_cpu_list(row['core']):>7}  cpu {row['cpu']:>3}  {state}")
    unpinned = [n for n, cs in docker_container_cpusets().items() if not cs]
    if unpinned:
        print(
            f"WARNING: running containers without a cpuset (may disturb measurements): {', '.join(unpinned)}"
        )


if __name__ == "__main__":
    main()
