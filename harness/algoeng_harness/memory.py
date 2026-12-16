"""Host memory budget shared by all sandboxes (across Harbor processes).

Docker's `mem_limit` is only a cap; the host has no swap, so admitting more sandboxes than the
host can hold risks a global OOM in the middle of a measurement. Every sandbox therefore reserves
an amount of memory before it starts and releases it when it stops; start() waits while the
reservations would exceed the budget.

The amount reserved per task is its declared `memory_mb` limit (safe), or a value from an
estimates file (JSON {task_name: mb}) produced from measured peaks by harness/estimate_memory.py.

Ledger: <lease_dir>/memory.json, guarded by flock on <lease_dir>/memory.lock. Entries whose
owning process is gone are dropped, so a crashed Harbor process does not leak its reservations.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from .cpus import require_healthy_pool


def host_memory_mb() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("MemTotal not found in /proc/meminfo")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def _ledger(lease_dir: Path):
    lease_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(lease_dir / "memory.lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        path = lease_dir / "memory.json"
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = {}
        data = {k: v for k, v in data.items() if _alive(int(v.get("pid", 0)))}
        yield data
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, path)
    finally:
        os.close(fd)


def reserved_mb(lease_dir: str | Path) -> tuple[int, dict]:
    with _ledger(Path(lease_dir)) as data:
        snapshot = dict(data)
    return sum(int(v["mb"]) for v in snapshot.values()), snapshot


def host_available_mb() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


def try_reserve(
    lease_dir: str | Path, owner: str, mb: int, budget_mb: int, headroom_mb: int = 4096
) -> bool:
    """Admit if the reservations fit the budget AND the host really has mb + headroom free
    (the second check catches sandboxes using more than their estimate)."""
    require_healthy_pool(lease_dir)
    with _ledger(Path(lease_dir)) as data:
        if owner in data:
            return True
        used = sum(int(v["mb"]) for v in data.values())
        # a single sandbox larger than the whole budget may still run alone
        if data and (used + mb > budget_mb or host_available_mb() < mb + headroom_mb):
            return False
        data[owner] = {
            "mb": int(mb),
            "pid": os.getpid(),
            "since": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return True


def release(lease_dir: str | Path, owner: str) -> None:
    with _ledger(Path(lease_dir)) as data:
        data.pop(owner, None)


async def reserve(
    lease_dir: str | Path,
    owner: str,
    mb: int,
    budget_mb: int,
    timeout_sec: float,
    poll_sec: float = 2.0,
    logger=None,
) -> None:
    deadline = time.monotonic() + timeout_sec
    warned = False
    while not await asyncio.to_thread(try_reserve, lease_dir, owner, mb, budget_mb):
        if time.monotonic() >= deadline:
            used, _ = reserved_mb(lease_dir)
            raise TimeoutError(
                f"{owner}: could not reserve {mb} MB within {timeout_sec:.0f}s "
                f"(budget {budget_mb} MB, reserved {used} MB)"
            )
        if not warned and logger is not None:
            used, _ = reserved_mb(lease_dir)
            logger.info(f"{owner}: waiting for memory ({mb} MB; {used}/{budget_mb} MB reserved)")
            warned = True
        await asyncio.sleep(poll_sec)
