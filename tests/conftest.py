"""Pytest configuration with adaptive multi-core execution and 1-core / serial fallback."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def _effective_cpu_count() -> int:
    """Return usable CPU cores, respecting process affinity and Linux cgroup limits."""
    cpus = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            cpus = min(cpus, len(os.sched_getaffinity(0)))
        except OSError:
            pass

    # Respect container CPU quotas (e.g. Docker --cpus=1) where os.cpu_count() sees host cores
    cgroup_v2 = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_v2.exists():
        try:
            parts = cgroup_v2.read_text(encoding="utf-8").split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if period > 0:
                    cpus = min(cpus, max(1, quota // period))
        except (OSError, ValueError):
            pass
    else:
        quota_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        period_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if quota_p.exists() and period_p.exists():
            try:
                quota = int(quota_p.read_text(encoding="utf-8").strip())
                period = int(period_p.read_text(encoding="utf-8").strip())
                if quota > 0 and period > 0:
                    cpus = min(cpus, max(1, quota // period))
            except (OSError, ValueError):
                pass

    return max(1, cpus)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Enable pytest-xdist on multi-core hosts; fall back cleanly on 1-core or minimal envs."""
    try:
        if os.environ.get("YUBI_PYTEST_SERIAL", "").lower() in ("1", "true", "yes"):
            return
        if os.environ.get("PYTEST_XDIST_WORKER") or hasattr(config, "workerinput"):
            return
        if not config.pluginmanager.hasplugin("xdist"):
            return
        if config.getvalue("collectonly") or config.getoption("usepdb", False):
            return
        if config.getoption("capture", None) == "no":
            return
        if config.getoption("numprocesses", None) is not None:
            return
        if config.getoption("tx", None) or config.getoption("dist", "no") != "no":
            return

        cores = _effective_cpu_count()
        if cores <= 1:
            return

        workers = min(cores, 4)
        config.option.numprocesses = workers
        config.option.dist = "worksteal"
        config.option.tx = ["popen"] * workers
        if getattr(config.option, "maxschedchunk", None) is None:
            config.option.maxschedchunk = 1
    except Exception:
        # Never break pytest startup if any environment/plugin check raises
        return
