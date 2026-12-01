#!/usr/bin/env python3
"""Progressive CLI E2E Test Runner & Strict Zero-Skip Gate for Environmental Data Interpolator."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Pre-import environment bootstrap (MUST run before importing pytest or qgis)
# ---------------------------------------------------------------------------
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
E2E_DIR = Path(__file__).resolve().parent
SCRATCH_BASE = Path(tempfile.gettempdir()) / "edi_e2e_scratch"
XDG_RUNTIME = Path(tempfile.gettempdir()) / "edi_qgis_xdg"

E2E_TMP = SCRATCH_BASE / "e2e_tmp"
E2E_BASETEMP = SCRATCH_BASE / "e2e_basetemp"
E2E_QGIS_PROFILE = SCRATCH_BASE / "e2e_qgis_profile"
E2E_XDG_CONFIG = SCRATCH_BASE / "e2e_xdg_config"
E2E_XDG_CACHE = SCRATCH_BASE / "e2e_xdg_cache"
E2E_MPL_CONFIG = SCRATCH_BASE / "e2e_mpl_config"
E2E_PYTEST_CACHE = SCRATCH_BASE / "e2e_pytest_cache"


def _bootstrap_environment() -> None:
    for d in (
        SCRATCH_BASE,
        E2E_TMP,
        E2E_BASETEMP,
        E2E_QGIS_PROFILE,
        E2E_XDG_CONFIG,
        E2E_XDG_CACHE,
        E2E_MPL_CONFIG,
        E2E_PYTEST_CACHE,
    ):
        d.mkdir(parents=True, exist_ok=True)

    XDG_RUNTIME.mkdir(parents=True, exist_ok=True)
    os.chmod(XDG_RUNTIME, 0o700)

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QGIS_PREFIX_PATH"] = "/usr"
    os.environ["XDG_RUNTIME_DIR"] = str(XDG_RUNTIME)
    os.environ["TMPDIR"] = str(E2E_TMP)
    os.environ["TMP"] = str(E2E_TMP)
    os.environ["TEMP"] = str(E2E_TMP)
    os.environ["QGIS_CUSTOM_CONFIG_PATH"] = str(E2E_QGIS_PROFILE)
    os.environ["XDG_CONFIG_HOME"] = str(E2E_XDG_CONFIG)
    os.environ["XDG_CACHE_HOME"] = str(E2E_XDG_CACHE)
    os.environ["MPLCONFIGDIR"] = str(E2E_MPL_CONFIG)
    tempfile.tempdir = None

    ws_str = str(WORKSPACE_ROOT)
    e2e_str = str(E2E_DIR)
    if ws_str not in sys.path:
        sys.path.append(ws_str)
    if e2e_str not in sys.path:
        sys.path.append(e2e_str)

    existing_pypath = os.environ.get("PYTHONPATH", "")
    py_parts = [p for p in existing_pypath.split(os.pathsep) if p]
    for required in (ws_str, e2e_str):
        if required not in py_parts:
            py_parts.append(required)
    os.environ["PYTHONPATH"] = os.pathsep.join(py_parts)


_bootstrap_environment()

import pytest  # noqa: E402

EXPECTED_MIN_COUNTS: dict[Optional[int], int] = {
    None: 208,
    1: 90,
    2: 90,
    3: 18,
    4: 10,
}


class StrictGatePlugin:
    """Custom pytest plugin enforcing collection floors, zero skips, zero xfails, and 100% pass rate."""

    def __init__(self, tier: Optional[int], collect_only: bool, is_filtered: bool) -> None:
        self.tier = tier
        self.collect_only = collect_only
        self.expected_min = 1 if is_filtered else EXPECTED_MIN_COUNTS[tier]
        self.collected = 0
        self.collect_errors = 0
        self.passed = 0
        self.teardowns_passed = 0
        self.failed = 0
        self.errors = 0
        self.skipped = 0
        self.xfailed = 0

    def pytest_collectreport(self, report) -> None:
        if hasattr(report, "wasxfail"):
            self.xfailed += 1
        if report.failed:
            self.collect_errors += 1
        elif report.skipped:
            self.skipped += 1

    def pytest_collection_finish(self, session) -> None:
        self.collected = len(session.items)

    def pytest_runtest_logreport(self, report) -> None:
        if hasattr(report, "wasxfail"):
            if report.when in ("setup", "call", "teardown"):
                self.xfailed += 1
            return
        if report.when == "setup":
            if report.failed:
                self.errors += 1
            elif report.skipped:
                self.skipped += 1
        elif report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1
            elif report.skipped:
                self.skipped += 1
        elif report.when == "teardown":
            if report.failed:
                self.errors += 1
            elif report.skipped:
                self.skipped += 1
            elif report.passed:
                self.teardowns_passed += 1

    def check_gate(self, pytest_rc: int) -> tuple[bool, str]:
        summary = (
            f"[E2E GATE] tier={self.tier or 'ALL'} "
            f"mode={'collect-only' if self.collect_only else 'run'} | "
            f"collected={self.collected} (min={self.expected_min}) "
            f"passed={self.passed} failed={self.failed} errors={self.errors} "
            f"collect_errors={self.collect_errors} skipped={self.skipped} "
            f"xfailed={self.xfailed} pytest_rc={int(pytest_rc)}"
        )
        if (
            self.collect_errors > 0
            or self.skipped > 0
            or self.xfailed > 0
            or self.collected < self.expected_min
        ):
            return False, summary
        if self.collect_only:
            return (int(pytest_rc) == 0), summary
        ok = (
            int(pytest_rc) == 0
            and self.failed == 0
            and self.errors == 0
            and self.skipped == 0
            and self.xfailed == 0
            and self.passed == self.collected
            and self.teardowns_passed == self.collected
        )
        return ok, summary


def _has_explicit_target(passthrough: list[str]) -> bool:
    skip_next = False
    opts_with_value = {"-k", "-m", "-c", "-o", "--basetemp", "--maxfail", "--tb", "-p"}
    for arg in passthrough:
        if skip_next:
            skip_next = False
            continue
        if arg in opts_with_value:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        if "::" in arg or arg.endswith(".py") or Path(arg).exists():
            return True
    return False


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Progressive Opaque-Box PyQGIS/pytest E2E Test Runner."
    )
    parser.add_argument(
        "--tier",
        type=int,
        choices=[1, 2, 3, 4],
        default=None,
        help="Run only the specified E2E tier (1, 2, 3, or 4).",
    )
    parser.add_argument(
        "--collect-only",
        dest="collect_only",
        action="store_true",
        help="Collect tests only and verify collection counts without executing.",
    )
    args, passthrough = parser.parse_known_args(argv)

    is_filtered = any(
        a in ("-k", "-m")
        or a.startswith(("-k=", "-m="))
        or "::" in a
        or a.endswith(".py")
        for a in passthrough
    )

    pytest_args: list[str] = ["-c", str(E2E_DIR / "pytest.ini")]
    per_pid_basetemp: Optional[Path] = None
    if not any(a == "--basetemp" or a.startswith("--basetemp=") for a in passthrough):
        per_pid_basetemp = E2E_BASETEMP / f"pid_{os.getpid()}"
        pytest_args.append(f"--basetemp={per_pid_basetemp}")
    if args.collect_only:
        pytest_args.append("--collect-only")

    pytest_args.extend(passthrough)

    if not _has_explicit_target(passthrough):
        if args.tier is not None:
            pytest_args.append(str(E2E_DIR / f"tier{args.tier}"))
        else:
            for t in (1, 2, 3, 4):
                pytest_args.append(str(E2E_DIR / f"tier{t}"))

    gate = StrictGatePlugin(
        tier=args.tier,
        collect_only=args.collect_only,
        is_filtered=is_filtered,
    )
    try:
        rc = pytest.main(pytest_args, plugins=[gate])
    finally:
        if per_pid_basetemp is not None:
            shutil.rmtree(per_pid_basetemp, ignore_errors=True)
    ok, summary = gate.check_gate(int(rc))
    print(summary, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
