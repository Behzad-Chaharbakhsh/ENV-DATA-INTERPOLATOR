# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic, reproducible QGIS plugin ZIP packager compliant with plugins.qgis.org."""

from __future__ import annotations

import argparse
import hashlib
import keyword
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Optional, Sequence
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = REPO_ROOT / "environmental_data_interpolator"
DEFAULT_OUTPUT_ZIP = REPO_ROOT / "dist" / "environmental_data_interpolator.zip"
PLUGIN_MAX_UPLOAD_SIZE = 25_000_000
NORMALIZED_ZIP_DATETIME = (2026, 1, 1, 0, 0, 0)

REQUIRED_ROOT_FILES: tuple[str, ...] = (
    "__init__.py",
    "metadata.txt",
    "LICENSE",
    "README.md",
    "ATTRIBUTION.md",
    "CITATION.cff",
    "License_Note.md",
    "plugin.py",
    "dock_widget.py",
)

ALLOWED_SUBDIR_EXTENSIONS: dict[str, frozenset[str]] = {
    "assets": frozenset({".png", ".jpg", ".jpeg", ".svg"}),
    "core": frozenset({".py"}),
    "cartography": frozenset({".py"}),
    "analytics": frozenset({".py"}),
    "processing": frozenset({".py"}),
    "gui": frozenset({".py"}),
    "sample": frozenset({".csv", ".kml", ".gpx", ".geojson"}),
}

EXCLUDED_SEGMENTS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".git",
        "__MACOSX",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "tests",
        "e2e_tests",
        "dist",
        "build",
        ".vscode",
        ".idea",
    }
)

EXCLUDED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".sh",
        ".bat",
        ".ps1",
        ".cmd",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".tmp",
        ".bak",
        ".swp",
    }
)


def _is_excluded_rel_parts(parts: Sequence[str]) -> bool:
    for seg in parts:
        if not seg or seg in EXCLUDED_SEGMENTS or seg.startswith("."):
            return True
    leaf = parts[-1]
    low = leaf.lower()
    if any(low.endswith(suf) for suf in EXCLUDED_SUFFIXES):
        return True
    if (low.startswith("ui_") and low.endswith(".py")) or low == "resources_rc.py":
        return True
    return False


def package_plugin(
    source_dir: Path | str = DEFAULT_SOURCE_DIR,
    output_zip: Path | str = DEFAULT_OUTPUT_ZIP,
) -> Path:
    """Build a deterministic plugins.qgis.org release ZIP from source_dir into output_zip."""
    src_root = Path(source_dir).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Plugin source directory does not exist: {src_root}")

    pkg_name = src_root.name
    if (
        not pkg_name.isidentifier()
        or keyword.iskeyword(pkg_name)
        or not re.fullmatch(r"^[A-Za-z][A-Za-z0-9_]+$", pkg_name)
    ):
        raise ValueError(f"Invalid PEP 8 plugin package directory name: {pkg_name!r}")
    if "plugin" in pkg_name.lower():
        raise ValueError(f"Package directory name must not contain 'plugin': {pkg_name!r}")

    for req_file in REQUIRED_ROOT_FILES:
        fp = src_root / req_file
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required package root file: {fp}")
        if fp.stat().st_size <= 0:
            raise ValueError(f"Required package root file is empty: {fp}")

    for req_sub in ALLOWED_SUBDIR_EXTENSIONS:
        sp = src_root / req_sub
        if not sp.is_dir():
            raise FileNotFoundError(f"Missing required package subdirectory: {sp}")

    dir_arcs: set[str] = {f"{pkg_name}/"}
    file_entries: list[tuple[str, Path]] = []

    for req_file in REQUIRED_ROOT_FILES:
        file_entries.append((f"{pkg_name}/{req_file}", src_root / req_file))

    for sub_name, allowed_exts in sorted(ALLOWED_SUBDIR_EXTENSIONS.items()):
        sub_root = src_root / sub_name
        dir_arcs.add(f"{pkg_name}/{sub_name}/")
        for item in sorted(sub_root.rglob("*")):
            rel_parts = item.relative_to(src_root).parts
            if _is_excluded_rel_parts(rel_parts):
                continue
            rel_posix = "/".join(rel_parts)
            if item.is_dir():
                dir_arcs.add(f"{pkg_name}/{rel_posix}/")
            elif item.is_file():
                if item.suffix.lower() in allowed_exts:
                    for depth in range(1, len(rel_parts)):
                        parent_posix = "/".join(rel_parts[:depth])
                        dir_arcs.add(f"{pkg_name}/{parent_posix}/")
                    file_entries.append((f"{pkg_name}/{rel_posix}", item))

    sorted_dirs = sorted(dir_arcs)
    sorted_files = sorted(file_entries, key=lambda pair: pair[0])

    out_path = Path(output_zip).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_handle = tempfile.NamedTemporaryFile(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.{os.getpid()}.",
        suffix=".part",
        delete=False,
    )
    part_path = Path(tmp_handle.name)
    tmp_handle.close()

    try:
        with zipfile.ZipFile(part_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc_dir in sorted_dirs:
                d_info = zipfile.ZipInfo(filename=arc_dir, date_time=NORMALIZED_ZIP_DATETIME)
                d_info.create_system = 3
                d_info.external_attr = (0o040755 << 16) | 0x10
                d_info.compress_type = zipfile.ZIP_STORED
                zf.writestr(d_info, b"")

            for arc_file, disk_file in sorted_files:
                f_info = zipfile.ZipInfo(filename=arc_file, date_time=NORMALIZED_ZIP_DATETIME)
                f_info.create_system = 3
                f_info.external_attr = 0o100644 << 16
                f_info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(
                    f_info,
                    disk_file.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )

        with zipfile.ZipFile(part_path, mode="r") as verify_zf:
            corrupt_member = verify_zf.testzip()
            if corrupt_member is not None:
                raise RuntimeError(f"CRC check failed on archive entry: {corrupt_member}")

        archive_size = part_path.stat().st_size
        if archive_size <= 0 or archive_size > PLUGIN_MAX_UPLOAD_SIZE:
            raise ValueError(
                f"Archive size {archive_size:,} bytes violates plugins.qgis.org limit "
                f"({PLUGIN_MAX_UPLOAD_SIZE:,} bytes)."
            )

        os.chmod(part_path, 0o644)
        os.replace(part_path, out_path)
    except BaseException:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise

    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint building the official QGIS plugin ZIP archive."""
    parser = argparse.ArgumentParser(
        description="Package environmental_data_interpolator into a plugins.qgis.org ZIP archive."
    )
    parser.add_argument(
        "--source-dir",
        default=str(DEFAULT_SOURCE_DIR),
        help="Path to environmental_data_interpolator source package directory.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT_ZIP),
        help="Destination .zip path (default: dist/environmental_data_interpolator.zip).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        built = package_plugin(source_dir=args.source_dir, output_zip=args.output)
    except Exception as exc:
        print(f"PACKAGING FAILED: {exc}", file=sys.stderr)
        return 1

    digest = hashlib.sha256(built.read_bytes()).hexdigest()
    print(
        f"Packaged {built} ({built.stat().st_size:,} bytes, SHA-256: {digest})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
