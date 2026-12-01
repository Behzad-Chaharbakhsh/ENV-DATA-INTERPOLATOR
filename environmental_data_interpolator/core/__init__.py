# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Public exports for the Core Spatio-Temporal & Mathematical Engine."""

from __future__ import annotations

from .io_handlers import (
    load_measures_csv,
    load_positions_file,
    write_merged_csv,
    write_merged_geojson,
)
from .merge_engine import MergeEngine
from .models import (
    EngineOptions,
    LonLat,
    MeasureRecord,
    MergeDiagnostics,
    MergedRecord,
    MergeResult,
    MethodValidationMetrics,
    PositionRecord,
    TrajectorySegment,
    ValidationReport,
)
from .validation import CrossValidator

__all__ = [
    "CrossValidator",
    "EngineOptions",
    "LonLat",
    "MeasureRecord",
    "MergeDiagnostics",
    "MergeEngine",
    "MergedRecord",
    "MergeResult",
    "MethodValidationMetrics",
    "PositionRecord",
    "TrajectorySegment",
    "ValidationReport",
    "load_measures_csv",
    "load_positions_file",
    "write_merged_csv",
    "write_merged_geojson",
]
