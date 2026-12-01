# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Backward-compatible re-export shim for EnvDataInterpolatorDock and UI widgets."""

from __future__ import annotations

from .gui.dock_widget import EnvDataInterpolatorDock
from .gui.widgets.branding import (
    OWNER_GITHUB_URL,
    PLUGIN_GITHUB_URL,
    BrandedProgressBar,
    BrandRibbonBanner,
    ClickableImageLabel,
    GlassBadge,
    ScaledPixmapLabel,
    StudioShadowPixmapLabel,
)
from .gui.widgets.chart_canvas import ChartCanvasWidget, SimpleLineChartWidget

__all__ = [
    "BrandRibbonBanner",
    "BrandedProgressBar",
    "ChartCanvasWidget",
    "ClickableImageLabel",
    "EnvDataInterpolatorDock",
    "GlassBadge",
    "OWNER_GITHUB_URL",
    "PLUGIN_GITHUB_URL",
    "ScaledPixmapLabel",
    "SimpleLineChartWidget",
    "StudioShadowPixmapLabel",
]
