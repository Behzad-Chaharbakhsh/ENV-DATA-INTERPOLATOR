# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reusable custom Qt5/Qt6 widgets for Environmental Data Interpolator by BCH."""

from __future__ import annotations

from .branding import (
    OWNER_GITHUB_URL,
    PLUGIN_GITHUB_URL,
    BrandedProgressBar,
    BrandRibbonBanner,
    ClickableImageLabel,
    GlassBadge,
    ScaledPixmapLabel,
    StudioShadowPixmapLabel,
    render_svg_to_pixmap,
)
from .chart_canvas import (
    MATPLOTLIB_AVAILABLE,
    ChartCanvasWidget,
    SimpleLineChartWidget,
    SvgChartFallbackWidget,
)

__all__ = [
    "BrandRibbonBanner",
    "BrandedProgressBar",
    "ChartCanvasWidget",
    "ClickableImageLabel",
    "GlassBadge",
    "MATPLOTLIB_AVAILABLE",
    "OWNER_GITHUB_URL",
    "PLUGIN_GITHUB_URL",
    "ScaledPixmapLabel",
    "SimpleLineChartWidget",
    "StudioShadowPixmapLabel",
    "SvgChartFallbackWidget",
    "render_svg_to_pixmap",
]
