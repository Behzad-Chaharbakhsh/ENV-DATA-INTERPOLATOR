# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scientific diagnostic charting and standalone offline HTML5 reporting package."""

from __future__ import annotations

from .charts import (
    CHART_KINDS,
    CHART_THEMES,
    MATPLOTLIB_AVAILABLE,
    ChartEngine,
    export_all_charts_zip,
    export_chart,
    render_chart_svg_string,
)
from .html_report import generate_html_report
from .themes import (
    OKABE_ITO_PALETTE,
    ChartTheme,
    WhoGuideline,
    get_chart_theme,
    get_who_guideline,
)

__all__ = [
    "CHART_KINDS",
    "CHART_THEMES",
    "MATPLOTLIB_AVAILABLE",
    "OKABE_ITO_PALETTE",
    "ChartEngine",
    "ChartTheme",
    "WhoGuideline",
    "export_all_charts_zip",
    "export_chart",
    "generate_html_report",
    "get_chart_theme",
    "get_who_guideline",
    "render_chart_svg_string",
]
