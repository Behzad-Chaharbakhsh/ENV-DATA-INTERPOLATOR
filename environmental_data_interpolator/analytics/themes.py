# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scientific and dark/light chart themes, colorblind-safe palettes, and WHO 2021 guidelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

CHART_THEMES: list[str] = [
    "Particle Night",
    "Scientific",
    "Minimal Light",
    "Ember Glow",
    "Monochrome Wire",
    "Journal Publication",
]

# Okabe-Ito 8-color colorblind-safe scientific publication palette
OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish Green
    "#CC79A7",  # Reddish Purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky Blue
    "#F0E442",  # Yellow
    "#000000",  # Black
)


@dataclass(frozen=True)
class WhoGuideline:
    """WHO 2021 Global Air Quality Guideline reference threshold for a pollutant channel."""

    pollutant_label: str
    threshold: float
    units: str
    averaging_period: str

    @property
    def display_label(self) -> str:
        """Return compact human-readable label for chart annotations and tables."""
        return f"WHO 2021 {self.pollutant_label} ({self.threshold:g} {self.units})"


@dataclass(frozen=True)
class ChartTheme:
    """Complete visual specification shared across Matplotlib, QPainter, and HTML5 CSS."""

    name: str
    is_dark: bool
    use_particle_glow: bool
    monochrome_dashes: bool
    figure_bg: str
    plot_bg: str
    card_bg: str
    border_color: str
    grid_color: str
    grid_alpha: float
    spine_color: str
    text_color: str
    muted_text_color: str
    primary_color: str
    secondary_color: str
    rolling_mean_color: str
    who_guideline_color: str
    outlier_spike_color: str
    header_gradient: tuple[str, str, str]
    header_text_color: str
    footer_bg: str
    footer_text_color: str
    series_palette: tuple[str, ...]
    regime_colors: dict[str, str]
    mode_colors: dict[str, str]


_DARK_REGIME_COLORS: dict[str, str] = {
    "exact_match": "#34d399",
    "dwell_hold": "#38bdf8",
    "transit_interpolated": "#fbbf24",
    "boundary_hold": "#a78bfa",
    "unresolved_gap": "#64748b",
}

_LIGHT_REGIME_COLORS: dict[str, str] = {
    "exact_match": "#059669",
    "dwell_hold": "#0284c7",
    "transit_interpolated": "#d97706",
    "boundary_hold": "#7c3aed",
    "unresolved_gap": "#94a3b8",
}

_OKABE_REGIME_COLORS: dict[str, str] = {
    "exact_match": "#009E73",
    "dwell_hold": "#0072B2",
    "transit_interpolated": "#E69F00",
    "boundary_hold": "#CC79A7",
    "unresolved_gap": "#94a3b8",
}

_MONO_REGIME_COLORS: dict[str, str] = {
    "exact_match": "#f9fafb",
    "dwell_hold": "#d1d5db",
    "transit_interpolated": "#9ca3af",
    "boundary_hold": "#6b7280",
    "unresolved_gap": "#374151",
}

_DARK_MODE_COLORS: dict[str, str] = {
    "stationary": "#38bdf8",
    "walking": "#34d399",
    "cycling": "#fbbf24",
    "driving": "#fb923c",
    "rapid_transit": "#f472b6",
    "unknown": "#64748b",
}

_LIGHT_MODE_COLORS: dict[str, str] = {
    "stationary": "#0284c7",
    "walking": "#059669",
    "cycling": "#d97706",
    "driving": "#ea580c",
    "rapid_transit": "#db2777",
    "unknown": "#94a3b8",
}

_OKABE_MODE_COLORS: dict[str, str] = {
    "stationary": "#56B4E9",
    "walking": "#009E73",
    "cycling": "#E69F00",
    "driving": "#D55E00",
    "rapid_transit": "#CC79A7",
    "unknown": "#7f8c8d",
}

_MONO_MODE_COLORS: dict[str, str] = {
    "stationary": "#f3f4f6",
    "walking": "#d1d5db",
    "cycling": "#9ca3af",
    "driving": "#6b7280",
    "rapid_transit": "#e5e7eb",
    "unknown": "#4b5563",
}

_THEME_REGISTRY: dict[str, ChartTheme] = {
    "Particle Night": ChartTheme(
        name="Particle Night",
        is_dark=True,
        use_particle_glow=True,
        monochrome_dashes=False,
        figure_bg="#020617",
        plot_bg="#050a15",
        card_bg="#0b1120",
        border_color="#1e293b",
        grid_color="#ffffff",
        grid_alpha=0.09,
        spine_color="#475569",
        text_color="#f8fafc",
        muted_text_color="#94a3b8",
        primary_color="#38bdf8",
        secondary_color="#a78bfa",
        rolling_mean_color="#facc15",
        who_guideline_color="#fb7185",
        outlier_spike_color="#f43f5e",
        header_gradient=("#0f766e", "#155e75", "#1d4ed8"),
        header_text_color="#ffffff",
        footer_bg="#091020",
        footer_text_color="#cbd5e1",
        series_palette=(
            "#f8fafc",
            "#38bdf8",
            "#5eead4",
            "#a78bfa",
            "#f472b6",
            "#fbbf24",
            "#fb7185",
        ),
        regime_colors=dict(_DARK_REGIME_COLORS),
        mode_colors=dict(_DARK_MODE_COLORS),
    ),
    "Scientific": ChartTheme(
        name="Scientific",
        is_dark=True,
        use_particle_glow=False,
        monochrome_dashes=False,
        figure_bg="#0f172a",
        plot_bg="#172133",
        card_bg="#1e293b",
        border_color="#334155",
        grid_color="#94a3b8",
        grid_alpha=0.18,
        spine_color="#64748b",
        text_color="#f8fafc",
        muted_text_color="#cbd5e1",
        primary_color="#38bdf8",
        secondary_color="#2dd4bf",
        rolling_mean_color="#fbbf24",
        who_guideline_color="#f87171",
        outlier_spike_color="#ef4444",
        header_gradient=("#0f766e", "#155e75", "#1d4ed8"),
        header_text_color="#ffffff",
        footer_bg="#111a2c",
        footer_text_color="#cbd5e1",
        series_palette=(
            "#38bdf8",
            "#2dd4bf",
            "#fbbf24",
            "#f87171",
            "#a78bfa",
            "#4ade80",
            "#fb923c",
        ),
        regime_colors=dict(_DARK_REGIME_COLORS),
        mode_colors=dict(_DARK_MODE_COLORS),
    ),
    "Minimal Light": ChartTheme(
        name="Minimal Light",
        is_dark=False,
        use_particle_glow=False,
        monochrome_dashes=False,
        figure_bg="#f8fafc",
        plot_bg="#ffffff",
        card_bg="#ffffff",
        border_color="#cbd5e1",
        grid_color="#0f172a",
        grid_alpha=0.10,
        spine_color="#475569",
        text_color="#0f172a",
        muted_text_color="#475569",
        primary_color="#0284c7",
        secondary_color="#0f766e",
        rolling_mean_color="#d97706",
        who_guideline_color="#dc2626",
        outlier_spike_color="#dc2626",
        header_gradient=("#0f766e", "#0284c7", "#1d4ed8"),
        header_text_color="#ffffff",
        footer_bg="#f1f5f9",
        footer_text_color="#334155",
        series_palette=(
            "#0284c7",
            "#0f766e",
            "#d97706",
            "#dc2626",
            "#7c3aed",
            "#2563eb",
            "#059669",
        ),
        regime_colors=dict(_LIGHT_REGIME_COLORS),
        mode_colors=dict(_LIGHT_MODE_COLORS),
    ),
    "Ember Glow": ChartTheme(
        name="Ember Glow",
        is_dark=True,
        use_particle_glow=False,
        monochrome_dashes=False,
        figure_bg="#140b07",
        plot_bg="#1f110b",
        card_bg="#29160e",
        border_color="#7c2d12",
        grid_color="#fdba74",
        grid_alpha=0.14,
        spine_color="#d97706",
        text_color="#ffedd5",
        muted_text_color="#fdba74",
        primary_color="#fb923c",
        secondary_color="#facc15",
        rolling_mean_color="#38bdf8",
        who_guideline_color="#f87171",
        outlier_spike_color="#ef4444",
        header_gradient=("#9a3412", "#c2410c", "#d97706"),
        header_text_color="#ffffff",
        footer_bg="#1b0f0a",
        footer_text_color="#fed7aa",
        series_palette=(
            "#fb923c",
            "#facc15",
            "#f87171",
            "#38bdf8",
            "#4ade80",
            "#e879f9",
            "#2dd4bf",
        ),
        regime_colors=dict(_DARK_REGIME_COLORS),
        mode_colors=dict(_DARK_MODE_COLORS),
    ),
    "Monochrome Wire": ChartTheme(
        name="Monochrome Wire",
        is_dark=True,
        use_particle_glow=False,
        monochrome_dashes=True,
        figure_bg="#030712",
        plot_bg="#090d16",
        card_bg="#111827",
        border_color="#374151",
        grid_color="#e5e7eb",
        grid_alpha=0.12,
        spine_color="#9ca3af",
        text_color="#f9fafb",
        muted_text_color="#9ca3af",
        primary_color="#f3f4f6",
        secondary_color="#9ca3af",
        rolling_mean_color="#d1d5db",
        who_guideline_color="#e5e7eb",
        outlier_spike_color="#ffffff",
        header_gradient=("#1f2937", "#374151", "#4b5563"),
        header_text_color="#ffffff",
        footer_bg="#0b0f19",
        footer_text_color="#d1d5db",
        series_palette=(
            "#f9fafb",
            "#d1d5db",
            "#9ca3af",
            "#e5e7eb",
            "#6b7280",
            "#f3f4f6",
            "#cbd5e1",
        ),
        regime_colors=dict(_MONO_REGIME_COLORS),
        mode_colors=dict(_MONO_MODE_COLORS),
    ),
    "Journal Publication": ChartTheme(
        name="Journal Publication",
        is_dark=False,
        use_particle_glow=False,
        monochrome_dashes=False,
        figure_bg="#ffffff",
        plot_bg="#ffffff",
        card_bg="#f8fafc",
        border_color="#cbd5e1",
        grid_color="#334155",
        grid_alpha=0.14,
        spine_color="#1e293b",
        text_color="#0f172a",
        muted_text_color="#334155",
        primary_color="#0072B2",
        secondary_color="#D55E00",
        rolling_mean_color="#009E73",
        who_guideline_color="#D55E00",
        outlier_spike_color="#D55E00",
        header_gradient=("#0f172a", "#1e3a5f", "#0072B2"),
        header_text_color="#ffffff",
        footer_bg="#f8fafc",
        footer_text_color="#1e293b",
        series_palette=OKABE_ITO_PALETTE,
        regime_colors=dict(_OKABE_REGIME_COLORS),
        mode_colors=dict(_OKABE_MODE_COLORS),
    ),
}


def get_chart_theme(theme_name: str) -> ChartTheme:
    """Validate and return ChartTheme by name (case-insensitive match to CHART_THEMES).

    Raises ValueError if theme_name is empty, non-string, or not in CHART_THEMES.
    """
    if not isinstance(theme_name, str) or not theme_name.strip():
        raise ValueError(f"Invalid theme {theme_name!r}; expected one of {CHART_THEMES}.")
    norm = theme_name.strip().lower().replace("_", " ").replace("-", " ")
    norm = " ".join(norm.split())
    for canonical, spec in _THEME_REGISTRY.items():
        if canonical.lower() == norm:
            return spec
    raise ValueError(f"Unsupported chart theme {theme_name!r}. Expected one of {CHART_THEMES}.")


def get_who_guideline(field_name: str) -> Optional[WhoGuideline]:
    """Return WHO 2021 24-h AQG threshold if field_name is a physical PM2.5, PM10, or NO2 column."""
    if not isinstance(field_name, str) or not field_name.strip():
        return None
    low = field_name.strip().lower()
    if "aqi" in low or "index" in low:
        return None
    if any(tok in low for tok in ("pm 2.5", "pm2.5", "pm25", "pm_25", "pm_2.5")):
        return WhoGuideline(
            pollutant_label="PM2.5",
            threshold=15.0,
            units="µg/m³",
            averaging_period="24-h AQG (WHO 2021)",
        )
    if any(tok in low for tok in ("pm 10", "pm10", "pm_10")):
        return WhoGuideline(
            pollutant_label="PM10",
            threshold=45.0,
            units="µg/m³",
            averaging_period="24-h AQG (WHO 2021)",
        )
    if "no2" in low or "no₂" in low:
        if "ppb" in low:
            return WhoGuideline(
                pollutant_label="NO2",
                threshold=13.3,
                units="ppb",
                averaging_period="24-h AQG eq. (WHO 2021)",
            )
        return WhoGuideline(
            pollutant_label="NO2",
            threshold=25.0,
            units="µg/m³",
            averaging_period="24-h AQG (WHO 2021)",
        )
    return None
