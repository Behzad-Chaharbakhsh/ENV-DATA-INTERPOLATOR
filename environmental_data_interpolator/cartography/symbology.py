# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Publication-grade perceptual ramps, WHO/EU AQI bands, directional arrows, and 2.5D styling."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
from qgis.core import (
    Qgis,
    Qgs25DRenderer,
    QgsCategorizedSymbolRenderer,
    QgsClassificationEqualInterval,
    QgsClassificationJenks,
    QgsClassificationLogarithmic,
    QgsClassificationMethod,
    QgsClassificationQuantile,
    QgsColorRamp,
    QgsExpressionContextUtils,
    QgsFeatureRequest,
    QgsFillSymbol,
    QgsGradientColorRamp,
    QgsGradientStop,
    QgsGraduatedSymbolRenderer,
    QgsLineSymbol,
    QgsMarkerLineSymbolLayer,
    QgsMarkerSymbol,
    QgsMessageLog,
    QgsPalLayerSettings,
    QgsProperty,
    QgsRenderContext,
    QgsRendererCategory,
    QgsRendererRange,
    QgsSimpleFillSymbolLayer,
    QgsSimpleLineSymbolLayer,
    QgsSimpleMarkerSymbolLayer,
    QgsSimpleMarkerSymbolLayerBase,
    QgsSingleSymbolRenderer,
    QgsStyle,
    QgsSymbolLayer,
    QgsTextBackgroundSettings,
    QgsTextFormat,
    QgsUnitTypes,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
    QgsWkbTypes,
)
from qgis.PyQt.QtCore import QSizeF
from qgis.PyQt.QtGui import QColor, QFont

from ..core.geodesy import MetricProjector, is_valid_lon_lat
from ..core.models import MergedRecord, MergeResult
from .compat import (
    BRUSH_SOLID,
    CAP_ROUND,
    JOIN_ROUND,
    LOG_TAG,
    PEN_DASH,
    PEN_SOLID,
    ensure_gpkg_delete_journal_mode,
    extract_gpkg_path,
    is_layer_alive,
    save_layer_default_style,
)

if TYPE_CHECKING:
    from .layers import LayerBundle

SUPPORTED_COLOR_RAMPS: list[str] = [
    "Viridis",
    "Cividis",
    "Inferno",
    "Magma",
    "Plasma",
    "Turbo",
    "YlOrRd",
    "Spectral",
    "RdYlBu",
    "Spectral (Reversed)",
    "RdYlBu (Reversed)",
]

SUPPORTED_CLASSIFICATIONS: list[str] = [
    "Quantile",
    "Auto (Recommended)",
    "Natural Breaks",
    "Equal Interval",
    "Logarithmic",
]

OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#334155",
)

_WHO_SIX_BAND_COLORS: tuple[str, ...] = (
    "#10b981",  # Good / AQG Compliant
    "#84cc16",  # Low / IT-4
    "#eab308",  # Moderate / IT-3
    "#f97316",  # Elevated / IT-2
    "#ef4444",  # High / IT-1
    "#7e22ce",  # Exceedance / Hazardous
)

_FALLBACK_RAMP_STOPS: dict[str, tuple[str, str, tuple[tuple[float, str], ...]]] = {
    "Viridis": (
        "#440154",
        "#fde725",
        ((0.25, "#3b528b"), (0.50, "#21918c"), (0.75, "#5ec962")),
    ),
    "Cividis": (
        "#00204d",
        "#ffea46",
        ((0.25, "#414d6b"), (0.50, "#7c7b78"), (0.75, "#bbaa68")),
    ),
    "Inferno": (
        "#000004",
        "#fcffa4",
        ((0.25, "#57106e"), (0.50, "#bc3754"), (0.75, "#f98e09")),
    ),
    "Magma": (
        "#000004",
        "#fcfdbf",
        ((0.25, "#51127c"), (0.50, "#b73779"), (0.75, "#fb8761")),
    ),
    "Plasma": (
        "#0d0887",
        "#f0f921",
        ((0.25, "#7e03a8"), (0.50, "#cc4778"), (0.75, "#f89540")),
    ),
    "Turbo": (
        "#30123b",
        "#7a0403",
        ((0.25, "#28bbec"), (0.50, "#a2fc3c"), (0.75, "#fb8022")),
    ),
    "YlOrRd": (
        "#ffffb2",
        "#bd0026",
        ((0.33, "#fecc5c"), (0.66, "#fd8d3c"), (0.85, "#f03b20")),
    ),
    "Spectral": (
        "#d7191c",
        "#2b83ba",
        ((0.25, "#fdae61"), (0.50, "#ffffbf"), (0.75, "#abdda4")),
    ),
    "RdYlBu": (
        "#d7191c",
        "#2c7bb6",
        ((0.25, "#fdae61"), (0.50, "#ffffbf"), (0.75, "#abd9e9")),
    ),
}

_CATEGORICAL_FIELDS: frozenset[str] = frozenset(
    {"location_method", "regime", "movement_mode", "dominant_mode"}
)
_CO_WORD_RE = re.compile(r"(?:^|[^a-z])co(?:$|[^a-z0-9])")


def _prop_enum(name: str) -> object:
    prop_ns = getattr(QgsSymbolLayer, "Property", None)
    if prop_ns is not None and hasattr(prop_ns, name):
        return getattr(prop_ns, name)
    return getattr(QgsSymbolLayer, name)


def _quote_ident(col_name: str) -> str:
    escaped = str(col_name).replace('"', '""')
    return f'"{escaped}"'


def _build_fallback_gradient(name: str) -> QgsGradientColorRamp:
    spec = _FALLBACK_RAMP_STOPS.get(name, _FALLBACK_RAMP_STOPS["Viridis"])
    c_start, c_end, mid_stops = spec
    stops = [QgsGradientStop(pos, QColor(hex_col)) for pos, hex_col in mid_stops]
    return QgsGradientColorRamp(QColor(c_start), QColor(c_end), False, stops)


def resolve_color_ramp(ramp_name: str = "Viridis") -> QgsColorRamp:
    """Resolve a cloned QgsColorRamp from QgsStyle.defaultStyle(), handling '(Reversed)' / '_r'."""
    raw = str(ramp_name or "Viridis").strip()
    if not raw:
        raw = "Viridis"

    reverse = False
    low = raw.lower()
    if "(reversed)" in low:
        reverse = True
        idx = low.find("(reversed)")
        base = raw[:idx].strip()
    elif low.endswith("_r") and len(raw) > 2:
        reverse = True
        base = raw[:-2].strip()
    else:
        base = raw

    style = QgsStyle.defaultStyle()
    found_ramp: Optional[QgsColorRamp] = None
    if style is not None:
        found_ramp = style.colorRamp(base)
        if found_ramp is None:
            base_low = base.lower()
            for candidate in style.colorRampNames():
                if candidate.lower() == base_low:
                    found_ramp = style.colorRamp(candidate)
                    break

    if found_ramp is not None:
        cloned = found_ramp.clone()
    else:
        matched_key = "Viridis"
        found_fallback = False
        for key in _FALLBACK_RAMP_STOPS:
            if key.lower() == base.lower():
                matched_key = key
                found_fallback = True
                break
        if not found_fallback:
            QgsMessageLog.logMessage(
                f"Unrecognized color ramp {ramp_name!r}; falling back to 'Viridis'.",
                LOG_TAG,
                Qgis.MessageLevel.Warning,
            )
        cloned = _build_fallback_gradient(matched_key)

    if reverse:
        cloned.invert()
    return cloned


def _finalize_semantic_bands(
    thresholds: Sequence[float],
    labels: Sequence[str],
    colors: Sequence[str],
    values: Sequence[float],
) -> list[tuple[float, float, str, str]]:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    min_v = min(finite) if finite else 0.0
    max_v = max(finite) if finite else float(thresholds[-1])

    low_0 = min(float(thresholds[0]), min_v)
    high_last = max(float(thresholds[-1]) * 1.25, max_v, float(thresholds[-1]) + 1.0)

    bounds = [low_0, *[float(t) for t in thresholds[1:]], high_last]
    out: list[tuple[float, float, str, str]] = []
    n_tiers = min(len(labels), len(colors), len(bounds) - 1)
    for idx in range(n_tiers):
        lo = bounds[idx]
        hi = max(lo, bounds[idx + 1])
        out.append((lo, hi, colors[idx], labels[idx]))
    return out


def resolve_who_aqi_bands(
    field_name: str,
    values: Sequence[float],
) -> list[tuple[float, float, str, str]]:
    """Return WHO 2021 AQG / EU & Plume AQI semantic bands (low, high, hex_color, label)."""
    key = str(field_name or "").strip().lower()
    compact = re.sub(r"[^a-z0-9.]+", "", key)
    finite = sorted(float(v) for v in values if math.isfinite(float(v)))

    if "aqi" in key:
        return _finalize_semantic_bands(
            thresholds=(0.0, 20.0, 50.0, 100.0, 150.0, 250.0),
            labels=(
                "0 - 20 (Good / WHO AQG)",
                "20 - 50 (Moderate)",
                "50 - 100 (Elevated / High)",
                "100 - 150 (Very High)",
                "150 - 250 (Extreme)",
                "250+ (Hazardous)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if "pm2.5" in compact or "pm25" in compact:
        return _finalize_semantic_bands(
            thresholds=(0.0, 5.0, 10.0, 15.0, 25.0, 35.0),
            labels=(
                "0 - 5 ug/m3 (WHO Annual AQG)",
                "5 - 10 ug/m3 (WHO IT-4)",
                "10 - 15 ug/m3 (WHO 24h AQG / IT-3)",
                "15 - 25 ug/m3 (WHO IT-2)",
                "25 - 35 ug/m3 (WHO IT-1)",
                "35+ ug/m3 (> WHO IT-1 Ref.)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if "pm10" in compact:
        return _finalize_semantic_bands(
            thresholds=(0.0, 15.0, 20.0, 30.0, 45.0, 70.0),
            labels=(
                "0 - 15 ug/m3 (WHO Annual AQG)",
                "15 - 20 ug/m3 (WHO IT-4)",
                "20 - 30 ug/m3 (WHO IT-3)",
                "30 - 45 ug/m3 (WHO 24h AQG)",
                "45 - 70 ug/m3 (WHO IT-1)",
                "70+ ug/m3 (> WHO IT-1 Ref.)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if "pm1" in compact:
        return _finalize_semantic_bands(
            thresholds=(0.0, 3.0, 7.0, 12.0, 20.0, 30.0),
            labels=(
                "0 - 3 ug/m3 (Clean Sub-Micron)",
                "3 - 7 ug/m3 (Low)",
                "7 - 12 ug/m3 (Moderate)",
                "12 - 20 ug/m3 (Elevated)",
                "20 - 30 ug/m3 (High)",
                "30+ ug/m3 (Very High)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if "no2" in compact:
        if "ppb" in key:
            return _finalize_semantic_bands(
                thresholds=(0.0, 5.3, 13.3, 26.6, 53.2, 106.4),
                labels=(
                    "0 - 5.3 ppb (WHO Annual AQG)",
                    "5.3 - 13.3 ppb (WHO 24h AQG)",
                    "13.3 - 26.6 ppb (WHO IT-2)",
                    "26.6 - 53.2 ppb (Elevated)",
                    "53.2 - 106.4 ppb (WHO 1h AQG)",
                    "106.4+ ppb (> WHO 1h AQG Ref.)",
                ),
                colors=_WHO_SIX_BAND_COLORS,
                values=finite,
            )
        return _finalize_semantic_bands(
            thresholds=(0.0, 10.0, 25.0, 50.0, 100.0, 200.0),
            labels=(
                "0 - 10 ug/m3 (WHO Annual AQG)",
                "10 - 25 ug/m3 (WHO 24h AQG)",
                "25 - 50 ug/m3 (WHO IT-2)",
                "50 - 100 ug/m3 (Elevated)",
                "100 - 200 ug/m3 (WHO 1h AQG)",
                "200+ ug/m3 (> WHO 1h AQG Ref.)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if "o3" in compact or "ozone" in compact:
        if "ppb" in key:
            return _finalize_semantic_bands(
                thresholds=(0.0, 30.0, 50.0, 60.0, 80.0, 100.0),
                labels=(
                    "0 - 30 ppb (Background)",
                    "30 - 50 ppb (WHO 8h AQG)",
                    "50 - 60 ppb (WHO IT-2)",
                    "60 - 80 ppb (WHO IT-1)",
                    "80 - 100 ppb (High)",
                    "100+ ppb (Exceedance)",
                ),
                colors=_WHO_SIX_BAND_COLORS,
                values=finite,
            )
        return _finalize_semantic_bands(
            thresholds=(0.0, 60.0, 100.0, 120.0, 160.0, 200.0),
            labels=(
                "0 - 60 ug/m3 (Background)",
                "60 - 100 ug/m3 (WHO 8h AQG)",
                "100 - 120 ug/m3 (WHO IT-2)",
                "120 - 160 ug/m3 (WHO IT-1)",
                "160 - 200 ug/m3 (High)",
                "200+ ug/m3 (Exceedance)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if "so2" in compact:
        if "ppb" in key:
            return _finalize_semantic_bands(
                thresholds=(0.0, 8.0, 15.0, 20.0, 48.0, 75.0),
                labels=(
                    "0 - 8 ppb (Clean)",
                    "8 - 15 ppb (WHO 24h AQG)",
                    "15 - 20 ppb (WHO IT-2)",
                    "20 - 48 ppb (WHO IT-1)",
                    "48 - 75 ppb (High)",
                    "75+ ppb (Exceedance)",
                ),
                colors=_WHO_SIX_BAND_COLORS,
                values=finite,
            )
        return _finalize_semantic_bands(
            thresholds=(0.0, 20.0, 40.0, 50.0, 125.0, 200.0),
            labels=(
                "0 - 20 ug/m3 (Clean)",
                "20 - 40 ug/m3 (WHO 24h AQG)",
                "40 - 50 ug/m3 (WHO IT-2)",
                "50 - 125 ug/m3 (WHO IT-1)",
                "125 - 200 ug/m3 (High)",
                "200+ ug/m3 (Exceedance)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if _CO_WORD_RE.search(key) and "voc" not in compact and "score" not in compact:
        if "ppm" in key:
            return _finalize_semantic_bands(
                thresholds=(0.0, 1.0, 3.5, 6.0, 9.0, 15.0),
                labels=(
                    "0 - 1.0 ppm (Clean)",
                    "1.0 - 3.5 ppm (WHO 24h AQG)",
                    "3.5 - 6.0 ppm (Moderate)",
                    "6.0 - 9.0 ppm (WHO 8h AQG)",
                    "9.0 - 15.0 ppm (High)",
                    "15.0+ ppm (Exceedance)",
                ),
                colors=_WHO_SIX_BAND_COLORS,
                values=finite,
            )
        return _finalize_semantic_bands(
            thresholds=(0.0, 1.0, 4.0, 7.0, 10.0, 20.0),
            labels=(
                "0 - 1 mg/m3 (Clean)",
                "1 - 4 mg/m3 (WHO 24h AQG)",
                "4 - 7 mg/m3 (WHO IT-1)",
                "7 - 10 mg/m3 (WHO 8h AQG)",
                "10 - 20 mg/m3 (High)",
                "20+ mg/m3 (Exceedance)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if "voc" in compact or "tvoc" in compact:
        return _finalize_semantic_bands(
            thresholds=(0.0, 65.0, 220.0, 660.0, 1430.0, 2200.0),
            labels=(
                "0 - 65 ppb (Clean IAQ)",
                "65 - 220 ppb (Good)",
                "220 - 660 ppb (Moderate)",
                "660 - 1430 ppb (Poor)",
                "1430 - 2200 ppb (Very Poor)",
                "2200+ ppb (Severe)",
            ),
            colors=_WHO_SIX_BAND_COLORS,
            values=finite,
        )

    if key == "confidence_score":
        min_c = min([0.0, *finite])
        max_c = max([100.0, *finite])
        return [
            (min_c, 20.0, "#ef4444", "0 - 20 (Very Low Confidence)"),
            (20.0, 40.0, "#f97316", "20 - 40 (Low Confidence)"),
            (40.0, 60.0, "#eab308", "40 - 60 (Moderate Confidence)"),
            (60.0, 80.0, "#84cc16", "60 - 80 (High Confidence)"),
            (80.0, max_c, "#10b981", "80 - 100 (Very High Confidence)"),
        ]

    if not finite:
        return [(0.0, 1.0, "#10b981", "No valid data")]

    min_v = finite[0]
    max_v = finite[-1]
    if min_v == max_v or math.isclose(min_v, max_v, rel_tol=1e-12, abs_tol=0.0):
        return [(min_v, max_v, "#10b981", _format_scalar_value(min_v))]

    span = max(1e-300, max_v - min_v)
    tol = _compute_break_tol(min_v, max_v)
    n_unique = _count_scale_distinct(finite, tol)

    arr = np.asarray(finite, dtype=np.float64)
    raw_qs = [
        float(np.percentile(arr, 25.0)),
        float(np.percentile(arr, 50.0)),
        float(np.percentile(arr, 75.0)),
        float(np.percentile(arr, 90.0)),
    ]
    dedup_breaks: list[float] = [float(min_v)]
    for qv in raw_qs:
        if dedup_breaks[-1] + tol < qv < max_v - tol:
            dedup_breaks.append(qv)
    dedup_breaks.append(float(max_v))

    if len(dedup_breaks) == 2 and n_unique >= 2:
        tail_vals = [v for v in finite if v > min_v + tol]
        if _count_scale_distinct(tail_vals, tol) >= 2:
            arr_tail = np.asarray(tail_vals, dtype=np.float64)
            rebuilt = [float(min_v)]
            for qv in np.percentile(arr_tail, (0.0, 33.3, 66.7, 100.0)):
                fq = float(qv)
                if rebuilt[-1] + tol < fq < max_v - tol:
                    rebuilt.append(fq)
            rebuilt.append(float(max_v))
            if len(rebuilt) > len(dedup_breaks):
                dedup_breaks = rebuilt
        if len(dedup_breaks) == 2:
            mid = 0.5 * (min_v + max_v)
            if min_v + tol < mid < max_v - tol:
                dedup_breaks = [float(min_v), float(mid), float(max_v)]

    s_breaks = _format_graduated_breaks(dedup_breaks, span)
    tier_names = ("Very Low", "Low", "Moderate", "High", "Extreme")
    tier_colors = ("#10b981", "#84cc16", "#eab308", "#f97316", "#ef4444")
    bands: list[tuple[float, float, str, str]] = []
    for idx in range(len(dedup_breaks) - 1):
        lo = dedup_breaks[idx]
        hi = dedup_breaks[idx + 1]
        c_idx = min(idx, len(tier_colors) - 1)
        bands.append(
            (lo, hi, tier_colors[c_idx], f"{s_breaks[idx]} - {s_breaks[idx + 1]} ({tier_names[c_idx]})")
        )
    return bands


def _select_classification_method(
    classification: str,
    values: Sequence[float],
) -> QgsClassificationMethod:
    norm = str(classification or "Quantile").strip().lower()
    finite = [float(v) for v in values if math.isfinite(float(v))]
    max_v = max(finite) if finite else 0.0

    def _make_log_or_quantile() -> QgsClassificationMethod:
        if max_v <= 0.0:
            return QgsClassificationQuantile()
        log_method = QgsClassificationLogarithmic()
        log_method.setParameterValues(
            {"ZERO_NEG_VALUES_HANDLE": QgsClassificationLogarithmic.PrependBreak}
        )
        return log_method

    if norm in {"quantile", "quantiles"}:
        return QgsClassificationQuantile()
    if norm in {"natural breaks", "natural_breaks", "jenks", "natural breaks (jenks)"}:
        return QgsClassificationJenks()
    if norm in {"equal interval", "equal_interval", "equal"}:
        return QgsClassificationEqualInterval()
    if norm in {"logarithmic", "log", "geometric"}:
        return _make_log_or_quantile()
    if norm in {"auto", "auto (recommended)", "recommended"}:
        pos = [v for v in finite if v > 0.0]
        if len(pos) >= 12:
            arr_pos = np.asarray(pos, dtype=np.float64)
            med = float(np.median(arr_pos))
            p95 = float(np.percentile(arr_pos, 95.0))
            min_pos = float(np.min(arr_pos))
            max_pos = float(np.max(arr_pos))
            if med > 0.0 and (p95 / med) > 4.0 and (max_pos / max(min_pos, 1e-6)) > 25.0:
                return _make_log_or_quantile()
        if len(finite) >= 12:
            return QgsClassificationJenks()
        return QgsClassificationQuantile()

    return QgsClassificationQuantile()


def _extract_finite_column_values(layer: QgsVectorLayer, col_name: str) -> list[float]:
    idx = layer.fields().indexFromName(col_name)
    if idx < 0:
        return []
    vals: list[float] = []
    for feat in layer.getFeatures():
        raw = feat.attribute(idx)
        if raw is None or isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)):
            fval = float(raw)
            if math.isfinite(fval):
                vals.append(fval)
        elif isinstance(raw, str):
            txt = raw.strip()
            if txt:
                try:
                    fval = float(txt)
                except ValueError:
                    fval = math.nan
                if math.isfinite(fval):
                    vals.append(fval)
    return vals


def _extract_distinct_categories(layer: QgsVectorLayer, col_name: str) -> list[str]:
    idx = layer.fields().indexFromName(col_name)
    if idx < 0:
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for feat in layer.getFeatures():
        raw = feat.attribute(idx)
        if raw is None:
            continue
        sval = str(raw).strip()
        if sval and sval.lower() != "null" and sval not in seen:
            seen.add(sval)
            ordered.append(sval)
    return ordered


_SURFACE_RESERVED_METRIC_COLS_LOWER: frozenset[str] = frozenset(
    {"value", "mean_value", "median_value", "p95_value", "max_value"}
)


def _unicode_field_slug(text: str) -> str:
    return re.sub(r"\W+", "_", str(text or "").strip().lower()).strip("_")


def _build_unambiguous_map(pairs: Sequence[tuple[str, str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    ambiguous: set[str] = set()
    for key, target in pairs:
        if not key or key in ambiguous:
            continue
        if key in out and out[key] != target:
            ambiguous.add(key)
            del out[key]
        else:
            out[key] = target
    return out


def parse_layer_field_col_map(layer: Optional[QgsVectorLayer]) -> dict[str, str]:
    """Parse persisted logical-field -> layer-column JSON map from customProperty('edi/field_col_map')."""
    if not is_layer_alive(layer) or not isinstance(layer, QgsVectorLayer):
        return {}
    raw = layer.customProperty("edi/field_col_map", "")
    if not raw or not isinstance(raw, str):
        return {}
    parsed: object = None
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        parsed = None
    if not isinstance(parsed, dict):
        return {}
    return {
        str(k): str(v)
        for k, v in parsed.items()
        if isinstance(k, str) and isinstance(v, str) and k and v
    }


def _resolve_layer_metric_field(
    layer: QgsVectorLayer,
    requested_field: str,
    fallback_candidates: Sequence[str] = (),
) -> Optional[str]:
    names = list(layer.fields().names())
    if not names:
        return None
    names_set = set(names)

    raw_map_prop = layer.customProperty("edi/field_col_map", None)
    has_field_col_map = raw_map_prop is not None and str(raw_map_prop).strip() != ""
    field_col_map = parse_layer_field_col_map(layer)
    is_edi_surface = bool(layer.customProperty("surface_mode", ""))
    col_to_logical: dict[str, str] = {
        v: k for k, v in field_col_map.items() if v in names_set
    }

    cand_pairs: list[tuple[str, str]] = [
        (k, v) for k, v in field_col_map.items() if v in names_set
    ]
    for n in names:
        if n in col_to_logical:
            continue
        if is_edi_surface and has_field_col_map and n.lower() in _SURFACE_RESERVED_METRIC_COLS_LOWER:
            continue
        cand_pairs.append((n, n))

    lower_map = _build_unambiguous_map([(k.lower(), v) for k, v in cand_pairs])
    slug_map = _build_unambiguous_map([(_unicode_field_slug(k), v) for k, v in cand_pairs])

    def _is_direct_unowned_col(col_cand: str, allow_reserved_surface: bool = False) -> bool:
        if col_cand not in names_set:
            return False
        owner = col_to_logical.get(col_cand)
        if owner is not None and owner != col_cand:
            return False
        if (
            not allow_reserved_surface
            and is_edi_surface
            and has_field_col_map
            and col_cand.lower() in _SURFACE_RESERVED_METRIC_COLS_LOWER
            and col_cand not in field_col_map
        ):
            return False
        return True

    req = str(requested_field or "").strip()
    if req:
        if req in field_col_map and field_col_map[req] in names_set:
            return field_col_map[req]
        if _is_direct_unowned_col(req) and (req not in col_to_logical or col_to_logical[req] == req):
            return req
        mean_req = f"mean_{req}"
        if _is_direct_unowned_col(mean_req):
            return mean_req

        if req not in field_col_map:
            if req == "confidence_score" and _is_direct_unowned_col("mean_confidence"):
                return "mean_confidence"
            if req == "uncertainty_radius_95_m" and _is_direct_unowned_col("mean_uncertainty_m"):
                return "mean_uncertainty_m"
            if req == "speed_mps" and _is_direct_unowned_col("mean_speed_mps"):
                return "mean_speed_mps"
            if req == "movement_mode" and is_edi_surface and _is_direct_unowned_col("dominant_mode"):
                return "dominant_mode"

        req_low = req.lower()
        if req_low in lower_map:
            return lower_map[req_low]
        mean_low = f"mean_{req_low}"
        if mean_low in lower_map:
            return lower_map[mean_low]

        req_slug = _unicode_field_slug(req)
        if req_slug:
            if req_slug in slug_map:
                return slug_map[req_slug]
            mean_slug = f"mean_{req_slug}"
            if mean_slug in slug_map:
                return slug_map[mean_slug]

    for cand in fallback_candidates:
        if cand in field_col_map and field_col_map[cand] in names_set:
            return field_col_map[cand]
        if _is_direct_unowned_col(cand, allow_reserved_surface=True):
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _is_field_categorical(
    layer: QgsVectorLayer,
    col_name: str,
    result: MergeResult,
) -> bool:
    if col_name in _CATEGORICAL_FIELDS:
        return True
    if result.field_types.get(col_name) in {"string", "bool"}:
        return True
    idx = layer.fields().indexFromName(col_name)
    if idx >= 0:
        qfield = layer.fields().at(idx)
        if not qfield.isNumeric():
            return True
    return False


@dataclass(frozen=True)
class StationaryHubSummary:
    """Consolidated summary of a multi-record stationary stay hub for 2D map visualization."""

    hub_rank: int
    rep_source_row: int
    record_count: int
    duration_seconds: float
    latitude: float
    longitude: float
    east_m: float
    north_m: float
    mean_value: Optional[float]
    max_value: Optional[float]
    member_source_rows: tuple[int, ...]


def _extract_rec_metric_float(rec: MergedRecord, field_name: str) -> Optional[float]:
    if field_name in rec.numeric_values:
        val = rec.numeric_values.get(field_name)
        if val is not None and math.isfinite(float(val)):
            return float(val)
    if field_name == "confidence_score":
        return float(rec.confidence_score)
    if field_name == "uncertainty_radius_95_m" and rec.uncertainty_radius_95_m is not None:
        fv = float(rec.uncertainty_radius_95_m)
        return fv if math.isfinite(fv) else None
    if field_name == "speed_mps" and rec.speed_mps is not None:
        fv = float(rec.speed_mps)
        return fv if math.isfinite(fv) else None
    raw = rec.values.get(field_name)
    if raw is not None and str(raw).strip():
        try:
            fv = float(str(raw).strip())
        except ValueError:
            return None
        return fv if math.isfinite(fv) else None
    return None


def summarize_stationary_hubs(
    result: MergeResult,
    active_field: str = "",
    merge_radius_m: float = 45.0,
    min_records: int = 10,
) -> list[StationaryHubSummary]:
    """Consolidate co-located stationary records into proportional dwell hubs with duration & avg/peak."""
    stat_recs = [
        rec
        for rec in result.records
        if rec.latitude is not None
        and rec.longitude is not None
        and is_valid_lon_lat(float(rec.longitude), float(rec.latitude))
        and (
            rec.regime == "dwell_hold"
            or (rec.movement_mode == "stationary" and rec.dwell_cluster_id is not None)
        )
    ]
    if len(stat_recs) < min_records:
        return []

    coords = [
        (float(r.latitude), float(r.longitude))
        for r in stat_recs
        if r.latitude is not None and r.longitude is not None
    ]
    projector = MetricProjector.from_coordinates(coords)
    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]
    east_arr, north_arr = projector.forward_many(lats, lons)

    # Pass 1: greedy metric hub seeding within merge_radius_m
    centers: list[list[float]] = []  # [sum_e, sum_n, count]
    for idx in range(len(stat_recs)):
        ev = float(east_arr[idx])
        nv = float(north_arr[idx])
        best_j = -1
        best_d = merge_radius_m + 1.0
        for j, c_info in enumerate(centers):
            ce = c_info[0] / c_info[2]
            cn = c_info[1] / c_info[2]
            dist = math.hypot(ev - ce, nv - cn)
            if dist <= merge_radius_m and dist < best_d:
                best_d = dist
                best_j = j
        if best_j >= 0:
            centers[best_j][0] += ev
            centers[best_j][1] += nv
            centers[best_j][2] += 1.0
        else:
            centers.append([ev, nv, 1.0])

    # Pass 2: assign every stationary record to nearest consolidated hub center
    final_centroids = [(c[0] / c[2], c[1] / c[2]) for c in centers]
    grouped: dict[int, list[tuple[float, float, MergedRecord]]] = {}
    for idx, rec in enumerate(stat_recs):
        ev = float(east_arr[idx])
        nv = float(north_arr[idx])
        best_j = min(
            range(len(final_centroids)),
            key=lambda j: math.hypot(ev - final_centroids[j][0], nv - final_centroids[j][1]),
        )
        grouped.setdefault(best_j, []).append((ev, nv, rec))

    qualifying = [
        items
        for items in grouped.values()
        if len(items) >= min_records
    ]
    if not qualifying:
        return []

    qualifying.sort(key=lambda items: (-len(items), min(it[2].timestamp for it in items)))
    summaries: list[StationaryHubSummary] = []

    for rank, items in enumerate(qualifying, start=1):
        ordered_items = sorted(items, key=lambda it: (it[2].timestamp, it[2].source_row))
        recs = [it[2] for it in ordered_items]
        mean_e = float(np.mean([it[0] for it in ordered_items]))
        mean_n = float(np.mean([it[1] for it in ordered_items]))
        hub_lat, hub_lon = projector.to_wgs84(mean_e, mean_n)

        dur_s = 60.0
        for k in range(1, len(recs)):
            dt = float(recs[k].timestamp) - float(recs[k - 1].timestamp)
            if 0.0 < dt <= 7200.0:
                dur_s += dt
            elif dt > 7200.0:
                dur_s += 60.0

        scored_pairs = [
            (r, v)
            for r in recs
            for v in (_extract_rec_metric_float(r, active_field),)
            if v is not None
        ]
        if scored_pairs:
            vals_arr = np.asarray([p[1] for p in scored_pairs], dtype=np.float64)
            mean_v: Optional[float] = float(np.mean(vals_arr))
            max_v: Optional[float] = float(np.max(vals_arr))
            rep_rec = min(
                scored_pairs,
                key=lambda p: (abs(p[1] - float(mean_v)), p[0].source_row),
            )[0]
        else:
            mean_v = None
            max_v = None
            rep_rec = recs[len(recs) // 2]

        summaries.append(
            StationaryHubSummary(
                hub_rank=rank,
                rep_source_row=int(rep_rec.source_row),
                record_count=len(recs),
                duration_seconds=dur_s,
                latitude=float(hub_lat),
                longitude=float(hub_lon),
                east_m=mean_e,
                north_m=mean_n,
                mean_value=mean_v,
                max_value=max_v,
                member_source_rows=tuple(int(r.source_row) for r in recs),
            )
        )
    return summaries


def _build_hub_symbol_expressions(
    hubs: Sequence[StationaryHubSummary],
    has_regime: bool,
    has_source_row: bool,
) -> tuple[Optional[str], Optional[str]]:
    if not has_source_row or not hubs:
        if not has_regime:
            return None, None
        return (
            "CASE WHEN \"regime\" = 'exact_match' THEN 2.85 "
            "WHEN \"regime\" = 'dwell_hold' THEN 2.45 ELSE 2.15 END",
            "CASE WHEN \"regime\" = 'exact_match' THEN 0.48 ELSE 0.26 END",
        )

    top_hubs = list(hubs[:12])
    size_clauses: list[str] = []
    rep_ids: list[str] = []
    for h in top_hubs:
        sz_mm = min(9.0, 4.4 + 1.05 * math.log10(max(10, h.record_count)))
        size_clauses.append(f'WHEN "source_row" = {h.rep_source_row} THEN {sz_mm:.2f}')
        rep_ids.append(str(h.rep_source_row))

    if has_regime:
        size_tail = (
            "WHEN \"regime\" = 'dwell_hold' THEN 1.35 "
            "WHEN \"regime\" = 'exact_match' THEN 2.85 ELSE 2.25 END"
        )
        stroke_expr = (
            f"CASE WHEN \"source_row\" IN ({', '.join(rep_ids)}) THEN 0.68 "
            "WHEN \"regime\" = 'exact_match' THEN 0.48 ELSE 0.26 END"
        )
    else:
        size_tail = "ELSE 2.25 END"
        stroke_expr = f"CASE WHEN \"source_row\" IN ({', '.join(rep_ids)}) THEN 0.68 ELSE 0.30 END"

    size_expr = f"CASE {' '.join(size_clauses)} {size_tail}"
    return size_expr, stroke_expr


def _short_metric_label_and_unit(field_name: str) -> tuple[str, str]:
    raw = str(field_name or "").strip()
    low = raw.lower()
    if "pm 2.5" in low or "pm2.5" in low or "pm2,5" in low:
        return "PM2.5", "µg/m³"
    if "pm 10" in low or "pm10" in low:
        return "PM10", "µg/m³"
    if "pm 1" in low or "pm1" in low:
        return "PM1", "µg/m³"
    if "no2" in low:
        return "NO₂", "ppb" if "ppb" in low else ("µg/m³" if "ug" in low else "")
    if "voc" in low:
        return "VOC", "ppb" if "ppb" in low else ""
    if "aqi" in low:
        return raw.split("(")[0].strip() or "AQI", ""
    if low == "confidence_score":
        return "GPS Confidence", "%"
    if "(" in raw and raw.endswith(")"):
        name_part, unit_part = raw.rsplit("(", 1)
        clean_unit = unit_part[:-1].strip().replace("ug/m3", "µg/m³")
        return name_part.strip() or raw, clean_unit
    return raw or "Value", ""


def _apply_stationary_hub_order_and_labels(
    pts_layer: QgsVectorLayer,
    hubs: Sequence[StationaryHubSummary],
    active_field: str = "",
) -> None:
    """Order proportional hub markers above stacked stationary rows and attach clean callout pills."""
    names = set(pts_layer.fields().names())
    pts_layer.setCustomProperty("edi/stationary_hub_count", len(hubs))
    if "source_row" not in names or not hubs:
        pts_layer.setLabelsEnabled(False)
        return

    top_hubs = list(hubs[:12])
    rep_ids_csv = ", ".join(str(h.rep_source_row) for h in top_hubs)
    rend = pts_layer.renderer()
    if rend is not None and hasattr(rend, "setOrderBy") and hasattr(rend, "setOrderByEnabled"):
        if "regime" in names:
            order_expr = (
                f"CASE WHEN \"source_row\" IN ({rep_ids_csv}) THEN 2 "
                "WHEN \"regime\" = 'dwell_hold' THEN 0 ELSE 1 END"
            )
        else:
            order_expr = f"CASE WHEN \"source_row\" IN ({rep_ids_csv}) THEN 1 ELSE 0 END"
        order_by = QgsFeatureRequest.OrderBy(
            [QgsFeatureRequest.OrderByClause(order_expr, ascending=True)]
        )
        rend.setOrderBy(order_by)
        rend.setOrderByEnabled(True)

    major_hubs = [
        h for h in top_hubs if h.record_count >= 25 and h.duration_seconds >= 1800.0
    ][:4]
    badge_hubs = major_hubs if major_hubs else [h for h in top_hubs if h.record_count >= 20][:3]
    if not badge_hubs:
        pts_layer.setLabelsEnabled(False)
        return

    metric_lbl, unit_lbl = _short_metric_label_and_unit(active_field)
    unit_suffix = f" {unit_lbl}" if unit_lbl and unit_lbl != "%" else unit_lbl

    when_parts: list[str] = []
    prio_parts: list[str] = []
    for h in badge_hubs:
        if h.duration_seconds >= 3600.0:
            dur_txt = f"{h.duration_seconds / 3600.0:.1f} hr"
        else:
            dur_txt = f"{max(1.0, h.duration_seconds / 60.0):.0f} min"
        line1 = f"Stay #{h.hub_rank}  •  {dur_txt} ({h.record_count:,} readings)"
        if h.mean_value is not None and h.max_value is not None:
            if unit_lbl == "%":
                line2 = f"Mean {metric_lbl}: {h.mean_value:.0f}%  |  Max: {h.max_value:.0f}%"
            else:
                mean_s = _format_scalar_value(h.mean_value)
                max_s = _format_scalar_value(h.max_value)
                line2 = f"Mean {metric_lbl}: {mean_s}{unit_suffix}  |  Max: {max_s}"
            badge_txt = f"{line1}\n{line2}"
        else:
            badge_txt = line1
        escaped_txt = badge_txt.replace("'", "''")
        when_parts.append(f"WHEN \"source_row\" = {h.rep_source_row} THEN '{escaped_txt}'")
        prio_val = max(3, 12 - int(h.hub_rank))
        prio_parts.append(f"WHEN \"source_row\" = {h.rep_source_row} THEN {prio_val}")

    pal = QgsPalLayerSettings()
    pal.fieldName = f"CASE {' '.join(when_parts)} ELSE '' END"
    pal.isExpression = True
    pal.priority = 10
    pal_prop_ns = getattr(QgsPalLayerSettings, "Property", QgsPalLayerSettings)
    prio_prop = getattr(pal_prop_ns, "Priority", None)
    if prio_prop is not None:
        ddp = pal.dataDefinedProperties()
        ddp.setProperty(prio_prop, QgsProperty.fromExpression(f"CASE {' '.join(prio_parts)} ELSE 0 END"))
        pal.setDataDefinedProperties(ddp)
    placement_ns = getattr(Qgis, "LabelPlacement", None)
    if placement_ns is not None and hasattr(placement_ns, "AroundPoint"):
        pal.placement = placement_ns.AroundPoint
    elif hasattr(QgsPalLayerSettings, "AroundPoint"):
        pal.placement = QgsPalLayerSettings.AroundPoint  # type: ignore[attr-defined]
    pal.dist = 2.6
    pal.distUnits = QgsUnitTypes.RenderUnit.RenderMillimeters
    if hasattr(pal, "obstacleSettings"):
        obs = pal.obstacleSettings()
        if hasattr(obs, "setIsObstacle"):
            obs.setIsObstacle(True)
            pal.setObstacleSettings(obs)

    fmt = QgsTextFormat()
    font = QFont("DejaVu Sans", 6)
    font.setBold(True)
    fmt.setFont(font)
    fmt.setSize(6.5)
    if hasattr(fmt, "setLineHeight"):
        fmt.setLineHeight(1.22)
    fmt.setColor(QColor("#f8fafc"))

    bg = QgsTextBackgroundSettings()
    bg.setEnabled(True)
    bg.setType(QgsTextBackgroundSettings.ShapeType.ShapeRectangle)
    bg.setSizeType(QgsTextBackgroundSettings.SizeType.SizeBuffer)
    bg.setSize(QSizeF(1.7, 0.95))
    bg.setSizeUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    bg.setRadii(QSizeF(1.1, 1.1))
    bg.setRadiiUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    bg.setFillColor(QColor(15, 23, 42, 230))
    bg.setStrokeColor(QColor("#14b8a6"))
    bg.setStrokeWidth(0.30)
    bg.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    fmt.setBackground(bg)
    pal.setFormat(fmt)

    pts_layer.setLabeling(QgsVectorLayerSimpleLabeling(pal))
    pts_layer.setLabelsEnabled(True)


def _build_point_symbol(
    fill_color: QColor,
    has_regime: bool,
    opacity: float = 0.92,
    size_expr: Optional[str] = None,
    stroke_expr: Optional[str] = None,
) -> QgsMarkerSymbol:
    sl = QgsSimpleMarkerSymbolLayer(
        QgsSimpleMarkerSymbolLayerBase.Shape.Circle,
        2.5,
    )
    sl.setSizeUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    sl.setColor(fill_color)
    sl.setStrokeColor(QColor("#0f172a"))
    sl.setStrokeWidth(0.32)
    sl.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)

    eff_size_expr = size_expr or (
        "CASE WHEN \"regime\" = 'exact_match' THEN 2.85 "
        "WHEN \"regime\" = 'dwell_hold' THEN 2.45 ELSE 2.15 END"
        if has_regime
        else None
    )
    eff_stroke_expr = stroke_expr or (
        "CASE WHEN \"regime\" = 'exact_match' THEN 0.48 ELSE 0.26 END"
        if has_regime
        else None
    )

    if eff_size_expr:
        sl.setDataDefinedProperty(
            _prop_enum("PropertySize"),
            QgsProperty.fromExpression(eff_size_expr),
        )
    if eff_stroke_expr:
        sl.setDataDefinedProperty(
            _prop_enum("PropertyStrokeWidth"),
            QgsProperty.fromExpression(eff_stroke_expr),
        )
    if has_regime:
        sl.setDataDefinedProperty(
            _prop_enum("PropertyStrokeStyle"),
            QgsProperty.fromExpression(
                "CASE WHEN \"regime\" = 'boundary_hold' THEN 'dash' ELSE 'solid' END"
            ),
        )

    sym = QgsMarkerSymbol([sl])
    sym.setOpacity(opacity)
    return sym


def _find_indoor_jitter_segment_ids(
    result: MergeResult,
    hubs: Sequence[StationaryHubSummary],
) -> list[int]:
    """Identify short indoor Wi-Fi/GNSS bounce segments entirely inside major stationary hubs."""
    major = [h for h in hubs if h.record_count >= 25 and h.duration_seconds >= 1800.0]
    if not major or not result.segments:
        return []
    jitter_ids: list[int] = []
    for seg in result.segments:
        if seg.length_m >= 135.0 or not seg.coordinates:
            continue
        for h in major:
            cos_lat = math.cos(math.radians(h.latitude))
            inside = True
            for pt in seg.coordinates:
                dx = (float(pt.lon) - h.longitude) * 111320.0 * cos_lat
                dy = (float(pt.lat) - h.latitude) * 110574.0
                if math.hypot(dx, dy) > 90.0:
                    inside = False
                    break
            if inside:
                jitter_ids.append(int(seg.segment_id))
                break
    return jitter_ids


def _build_route_symbol(
    core_color: QColor,
    has_location_method: bool,
    opacity: float = 0.92,
    has_length_m: bool = False,
    hidden_segment_ids: Sequence[int] = (),
) -> QgsLineSymbol:
    dash_expr = (
        "CASE WHEN \"location_method\" IN "
        "('boundary_anchor_hold', 'corridor_metro', 'linear_fallback') "
        "THEN 'dash' ELSE 'solid' END"
    )
    hide_csv = ", ".join(str(int(sid)) for sid in hidden_segment_ids[:400])

    casing = QgsSimpleLineSymbolLayer(QColor("#0f172a"), 1.12, PEN_SOLID)
    casing.setWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    casing.setPenCapStyle(CAP_ROUND)
    casing.setPenJoinStyle(JOIN_ROUND)
    if has_location_method:
        casing.setDataDefinedProperty(
            _prop_enum("PropertyStrokeStyle"),
            QgsProperty.fromExpression(dash_expr),
        )
    if hide_csv:
        casing.setDataDefinedProperty(
            _prop_enum("PropertyWidth"),
            QgsProperty.fromExpression(
                f"CASE WHEN \"segment_id\" IN ({hide_csv}) THEN 0.0 ELSE 1.12 END"
            ),
        )
    casing.setLocked(True)

    core = QgsSimpleLineSymbolLayer(core_color, 0.72, PEN_SOLID)
    core.setWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    core.setPenCapStyle(CAP_ROUND)
    core.setPenJoinStyle(JOIN_ROUND)
    if has_location_method:
        core.setDataDefinedProperty(
            _prop_enum("PropertyStrokeStyle"),
            QgsProperty.fromExpression(dash_expr),
        )
    if hide_csv:
        core.setDataDefinedProperty(
            _prop_enum("PropertyWidth"),
            QgsProperty.fromExpression(
                f"CASE WHEN \"segment_id\" IN ({hide_csv}) THEN 0.0 ELSE 0.72 END"
            ),
        )

    arrow_head = QgsSimpleMarkerSymbolLayer(
        QgsSimpleMarkerSymbolLayerBase.Shape.ArrowHeadFilled,
        1.95,
    )
    arrow_head.setSizeUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    arrow_head.setColor(QColor("#0f172a"))
    arrow_head.setStrokeColor(QColor("#ffffff"))
    arrow_head.setStrokeWidth(0.28)
    arrow_head.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    if hide_csv and has_length_m:
        arrow_expr = (
            f"CASE WHEN \"segment_id\" IN ({hide_csv}) OR \"length_m\" < 22 THEN 0.0 "
            "WHEN \"length_m\" < 55 THEN 1.45 ELSE 1.95 END"
        )
        arrow_head.setDataDefinedProperty(
            _prop_enum("PropertySize"),
            QgsProperty.fromExpression(arrow_expr),
        )
    elif has_length_m:
        arrow_head.setDataDefinedProperty(
            _prop_enum("PropertySize"),
            QgsProperty.fromExpression(
                'CASE WHEN "length_m" < 22 THEN 0.0 WHEN "length_m" < 55 THEN 1.45 ELSE 1.95 END'
            ),
        )
    arrow_marker = QgsMarkerSymbol([arrow_head])

    marker_line = QgsMarkerLineSymbolLayer(True, 20.0)
    marker_line.setIntervalUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    if hasattr(marker_line, "setAverageAngleLength"):
        marker_line.setAverageAngleLength(4.0)
    marker_line.setSubSymbol(arrow_marker)
    marker_line.setLocked(True)

    line_sym = QgsLineSymbol([casing, core, marker_line])
    line_sym.setOpacity(opacity)
    return line_sym


def _build_surface_fill_symbol(fill_color: QColor, opacity: float = 0.38) -> QgsFillSymbol:
    sl = QgsSimpleFillSymbolLayer(
        fill_color,
        BRUSH_SOLID,
        QColor(30, 41, 59, 130),
        PEN_SOLID,
        0.16,
    )
    sl.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    sym = QgsFillSymbol([sl])
    sym.setOpacity(opacity)
    return sym


def _compute_break_tol(min_v: float, max_v: float) -> float:
    span = max(1e-300, float(max_v) - float(min_v))
    max_abs = max(abs(float(min_v)), abs(float(max_v)))
    return min(0.05 * span, max(1e-9 * span, 1e-12 * max_abs))


def _count_scale_distinct(sorted_vals: Sequence[float], tol: float) -> int:
    if not sorted_vals:
        return 0
    count = 1
    last = float(sorted_vals[0])
    for val in sorted_vals[1:]:
        fv = float(val)
        if fv > last + tol:
            count += 1
            last = fv
    return count


def _format_scalar_value(val: float) -> str:
    fval = float(val)
    if fval == 0.0:
        return "0.00"
    if 1e-2 <= abs(fval) < 1e7:
        return f"{fval:.2f}"
    txt = f"{fval:.4g}"
    return "0" if txt in {"-0", "-0.0"} else txt


def _format_bound_num(val: float, decimals: int) -> str:
    if abs(val) < 0.5 * (10.0 ** (-decimals)):
        val = 0.0
    txt = f"{val:.{decimals}f}"
    if decimals > 0 and "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return "0" if txt in {"-0", ""} else txt


def _format_sigfig_num(val: float, sigfigs: int) -> str:
    if val == 0.0:
        return "0"
    txt = f"{float(val):.{sigfigs}g}"
    return "0" if txt in {"-0", "-0.0"} else txt


def _format_breaks_sigfigs(breaks: Sequence[float], zero_snap_tol: float) -> list[str]:
    snapped = [0.0 if abs(float(b)) <= zero_snap_tol else float(b) for b in breaks]
    for sig in range(3, 18):
        cand = [_format_sigfig_num(b, sig) for b in snapped]
        ok = True
        for k, b_val in enumerate(snapped):
            if b_val != 0.0 and float(cand[k]) == 0.0:
                ok = False
                break
        if ok:
            for k in range(len(snapped) - 1):
                if snapped[k] < snapped[k + 1] and (
                    cand[k] == cand[k + 1] or float(cand[k]) >= float(cand[k + 1])
                ):
                    ok = False
                    break
        if ok:
            return cand
    return [f"{b:.17g}" for b in snapped]


def _format_graduated_breaks(breaks: Sequence[float], span: float) -> list[str]:
    """Format contiguous break boundaries with shared-boundary contiguity and strict monotonicity."""
    if not breaks:
        return []
    if len(breaks) == 1:
        return [_format_scalar_value(breaks[0])]

    max_abs = max(abs(float(b)) for b in breaks)
    eff_span = abs(float(span))
    zero_snap_tol = 1e-12 * max(eff_span, max_abs)

    if max_abs < 1e-3 or max_abs >= 1e7 or eff_span < 1e-4:
        return _format_breaks_sigfigs(breaks, zero_snap_tol)

    snapped = [0.0 if abs(float(b)) <= zero_snap_tol else float(b) for b in breaks]
    if eff_span >= 25.0:
        all_int = all(abs(b - round(b)) < 1e-6 for b in snapped)
        base_dec = 0 if all_int else 1
    elif eff_span >= 2.0:
        base_dec = 1
    elif eff_span >= 0.2:
        base_dec = 2
    else:
        base_dec = 3

    b_dec = [base_dec for _ in snapped]
    use_sigfig_at = [False for _ in snapped]
    sigfig_at = [3 for _ in snapped]

    for k, fb in enumerate(snapped):
        if fb != 0.0:
            while b_dec[k] < 8 and float(_format_bound_num(fb, b_dec[k])) == 0.0:
                b_dec[k] += 1
            if float(_format_bound_num(fb, b_dec[k])) == 0.0:
                use_sigfig_at[k] = True

    def _fmt_at(idx: int) -> str:
        if use_sigfig_at[idx]:
            return _format_sigfig_num(snapped[idx], sigfig_at[idx])
        return _format_bound_num(snapped[idx], b_dec[idx])

    for _ in range(28):
        s_breaks = [_fmt_at(k) for k in range(len(snapped))]
        changed = False
        exceeded = False
        for k in range(len(snapped) - 1):
            if snapped[k] < snapped[k + 1] and (
                s_breaks[k] == s_breaks[k + 1] or float(s_breaks[k]) >= float(s_breaks[k + 1])
            ):
                if use_sigfig_at[k] or use_sigfig_at[k + 1]:
                    sigfig_at[k] = min(17, sigfig_at[k] + 1)
                    sigfig_at[k + 1] = min(17, sigfig_at[k + 1] + 1)
                    use_sigfig_at[k] = True
                    use_sigfig_at[k + 1] = True
                elif b_dec[k] < b_dec[k + 1]:
                    b_dec[k] += 1
                elif b_dec[k + 1] < b_dec[k]:
                    b_dec[k + 1] += 1
                else:
                    b_dec[k] += 1
                    b_dec[k + 1] += 1
                if b_dec[k] > 8 or b_dec[k + 1] > 8:
                    exceeded = True
                    break
                changed = True
        if exceeded:
            return _format_breaks_sigfigs(snapped, zero_snap_tol)
        if not changed:
            return s_breaks

    return _format_breaks_sigfigs(snapped, zero_snap_tol)


def _format_graduated_range_label(lo: float, hi: float, span: float) -> str:
    if lo == hi or math.isclose(lo, hi, rel_tol=1e-12, abs_tol=0.0):
        return _format_scalar_value(lo)
    s_breaks = _format_graduated_breaks([lo, hi], span)
    return f"{s_breaks[0]} - {s_breaks[1]}"


def _build_graduated_renderer(
    layer: QgsVectorLayer,
    col_name: str,
    symbol_factory: object,
    ramp_name: str,
    classification: str,
    classes: int,
    use_who_bands: bool,
    opacity: float,
    semantic_field_name: Optional[str] = None,
) -> tuple[QgsGraduatedSymbolRenderer, list[tuple[float, float, str, str]]]:
    """Construct a verified QgsGraduatedSymbolRenderer and return (renderer, [(lo, hi, hex, label)])."""
    make_sym = symbol_factory  # callable(QColor) -> QgsSymbol
    finite_vals = _extract_finite_column_values(layer, col_name)
    ramp = resolve_color_ramp(ramp_name)

    if use_who_bands:
        bands = resolve_who_aqi_bands(semantic_field_name or col_name, finite_vals)
        ranges: list[QgsRendererRange] = []
        for lo, hi, hex_col, label in bands:
            sym = make_sym(QColor(hex_col))  # type: ignore[operator]
            sym.setOpacity(opacity)
            ranges.append(QgsRendererRange(lo, hi, sym, label))
        rend = QgsGraduatedSymbolRenderer(col_name, ranges)
        rend.setSourceColorRamp(ramp)
        return rend, bands

    if not finite_vals:
        c_mid = ramp.color(0.5)
        sym = make_sym(c_mid)  # type: ignore[operator]
        sym.setOpacity(opacity)
        single = QgsRendererRange(0.0, 1.0, sym, "No valid data")
        rend = QgsGraduatedSymbolRenderer(col_name, [single])
        rend.setSourceColorRamp(ramp)
        return rend, [(0.0, 1.0, c_mid.name(), "No valid data")]

    sorted_vals = sorted(finite_vals)
    min_v = sorted_vals[0]
    max_v = sorted_vals[-1]
    if min_v == max_v or math.isclose(min_v, max_v, rel_tol=1e-12, abs_tol=0.0):
        c_mid = ramp.color(0.5)
        sym = make_sym(c_mid)  # type: ignore[operator]
        sym.setOpacity(opacity)
        lbl = _format_scalar_value(min_v)
        single = QgsRendererRange(min_v, max_v, sym, lbl)
        rend = QgsGraduatedSymbolRenderer(col_name, [single])
        rend.setSourceColorRamp(ramp)
        return rend, [(min_v, max_v, c_mid.name(), lbl)]

    span = max(1e-300, max_v - min_v)
    tol = _compute_break_tol(min_v, max_v)
    n_unique = _count_scale_distinct(sorted_vals, tol)
    eff_classes = max(2, min(int(max(2, classes)), n_unique))

    base_sym = make_sym(ramp.color(0.5))  # type: ignore[operator]
    base_sym.setOpacity(opacity)

    rend = QgsGraduatedSymbolRenderer(col_name)
    rend.setSourceSymbol(base_sym.clone())
    rend.setSourceColorRamp(ramp.clone())
    method = _select_classification_method(classification, finite_vals)
    rend.setClassificationMethod(method)
    rend.updateClasses(layer, eff_classes)

    valid_ranges = [
        r
        for r in rend.ranges()
        if math.isfinite(r.lowerValue()) and math.isfinite(r.upperValue())
    ]
    if not valid_ranges:
        rend.setClassificationMethod(QgsClassificationQuantile())
        rend.updateClasses(layer, eff_classes)
        valid_ranges = [
            r
            for r in rend.ranges()
            if math.isfinite(r.lowerValue()) and math.isfinite(r.upperValue())
        ]

    # Deduplicate collapsed/tied break points and discard logarithmic overshoots >= max_v - tol
    dedup_breaks: list[float] = [float(min_v)]
    for rng in valid_ranges:
        up = float(rng.upperValue())
        if dedup_breaks[-1] + tol < up < max_v - tol:
            dedup_breaks.append(up)
    if max_v > dedup_breaks[-1] + tol:
        dedup_breaks.append(float(max_v))
    elif len(dedup_breaks) == 1:
        dedup_breaks.append(float(max_v))

    if len(dedup_breaks) < 2:
        dedup_breaks = [float(min_v), float(max_v)]

    # If lower-bound ties or C++ sub-1e-9 epsilons collapsed bins despite >= 2 distinct values,
    # subdivide the positive tail or insert a clean interior midpoint split for 2-value spikes.
    if len(dedup_breaks) - 1 < min(3, eff_classes) and n_unique >= 2:
        tail_vals = [v for v in sorted_vals if v > min_v + tol]
        if _count_scale_distinct(tail_vals, tol) >= 2:
            arr_tail = np.asarray(tail_vals, dtype=np.float64)
            pcts = np.linspace(0.0, 100.0, eff_classes)
            rebuilt = [float(min_v)]
            for qv in np.percentile(arr_tail, pcts):
                fq = float(qv)
                if rebuilt[-1] + tol < fq < max_v - tol:
                    rebuilt.append(fq)
            if max_v > rebuilt[-1] + tol:
                rebuilt.append(float(max_v))
            elif len(rebuilt) == 1:
                rebuilt.append(float(max_v))
            if len(rebuilt) > len(dedup_breaks):
                dedup_breaks = rebuilt
        elif len(tail_vals) == 1 and n_unique == 2 and eff_classes >= 2 and len(dedup_breaks) == 2:
            mid = 0.5 * (min_v + max_v)
            if min_v + tol < mid < max_v - tol:
                dedup_breaks = [float(min_v), float(mid), float(max_v)]

        if len(dedup_breaks) == 2 and eff_classes >= 2 and n_unique >= 2:
            mid = 0.5 * (min_v + max_v)
            if min_v + tol < mid < max_v - tol:
                dedup_breaks = [float(min_v), float(mid), float(max_v)]

    n_rng = len(dedup_breaks) - 1
    s_breaks = _format_graduated_breaks(dedup_breaks, span)
    dedup_ranges: list[QgsRendererRange] = []
    extracted_specs: list[tuple[float, float, str, str]] = []
    for idx in range(n_rng):
        lo = dedup_breaks[idx]
        hi = dedup_breaks[idx + 1]
        frac = 0.5 if n_rng <= 1 else float(idx) / float(n_rng - 1)
        col = ramp.color(frac)
        sym = make_sym(col)  # type: ignore[operator]
        sym.setOpacity(opacity)
        lbl = f"{s_breaks[idx]} - {s_breaks[idx + 1]}"
        dedup_ranges.append(QgsRendererRange(lo, hi, sym, lbl))
        extracted_specs.append((lo, hi, col.name(), lbl))

    final_rend = QgsGraduatedSymbolRenderer(col_name, dedup_ranges)
    final_rend.setSourceSymbol(base_sym)
    final_rend.setSourceColorRamp(ramp.clone())
    final_rend.setClassificationMethod(_select_classification_method(classification, finite_vals))
    return final_rend, extracted_specs


def _style_anchors_layer(anchors_layer: QgsVectorLayer) -> None:
    halo_ring = QgsSimpleMarkerSymbolLayer(
        QgsSimpleMarkerSymbolLayerBase.Shape.Circle,
        2.15,
    )
    halo_ring.setSizeUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    halo_ring.setColor(QColor(255, 255, 255, 0))
    halo_ring.setStrokeColor(QColor("#ffffff"))
    halo_ring.setStrokeWidth(0.38)
    halo_ring.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)

    outer_ring = QgsSimpleMarkerSymbolLayer(
        QgsSimpleMarkerSymbolLayerBase.Shape.Circle,
        1.85,
    )
    outer_ring.setSizeUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    outer_ring.setColor(QColor(14, 165, 233, 28))
    outer_ring.setStrokeColor(QColor("#334155"))
    outer_ring.setStrokeWidth(0.28)
    outer_ring.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)

    cross = QgsSimpleMarkerSymbolLayer(
        QgsSimpleMarkerSymbolLayerBase.Shape.Cross,
        1.05,
    )
    cross.setSizeUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    cross.setStrokeColor(QColor("#334155"))
    cross.setStrokeWidth(0.24)
    cross.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)

    sym = QgsMarkerSymbol([halo_ring, outer_ring, cross])
    sym.setOpacity(0.62)
    anchors_layer.setRenderer(QgsSingleSymbolRenderer(sym))
    if hasattr(anchors_layer, "setMapTipTemplate"):
        anchors_layer.setMapTipTemplate(
            "<div style='font-family:Segoe UI,sans-serif;font-size:8pt;padding:4px 6px;'>"
            "<b>Observed Phone GPS Fix</b><br/>"
            "UTC: [% coalesce(\"utc_time\", \"timestamp\") %]</div>"
        )


def _style_uncertainty_layer(uncertainty_layer: QgsVectorLayer) -> None:
    fill = QgsSimpleFillSymbolLayer(
        QColor(14, 165, 233, 18),
        BRUSH_SOLID,
        QColor(3, 105, 161, 195),
        PEN_DASH,
        0.28,
    )
    fill.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
    sym = QgsFillSymbol([fill])
    uncertainty_layer.setRenderer(QgsSingleSymbolRenderer(sym))


def _style_kml_layer(kml_layer: QgsVectorLayer) -> None:
    gtype = kml_layer.geometryType()
    if gtype == QgsWkbTypes.GeometryType.LineGeometry:
        casing = QgsSimpleLineSymbolLayer(QColor("#ffffff"), 1.35, PEN_SOLID)
        casing.setWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
        casing.setPenCapStyle(CAP_ROUND)
        casing.setPenJoinStyle(JOIN_ROUND)
        dash = QgsSimpleLineSymbolLayer(QColor("#d97706"), 0.85, PEN_DASH)
        dash.setWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
        dash.setPenCapStyle(CAP_ROUND)
        dash.setPenJoinStyle(JOIN_ROUND)
        sym = QgsLineSymbol([casing, dash])
        sym.setOpacity(0.90)
        kml_layer.setRenderer(QgsSingleSymbolRenderer(sym))
    elif gtype == QgsWkbTypes.GeometryType.PointGeometry:
        marker = QgsSimpleMarkerSymbolLayer(
            QgsSimpleMarkerSymbolLayerBase.Shape.Diamond,
            2.4,
        )
        marker.setSizeUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
        marker.setColor(QColor(245, 158, 11, 165))
        marker.setStrokeColor(QColor("#78350f"))
        marker.setStrokeWidth(0.32)
        marker.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
        sym_pt = QgsMarkerSymbol([marker])
        sym_pt.setOpacity(0.90)
        kml_layer.setRenderer(QgsSingleSymbolRenderer(sym_pt))
    elif gtype == QgsWkbTypes.GeometryType.PolygonGeometry:
        poly = QgsSimpleFillSymbolLayer(
            QColor(245, 158, 11, 38),
            BRUSH_SOLID,
            QColor("#b45309"),
            PEN_DASH,
            0.35,
        )
        poly.setStrokeWidthUnit(QgsUnitTypes.RenderUnit.RenderMillimeters)
        kml_layer.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol([poly])))


def _build_sql_color_case_expr(
    col_name: str,
    specs: Sequence[tuple[float, float, str, str]],
) -> str:
    if not specs:
        return "'#21918c'"
    if len(specs) == 1:
        return f"'{specs[0][2]}'"
    qcol = _quote_ident(col_name)
    clauses: list[str] = []
    for _, hi, hex_col, _ in specs[:-1]:
        clauses.append(f"WHEN {qcol} <= {hi:.17g} THEN '{hex_col}'")
    default_hex = specs[-1][2]
    return f"CASE {' '.join(clauses)} ELSE '{default_hex}' END"


def _apply_25d_surface_renderer(
    surface_layer: QgsVectorLayer,
    col_name: str,
    specs: Sequence[tuple[float, float, str, str]],
) -> None:
    unit_per_meter = (1.0 / 111320.0) if surface_layer.crs().isGeographic() else 1.0
    finite_vals = _extract_finite_column_values(surface_layer, col_name)
    qcol = _quote_ident(col_name)

    min_h = 10.0 * unit_per_meter
    max_h = 62.0 * unit_per_meter
    mid_h = 24.0 * unit_per_meter

    if len(finite_vals) >= 2:
        arr = np.asarray(finite_vals, dtype=np.float64)
        vmin = float(np.min(arr))
        vmax = float(np.max(arr))
        vp95 = float(np.percentile(arr, 95.0))
        tol_25d = max(1e-300, 1e-12 * max(vmax - vmin, abs(vmin), abs(vmax)))
        if vp95 <= vmin + tol_25d:
            vp95 = vmax
        if vp95 > vmin + tol_25d:
            height_expr = (
                f"clamp({min_h:.17g}, "
                f"scale_linear(coalesce({qcol}, {vmin:.17g}), "
                f"{vmin:.17g}, {vp95:.17g}, {min_h:.17g}, {max_h:.17g}), "
                f"{max_h:.17g})"
            )
        else:
            height_expr = f"{mid_h:.17g}"
    elif surface_layer.fields().indexFromName("extrude_height_m") >= 0:
        height_expr = f'coalesce("extrude_height_m", 24.0) * {unit_per_meter:.17g}'
    else:
        height_expr = f"{mid_h:.17g}"

    QgsExpressionContextUtils.setLayerVariable(surface_layer, "qgis_25d_height", height_expr)
    QgsExpressionContextUtils.setLayerVariable(surface_layer, "qgis_25d_angle", 70)

    r25 = Qgs25DRenderer()
    # Disable built-in grey @symbol_color wall shading & raster blur drop-shadow so SVG/PDF stay 100% vector
    r25.setWallShadingEnabled(False)
    r25.setShadowEnabled(False)

    color_expr = _build_sql_color_case_expr(col_name, specs)
    wall_fill_expr = f"darker({color_expr}, 138)"
    wall_stroke_expr = f"darker({color_expr}, 162)"

    syms = r25.symbols(QgsRenderContext())
    if syms:
        s0 = syms[0]
        for idx in range(s0.symbolLayerCount()):
            sl = s0.symbolLayer(idx)
            geom_expr = sl.geometryExpression().lower() if hasattr(sl, "geometryExpression") else ""
            sub = sl.subSymbol()
            if sub is None or sub.symbolLayerCount() == 0:
                continue
            leaf = sub.symbolLayer(0)
            if "translate" in geom_expr or (not geom_expr and idx == 2):
                leaf.setDataDefinedProperty(
                    _prop_enum("PropertyFillColor"),
                    QgsProperty.fromExpression(color_expr),
                )
                leaf.setDataDefinedProperty(
                    _prop_enum("PropertyStrokeColor"),
                    QgsProperty.fromExpression("'#0f172a'"),
                )
            elif "extrude" in geom_expr or (not geom_expr and idx == 1):
                leaf.setDataDefinedProperty(
                    _prop_enum("PropertyFillColor"),
                    QgsProperty.fromExpression(wall_fill_expr),
                )
                leaf.setDataDefinedProperty(
                    _prop_enum("PropertyStrokeColor"),
                    QgsProperty.fromExpression(wall_stroke_expr),
                )

    surface_layer.setRenderer(r25)


_EXTRUDED_25D_TOKENS: frozenset[str] = frozenset(
    {
        "extruded_25d",
        "columns_25d",
        "column_25d",
        "hex_25d",
        "dwell_25d",
        "2.5d",
        "25d",
        "columns",
        "extruded_columns",
        "2.5d_columns",
    }
)


def _is_extruded_25d_mode(bundle: "LayerBundle", surface_layer: QgsVectorLayer) -> bool:
    bundle_mode = str(getattr(bundle, "surface_mode", "") or "").strip().lower()
    if bundle_mode in _EXTRUDED_25D_TOKENS:
        return True
    prop_mode = str(surface_layer.customProperty("surface_mode", "") or "").strip().lower()
    if prop_mode in _EXTRUDED_25D_TOKENS:
        return True
    low_name = surface_layer.name().lower()
    if "2.5d" in low_name or "25d" in low_name:
        return True
    return isinstance(surface_layer.renderer(), Qgs25DRenderer)


def pick_default_target_field(
    result: MergeResult,
    target_field: Optional[str] = None,
) -> str:
    """Return explicit target_field if non-empty, else preferred primary pollutant or first numeric field."""
    req = str(target_field or "").strip()
    if req:
        return req
    for col in result.numeric_fields:
        low = col.lower()
        if "aqi" not in low and any(
            k in low for k in ("pm 2.5", "pm2.5", "pm 10", "pm10", "no2", "pm 1")
        ):
            return col
    if result.numeric_fields:
        return result.numeric_fields[0]
    return "confidence_score"


def _apply_publication_symbology_impl(
    bundle: "LayerBundle",
    result: MergeResult,
    field_name: str,
    ramp_name: str = "Viridis",
    classification: str = "Quantile",
    classes: int = 7,
    use_who_bands: bool = False,
    persist_gpkg: bool = True,
) -> None:
    active_field = pick_default_target_field(result, field_name)
    effective_field = active_field

    # 1. Observed GPS Anchors
    if is_layer_alive(bundle.anchors_layer) and isinstance(bundle.anchors_layer, QgsVectorLayer):
        _style_anchors_layer(bundle.anchors_layer)

    # 2. Sensor Measurements
    if is_layer_alive(bundle.points_layer) and isinstance(bundle.points_layer, QgsVectorLayer):
        pts_layer = bundle.points_layer
        pts_col_map = parse_layer_field_col_map(pts_layer)
        rev_pts_col_map = {v: k for k, v in pts_col_map.items()}
        direct_pts_col = _resolve_layer_metric_field(
            pts_layer,
            active_field,
            fallback_candidates=(),
        )
        pts_col = direct_pts_col or _resolve_layer_metric_field(
            pts_layer,
            "",
            fallback_candidates=(*result.numeric_fields, "confidence_score", "regime"),
        )
        if direct_pts_col is not None:
            logical_pts_field = rev_pts_col_map.get(direct_pts_col, active_field)
        elif pts_col is not None:
            logical_pts_field = rev_pts_col_map.get(pts_col, pts_col)
            has_direct_elsewhere = (
                (
                    is_layer_alive(bundle.routes_layer)
                    and isinstance(bundle.routes_layer, QgsVectorLayer)
                    and _resolve_layer_metric_field(bundle.routes_layer, active_field) is not None
                )
                or (
                    is_layer_alive(bundle.surface_layer)
                    and isinstance(bundle.surface_layer, QgsVectorLayer)
                    and _resolve_layer_metric_field(bundle.surface_layer, active_field) is not None
                )
            )
            if not has_direct_elsewhere:
                effective_field = logical_pts_field
        else:
            logical_pts_field = active_field

        pts_layer.setCustomProperty("edi/active_field", logical_pts_field)
        pts_layer.setCustomProperty(
            "edi/active_layer_col",
            pts_col if pts_col is not None else "__single__",
        )
        pts_names = set(pts_layer.fields().names())
        has_regime = "regime" in pts_names
        has_source_row = "source_row" in pts_names
        hubs = summarize_stationary_hubs(result, logical_pts_field) if has_source_row else []
        hub_size_expr, hub_stroke_expr = _build_hub_symbol_expressions(
            hubs,
            has_regime=has_regime,
            has_source_row=has_source_row,
        )

        def _make_pt_sym(col_val: QColor) -> QgsMarkerSymbol:
            return _build_point_symbol(
                col_val,
                has_regime=has_regime,
                opacity=0.92,
                size_expr=hub_size_expr,
                stroke_expr=hub_stroke_expr,
            )

        if pts_col is not None and _is_field_categorical(pts_layer, pts_col, result):
            cats = _extract_distinct_categories(pts_layer, pts_col)
            if not cats and pts_col == "regime":
                cats = ["exact_match", "dwell_hold", "transit_interpolated", "boundary_hold"]
            elif not cats:
                cats = ["observed"]
            cat_items: list[QgsRendererCategory] = []
            for idx, cval in enumerate(cats):
                col = QColor(OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)])
                cat_items.append(QgsRendererCategory(cval, _make_pt_sym(col), cval))
            pts_layer.setRenderer(QgsCategorizedSymbolRenderer(pts_col, cat_items))
        elif pts_col is not None:
            grad_rend, _ = _build_graduated_renderer(
                layer=pts_layer,
                col_name=pts_col,
                symbol_factory=_make_pt_sym,
                ramp_name=ramp_name,
                classification=classification,
                classes=classes,
                use_who_bands=use_who_bands,
                opacity=0.92,
                semantic_field_name=logical_pts_field,
            )
            pts_layer.setRenderer(grad_rend)
        else:
            pts_layer.setRenderer(QgsSingleSymbolRenderer(_make_pt_sym(QColor("#0d9488"))))
        _apply_stationary_hub_order_and_labels(pts_layer, hubs, logical_pts_field)
        if hasattr(pts_layer, "setMapTipTemplate") and pts_col is not None:
            m_lbl, u_lbl = _short_metric_label_and_unit(logical_pts_field)
            q_pts_col = _quote_ident(pts_col)
            u_suf = f" {u_lbl}" if u_lbl and u_lbl != "%" else u_lbl
            pts_layer.setMapTipTemplate(
                "<div style='font-family:Segoe UI,sans-serif;font-size:8pt;padding:4px 6px;'>"
                f"<b>{m_lbl}:</b> [% round({q_pts_col}, 2) %]{u_suf}<br/>"
                "<b>Mode:</b> [% \"regime\" %] ([% \"movement_mode\" %])<br/>"
                "<b>GPS Confidence:</b> [% round(\"confidence_score\", 0) %]%</div>"
            )

    # 3. Directional Trajectory Segments
    if is_layer_alive(bundle.routes_layer) and isinstance(bundle.routes_layer, QgsVectorLayer):
        rts_layer = bundle.routes_layer
        rts_field_names = set(rts_layer.fields().names())
        has_loc_method = "location_method" in rts_field_names
        has_len_m = "length_m" in rts_field_names
        has_seg_id = "segment_id" in rts_field_names
        rts_hubs = summarize_stationary_hubs(result, effective_field) if has_seg_id else []
        jitter_ids = _find_indoor_jitter_segment_ids(result, rts_hubs) if has_seg_id else []
        rts_col = _resolve_layer_metric_field(rts_layer, effective_field)
        if rts_col is not None and _is_field_categorical(rts_layer, rts_col, result):
            cats = _extract_distinct_categories(rts_layer, rts_col)
            if cats:
                cat_items = []
                for idx, cval in enumerate(cats):
                    col = QColor(OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)])
                    sym_line = _build_route_symbol(
                        col,
                        has_location_method=has_loc_method,
                        opacity=0.92,
                        has_length_m=has_len_m,
                        hidden_segment_ids=jitter_ids,
                    )
                    cat_items.append(QgsRendererCategory(cval, sym_line, cval))
                rts_layer.setRenderer(QgsCategorizedSymbolRenderer(rts_col, cat_items))
            else:
                rts_layer.setRenderer(
                    QgsSingleSymbolRenderer(
                        _build_route_symbol(
                            QColor("#0d9488"),
                            has_location_method=has_loc_method,
                            opacity=0.92,
                            has_length_m=has_len_m,
                            hidden_segment_ids=jitter_ids,
                        )
                    )
                )
        elif rts_col is not None and _extract_finite_column_values(rts_layer, rts_col):
            grad_rts, _ = _build_graduated_renderer(
                layer=rts_layer,
                col_name=rts_col,
                symbol_factory=lambda c: _build_route_symbol(
                    c,
                    has_location_method=has_loc_method,
                    opacity=0.92,
                    has_length_m=has_len_m,
                    hidden_segment_ids=jitter_ids,
                ),
                ramp_name=ramp_name,
                classification=classification,
                classes=classes,
                use_who_bands=use_who_bands,
                opacity=0.92,
                semantic_field_name=effective_field,
            )
            rts_layer.setRenderer(grad_rts)
        else:
            rts_layer.setRenderer(
                QgsSingleSymbolRenderer(
                    _build_route_symbol(
                        QColor("#0d9488"),
                        has_location_method=has_loc_method,
                        opacity=0.92,
                        has_length_m=has_len_m,
                        hidden_segment_ids=jitter_ids,
                    )
                )
            )
        if hasattr(rts_layer, "setMapTipTemplate"):
            rts_layer.setMapTipTemplate(
                "<div style='font-family:Segoe UI,sans-serif;font-size:8pt;padding:4px 6px;'>"
                "<b>Street Segment #[% \"segment_id\" %]</b> ([% \"movement_mode\" %])<br/>"
                "Length: [% round(\"length_m\", 1) %] m &middot; "
                "Speed: [% round(\"speed_kmh\", 1) %] km/h</div>"
            )

    # 4. 95% Positional Uncertainty Ellipses
    if is_layer_alive(bundle.uncertainty_layer) and isinstance(bundle.uncertainty_layer, QgsVectorLayer):
        _style_uncertainty_layer(bundle.uncertainty_layer)

    # 5. Urban Exposure Surface (Hex Grid / Corridor Ribbon / De-duplicated 2.5D Columns)
    if is_layer_alive(bundle.surface_layer) and isinstance(bundle.surface_layer, QgsVectorLayer):
        surf_layer = bundle.surface_layer
        raw_surf_map = surf_layer.customProperty("edi/field_col_map", None)
        has_surf_map = raw_surf_map is not None and str(raw_surf_map).strip() != ""
        surf_fallbacks = () if has_surf_map else ("mean_value", "value", "mean_confidence")
        surf_col = _resolve_layer_metric_field(
            surf_layer,
            effective_field,
            fallback_candidates=surf_fallbacks,
        )
        is_25d = _is_extruded_25d_mode(bundle, surf_layer)
        if surf_col is not None and not _is_field_categorical(surf_layer, surf_col, result):
            grad_surf, surf_specs = _build_graduated_renderer(
                layer=surf_layer,
                col_name=surf_col,
                symbol_factory=lambda c: _build_surface_fill_symbol(c, opacity=0.38),
                ramp_name=ramp_name,
                classification=classification,
                classes=classes,
                use_who_bands=use_who_bands,
                opacity=0.38,
                semantic_field_name=effective_field,
            )
            if is_25d:
                _apply_25d_surface_renderer(surf_layer, surf_col, surf_specs)
            else:
                surf_layer.setRenderer(grad_surf)
        elif surf_col is not None:
            cats = _extract_distinct_categories(surf_layer, surf_col) or ["surface"]
            cat_items = [
                QgsRendererCategory(
                    cval,
                    _build_surface_fill_symbol(
                        QColor(OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]),
                        opacity=0.38,
                    ),
                    cval,
                )
                for idx, cval in enumerate(cats)
            ]
            surf_layer.setRenderer(QgsCategorizedSymbolRenderer(surf_col, cat_items))
        elif is_25d:
            _apply_25d_surface_renderer(
                surf_layer,
                "extrude_height_m",
                [(0.0, 100.0, "#0d9488", "surface")],
            )
        else:
            surf_layer.setRenderer(
                QgsSingleSymbolRenderer(
                    _build_surface_fill_symbol(QColor("#0d9488"), opacity=0.45)
                )
            )

    # 6. Reference KML/GPX Trajectory
    if is_layer_alive(bundle.kml_layer) and isinstance(bundle.kml_layer, QgsVectorLayer):
        _style_kml_layer(bundle.kml_layer)

    if persist_gpkg:
        # Pass 1: Persist updated default styles to GeoPackage layer_styles across all bundle layers
        gpkg_paths: set[Path] = set()
        for lyr in bundle.all_layers():
            if save_layer_default_style(lyr):
                gp = extract_gpkg_path(lyr)
                if gp is not None:
                    gpkg_paths.add(gp)

        for gp in gpkg_paths:
            ensure_gpkg_delete_journal_mode(gp)

        # Pass 2: Reload every alive OGR data provider BEFORE triggering repaints
        for lyr in bundle.all_layers():
            if lyr.providerType() == "ogr":
                prov = lyr.dataProvider()
                if prov is not None:
                    prov.reloadData()
            lyr.triggerRepaint()
    else:
        for lyr in bundle.all_layers():
            lyr.triggerRepaint()


def apply_publication_symbology(
    bundle: "LayerBundle",
    result: MergeResult,
    field_name: str,
    ramp_name: str = "Viridis",
    classification: str = "Quantile",
    classes: int = 7,
    use_who_bands: bool = False,
) -> None:
    """Apply coordinated publication cartography across all 6 trajectory layers and persist GPKG styles."""
    _apply_publication_symbology_impl(
        bundle=bundle,
        result=result,
        field_name=field_name,
        ramp_name=ramp_name,
        classification=classification,
        classes=classes,
        use_who_bands=use_who_bands,
        persist_gpkg=True,
    )


__all__ = [
    "OKABE_ITO_PALETTE",
    "SUPPORTED_CLASSIFICATIONS",
    "SUPPORTED_COLOR_RAMPS",
    "StationaryHubSummary",
    "apply_publication_symbology",
    "pick_default_target_field",
    "resolve_color_ramp",
    "resolve_who_aqi_bands",
    "summarize_stationary_hubs",
]
