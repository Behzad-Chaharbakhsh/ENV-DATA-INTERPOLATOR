# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Coordinated 6-layer trajectory hierarchy, spatial surfaces, OGR KML/GPX, and GeoPackage persistence."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath
from typing import Optional, Sequence
import zipfile

import numpy as np
from osgeo import gdal
from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCoordinateTransformContext,
    QgsCsException,
    QgsFeature,
    QgsFields,
    QgsGeometry,
    QgsLayerTreeGroup,
    QgsMessageLog,
    QgsPointXY,
    QgsProject,
    QgsVectorFileWriter,
    QgsVectorLayer,
    QgsWkbTypes,
)

from ..core.geodesy import (
    CHI2_2D_95_SCALE,
    MetricProjector,
    _clip_polygon_lon_halfplane,
    _finalize_ccw_ring,
    _shoelace_area2,
    is_valid_lon_lat,
    split_antimeridian_linestring,
    uncertainty_ellipse_polygons,
)
from ..core.io_handlers import (
    build_field_order,
    format_utc,
    load_positions_file,
)
from ..core.models import (
    MERGED_METADATA_FIELDS,
    LonLat,
    MergedRecord,
    MergeResult,
)
from .compat import (
    LOG_TAG,
    coerce_qgs_attribute,
    ensure_gpkg_delete_journal_mode,
    is_layer_alive,
    is_project_alive,
    make_qgs_field,
)
from .symbology import (
    apply_publication_symbology,
    pick_default_target_field,
    summarize_stationary_hubs,
)

MAX_KMZ_MEMBERS = 256
MAX_KMZ_UNCOMPRESSED_BYTES = 64 * 1024 * 1024


@dataclass
class LayerBundle:
    """Coordinated 6-layer publication cartography bundle registered in a QgsProject."""

    group_name: str
    points_layer: Optional[QgsVectorLayer] = None
    anchors_layer: Optional[QgsVectorLayer] = None
    routes_layer: Optional[QgsVectorLayer] = None
    uncertainty_layer: Optional[QgsVectorLayer] = None
    surface_layer: Optional[QgsVectorLayer] = None
    kml_layer: Optional[QgsVectorLayer] = None
    surface_mode: str = "hex_grid"

    def all_layers(self) -> list[QgsVectorLayer]:
        """Return all alive vector layers in top-to-bottom cartographic stacking order."""
        ordered = (
            self.points_layer,
            self.anchors_layer,
            self.routes_layer,
            self.kml_layer,
            self.surface_layer,
            self.uncertainty_layer,
        )
        return [
            lyr
            for lyr in ordered
            if is_layer_alive(lyr) and isinstance(lyr, QgsVectorLayer)
        ]


def _normalize_surface_mode(surface_mode: str) -> str:
    tok = str(surface_mode or "").strip().lower()
    if tok in {"none", "", "off", "disabled"}:
        return "none"
    if tok in {"hex_grid", "hex", "hexagonal", "hexagon"}:
        return "hex_grid"
    if tok in {"corridor_ribbon", "corridor", "ribbon", "street_corridor"}:
        return "corridor_ribbon"
    if tok in {"dwell_hubs", "stationary_hubs", "hub_rings", "stationary_dwell_hubs"}:
        return "dwell_hubs"
    if tok in {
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
    }:
        return "extruded_25d"
    raise ValueError(f"Unsupported surface_mode: {surface_mode!r}")


def _pick_default_target_field(
    result: MergeResult,
    target_field: Optional[str] = None,
) -> str:
    return pick_default_target_field(result, target_field)


def _safe_utc_str(ts: float) -> str:
    try:
        return format_utc(ts)
    except ValueError:
        return ""


_BUILTIN_RECORD_FIELDS: frozenset[str] = frozenset(MERGED_METADATA_FIELDS)


def _allocate_unique_col(
    preferred: str,
    used_lower: set[str],
    prefix: str = "edi_col",
) -> str:
    low = preferred.lower()
    if low not in used_lower:
        used_lower.add(low)
        return preferred
    k = 1
    cand = f"{prefix}_{k}_{preferred}"
    while cand.lower() in used_lower:
        k += 1
        cand = f"{prefix}_{k}_{preferred}"
    used_lower.add(cand.lower())
    return cand


def _create_memory_layer(
    geom_spec: str,
    display_name: str,
    field_specs: Sequence[tuple[str, str]],
    aliases: Optional[dict[str, str]] = None,
) -> QgsVectorLayer:
    lyr = QgsVectorLayer(f"{geom_spec}?crs=EPSG:4326", display_name, "memory")
    prov = lyr.dataProvider()
    if prov is None:
        raise RuntimeError(f"Failed to initialize memory data provider for {display_name!r}.")
    qfields = []
    for fname, fkind in field_specs:
        qf = make_qgs_field(fname, fkind)
        if aliases and fname in aliases and aliases[fname] != fname:
            qf.setAlias(aliases[fname])
        qfields.append(qf)
    prov.addAttributes(qfields)
    lyr.updateFields()
    return lyr


def _build_anchors_layer(result: MergeResult) -> QgsVectorLayer:
    specs: list[tuple[str, str]] = [
        ("anchor_idx", "int"),
        ("source_row", "int"),
        ("timestamp", "double"),
        ("datetime_utc", "string"),
        ("latitude", "double"),
        ("longitude", "double"),
        ("accuracy_m", "double"),
        ("speed_mps", "double"),
        ("altitude_m", "double"),
    ]
    lyr = _create_memory_layer("Point", "Observed GPS Anchors", specs)
    fields: QgsFields = lyr.fields()
    feats: list[QgsFeature] = []

    for idx, pos in enumerate(result.clean_positions, start=1):
        lon = float(pos.longitude)
        lat = float(pos.latitude)
        if not is_valid_lon_lat(lon, lat):
            continue
        feat = QgsFeature(fields)
        feat.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(lon, lat)))
        dt_txt = str(pos.datetime_utc) if pos.datetime_utc else _safe_utc_str(pos.timestamp)
        attrs = [
            coerce_qgs_attribute(idx, "int"),
            coerce_qgs_attribute(pos.source_row, "int"),
            coerce_qgs_attribute(pos.timestamp, "double"),
            coerce_qgs_attribute(dt_txt, "string"),
            coerce_qgs_attribute(lat, "double"),
            coerce_qgs_attribute(lon, "double"),
            coerce_qgs_attribute(pos.accuracy_m, "double"),
            coerce_qgs_attribute(pos.speed_mps, "double"),
            coerce_qgs_attribute(pos.altitude_m, "double"),
        ]
        feat.setAttributes(attrs)
        feats.append(feat)

    if feats:
        lyr.dataProvider().addFeatures(feats)
        lyr.updateExtents()
    return lyr


def _plan_record_layer_columns(
    result: MergeResult,
    extra_reserved_specs: Sequence[tuple[str, str]] = (),
) -> tuple[
    list[str],
    list[tuple[str, str]],
    list[tuple[str, str, str]],
    dict[str, str],
    dict[str, str],
]:
    raw_order = list(result.field_order) if result.field_order else build_field_order([])
    seen_exact: set[str] = set()
    ordered_cols: list[str] = []
    for col in (*raw_order, *result.numeric_fields):
        if col and col not in seen_exact:
            seen_exact.add(col)
            ordered_cols.append(col)

    used_lower: set[str] = {
        col.lower() for col in ordered_cols if col in _BUILTIN_RECORD_FIELDS
    }
    for extra_col, _ in extra_reserved_specs:
        used_lower.add(extra_col.lower())

    specs: list[tuple[str, str]] = []
    col_plan: list[tuple[str, str, str]] = []
    aliases: dict[str, str] = {}
    field_col_map: dict[str, str] = {}

    for col in ordered_cols:
        kind = result.field_types.get(
            col,
            "double" if col in result.numeric_fields else "string",
        )
        if col in _BUILTIN_RECORD_FIELDS:
            layer_col = col
        else:
            layer_col = _allocate_unique_col(col, used_lower, prefix="edi_col")
        specs.append((layer_col, kind))
        col_plan.append((col, layer_col, kind))
        field_col_map[col] = layer_col
        if layer_col != col:
            aliases[layer_col] = col

    for extra_col, extra_kind in extra_reserved_specs:
        specs.append((extra_col, extra_kind))
        col_plan.append((extra_col, extra_col, extra_kind))
        if extra_col not in field_col_map:
            field_col_map[extra_col] = extra_col

    return ordered_cols, specs, col_plan, aliases, field_col_map


def _build_points_layer(result: MergeResult) -> QgsVectorLayer:
    ordered_cols, specs, col_plan, aliases, field_col_map = _plan_record_layer_columns(result)
    lyr = _create_memory_layer("Point", "Sensor Measurements", specs, aliases=aliases)
    lyr.setCustomProperty("edi/field_col_map", json.dumps(field_col_map, ensure_ascii=False))
    fields = lyr.fields()
    feats: list[QgsFeature] = []

    for rec in result.records:
        if rec.latitude is None or rec.longitude is None:
            continue
        lon = float(rec.longitude)
        lat = float(rec.latitude)
        if not is_valid_lon_lat(lon, lat):
            continue

        row_dict = rec.to_row_dict(ordered_cols)
        feat = QgsFeature(fields)
        feat.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(lon, lat)))
        attrs = [
            coerce_qgs_attribute(row_dict.get(logical_col), kind)
            for logical_col, _, kind in col_plan
        ]
        feat.setAttributes(attrs)
        feats.append(feat)

    if feats:
        lyr.dataProvider().addFeatures(feats)
        lyr.updateExtents()
    return lyr


def _build_routes_layer(result: MergeResult) -> QgsVectorLayer:
    specs: list[tuple[str, str]] = [
        ("segment_id", "int"),
        ("session_id", "int"),
        ("start_timestamp", "double"),
        ("end_timestamp", "double"),
        ("start_utc", "string"),
        ("end_utc", "string"),
        ("location_method", "string"),
        ("movement_mode", "string"),
        ("length_m", "double"),
        ("duration_s", "double"),
        ("mean_speed_mps", "double"),
        ("speed_kmh", "double"),
        ("mean_confidence", "double"),
        ("mean_uncertainty_m", "double"),
    ]
    used_lower = {n.lower() for n, _ in specs}
    aliases: dict[str, str] = {}
    field_col_map: dict[str, str] = {}
    pollutant_triplets: list[tuple[str, str, str, Optional[str]]] = []
    seen_num: set[str] = set()

    for col in result.numeric_fields:
        if not col or col in seen_num:
            continue
        seen_num.add(col)
        mean_pref = f"mean_{col}"
        max_pref = f"max_{col}"

        if mean_pref.lower() not in used_lower:
            alloc_mean = mean_pref
            used_lower.add(mean_pref.lower())
        else:
            alloc_mean = _allocate_unique_col(col, used_lower, prefix="edi_mean")
            aliases[alloc_mean] = mean_pref
        specs.append((alloc_mean, "double"))

        if max_pref.lower() not in used_lower:
            alloc_max = max_pref
            used_lower.add(max_pref.lower())
        else:
            alloc_max = _allocate_unique_col(col, used_lower, prefix="edi_max")
            aliases[alloc_max] = max_pref
        specs.append((alloc_max, "double"))

        added_direct_col: Optional[str] = None
        if col.lower() not in used_lower:
            specs.append((col, "double"))
            used_lower.add(col.lower())
            added_direct_col = col

        field_col_map[col] = added_direct_col if added_direct_col is not None else alloc_mean
        pollutant_triplets.append((col, alloc_mean, alloc_max, added_direct_col))

    lyr = _create_memory_layer(
        "LineString",
        "Directional Trajectory Segments",
        specs,
        aliases=aliases,
    )
    lyr.setCustomProperty("edi/field_col_map", json.dumps(field_col_map, ensure_ascii=False))
    fields = lyr.fields()
    feats: list[QgsFeature] = []

    for seg in result.segments:
        if len(seg.coordinates) < 2:
            continue
        parts = split_antimeridian_linestring(seg.coordinates)
        for part in parts:
            if len(part) < 2:
                continue
            qpts = [QgsPointXY(float(pt.lon), float(pt.lat)) for pt in part]
            geom = QgsGeometry.fromPolylineXY(qpts)
            if geom.isNull() or geom.isEmpty():
                continue

            spd_mps = float(seg.mean_speed_mps) if math.isfinite(float(seg.mean_speed_mps)) else 0.0
            attr_map: dict[str, object] = {
                "segment_id": seg.segment_id,
                "session_id": seg.session_id,
                "start_timestamp": seg.start_timestamp,
                "end_timestamp": seg.end_timestamp,
                "start_utc": _safe_utc_str(seg.start_timestamp),
                "end_utc": _safe_utc_str(seg.end_timestamp),
                "location_method": seg.location_method,
                "movement_mode": seg.movement_mode,
                "length_m": seg.length_m,
                "duration_s": seg.duration_s,
                "mean_speed_mps": spd_mps,
                "speed_kmh": spd_mps * 3.6,
                "mean_confidence": seg.mean_confidence,
                "mean_uncertainty_m": seg.mean_uncertainty_m,
            }
            for col, alloc_mean, alloc_max, added_direct_col in pollutant_triplets:
                m_val = seg.pollutant_means.get(col)
                x_val = seg.pollutant_maxima.get(col)
                attr_map[alloc_mean] = m_val
                attr_map[alloc_max] = x_val
                if added_direct_col is not None:
                    attr_map[added_direct_col] = m_val

            feat = QgsFeature(fields)
            feat.setGeometry(geom)
            feat.setAttributes([coerce_qgs_attribute(attr_map.get(fn), fk) for fn, fk in specs])
            feats.append(feat)

    if feats:
        lyr.dataProvider().addFeatures(feats)
        lyr.updateExtents()
    return lyr


def _build_uncertainty_layer(result: MergeResult) -> QgsVectorLayer:
    ordered_cols, specs, col_plan, aliases, field_col_map = _plan_record_layer_columns(
        result,
        extra_reserved_specs=(("semi_major_95_m", "double"), ("semi_minor_95_m", "double")),
    )
    lyr = _create_memory_layer(
        "Polygon",
        "95% Positional Uncertainty Ellipses",
        specs,
        aliases=aliases,
    )
    lyr.setCustomProperty("edi/field_col_map", json.dumps(field_col_map, ensure_ascii=False))
    fields = lyr.fields()
    feats: list[QgsFeature] = []

    for rec in result.records:
        if rec.latitude is None or rec.longitude is None:
            continue
        if rec.uncertainty_radius_95_m is None:
            continue
        r95 = float(rec.uncertainty_radius_95_m)
        if not math.isfinite(r95) or r95 <= 0.0:
            continue

        lon = float(rec.longitude)
        lat = float(rec.latitude)
        if not is_valid_lon_lat(lon, lat):
            continue

        sig_a = (
            float(rec.sigma_along_m)
            if (
                rec.sigma_along_m is not None
                and math.isfinite(float(rec.sigma_along_m))
                and float(rec.sigma_along_m) > 0.0
            )
            else (r95 / CHI2_2D_95_SCALE)
        )
        sig_c = (
            float(rec.sigma_cross_m)
            if (
                rec.sigma_cross_m is not None
                and math.isfinite(float(rec.sigma_cross_m))
                and float(rec.sigma_cross_m) > 0.0
            )
            else sig_a
        )
        scale_to_95 = (r95 * math.sqrt(2.0)) / max(1e-6, math.hypot(sig_a, sig_c))
        semi_major = max(sig_a, sig_c) * scale_to_95
        semi_minor = min(sig_a, sig_c) * scale_to_95

        rings = uncertainty_ellipse_polygons(
            lat=lat,
            lon=lon,
            sigma_along_m=sig_a,
            sigma_cross_m=sig_c,
            azimuth_deg=float(rec.azimuth_deg),
            scale_to_95=scale_to_95,
            n_vertices=36,
        )
        if not rings:
            continue

        row_dict = rec.to_row_dict(ordered_cols)
        row_dict["semi_major_95_m"] = semi_major
        row_dict["semi_minor_95_m"] = semi_minor
        attrs = [
            coerce_qgs_attribute(row_dict.get(logical_col), fk)
            for logical_col, _, fk in col_plan
        ]

        for ring in rings:
            if len(ring) < 4:
                continue
            qring = [QgsPointXY(float(p.lon), float(p.lat)) for p in ring]
            geom = QgsGeometry.fromPolygonXY([qring])
            if geom.isNull() or geom.isEmpty():
                continue
            if not geom.isGeosValid():
                geom = geom.makeValid()
            feat = QgsFeature(fields)
            feat.setGeometry(geom)
            feat.setAttributes(attrs)
            feats.append(feat)

    if feats:
        lyr.dataProvider().addFeatures(feats)
        lyr.updateExtents()
    return lyr


def _axial_round(qf: float, rf: float) -> tuple[int, int]:
    xf = qf
    zf = rf
    yf = -xf - zf
    rx = round(xf)
    ry = round(yf)
    rz = round(zf)
    x_diff = abs(rx - xf)
    y_diff = abs(ry - yf)
    z_diff = abs(rz - zf)
    if x_diff > y_diff and x_diff > z_diff:
        rx = -ry - rz
    elif y_diff > z_diff:
        ry = -rx - rz
    else:
        rz = -rx - ry
    return int(rx), int(rz)


def _metric_ring_to_wgs84_geoms(
    projector: MetricProjector,
    east_pts: Sequence[float],
    north_pts: Sequence[float],
) -> list[QgsGeometry]:
    if len(east_pts) < 3 or len(east_pts) != len(north_pts):
        return []
    ce = float(np.mean(east_pts))
    cn = float(np.mean(north_pts))
    all_e = [*east_pts, ce]
    all_n = [*north_pts, cn]
    lats, lons = projector.inverse_many(all_e, all_n)
    lon_c = float(lons[-1])

    unwrapped: list[tuple[float, float]] = []
    for idx in range(len(east_pts)):
        lv = float(lats[idx])
        xv = float(lons[idx])
        xu = lon_c + (((xv - lon_c + 180.0) % 360.0) - 180.0)
        unwrapped.append((xu, lv))

    if _shoelace_area2(unwrapped) < 0.0:
        unwrapped.reverse()

    min_lon = min(p[0] for p in unwrapped)
    max_lon = max(p[0] for p in unwrapped)
    rings: list[list[LonLat]] = []
    if min_lon >= -180.0 and max_lon <= 180.0:
        fin = _finalize_ccw_ring(unwrapped)
        if len(fin) >= 4:
            rings.append(fin)
    else:
        pieces: list[list[tuple[float, float]]] = []
        if max_lon > 180.0:
            le_part = _clip_polygon_lon_halfplane(unwrapped, 180.0, keep_less_equal=True)
            ge_part = _clip_polygon_lon_halfplane(unwrapped, 180.0, keep_less_equal=False)
            pieces.append(le_part)
            pieces.append([(px - 360.0, py) for px, py in ge_part])
        elif min_lon < -180.0:
            ge_part = _clip_polygon_lon_halfplane(unwrapped, -180.0, keep_less_equal=False)
            le_part = _clip_polygon_lon_halfplane(unwrapped, -180.0, keep_less_equal=True)
            pieces.append(ge_part)
            pieces.append([(px + 360.0, py) for px, py in le_part])
        for piece in pieces:
            fin = _finalize_ccw_ring(piece)
            if len(fin) >= 4:
                rings.append(fin)

    geoms: list[QgsGeometry] = []
    for ring in rings:
        qpts = [QgsPointXY(float(p.lon), float(p.lat)) for p in ring]
        g = QgsGeometry.fromPolygonXY([qpts])
        if g.isNull() or g.isEmpty():
            continue
        if not g.isGeosValid():
            g = g.makeValid()
        if not g.isNull() and not g.isEmpty():
            geoms.append(g)
    return geoms


def _metric_geom_to_wgs84_geoms(
    projector: MetricProjector,
    metric_geom: QgsGeometry,
) -> list[QgsGeometry]:
    if metric_geom.isNull() or metric_geom.isEmpty():
        return []
    polys = metric_geom.asMultiPolygon() if metric_geom.isMultipart() else [metric_geom.asPolygon()]
    out: list[QgsGeometry] = []
    for poly in polys:
        if not poly or len(poly[0]) < 4:
            continue
        ext_ring = poly[0][:-1]
        e_pts = [float(pt.x()) for pt in ext_ring]
        n_pts = [float(pt.y()) for pt in ext_ring]
        out.extend(_metric_ring_to_wgs84_geoms(projector, e_pts, n_pts))
    return out


def _extract_record_numeric_val(rec: MergedRecord, field_name: str) -> Optional[float]:
    if field_name in rec.numeric_values:
        val = rec.numeric_values.get(field_name)
        if val is not None and math.isfinite(float(val)):
            return float(val)
    if field_name == "confidence_score":
        return float(rec.confidence_score)
    if field_name == "uncertainty_radius_95_m" and rec.uncertainty_radius_95_m is not None:
        fval = float(rec.uncertainty_radius_95_m)
        return fval if math.isfinite(fval) else None
    if field_name == "speed_mps" and rec.speed_mps is not None:
        fval = float(rec.speed_mps)
        return fval if math.isfinite(fval) else None
    raw = rec.values.get(field_name)
    if raw is not None and str(raw).strip():
        try:
            fval = float(str(raw).strip())
        except ValueError:
            return None
        return fval if math.isfinite(fval) else None
    return None


_RESERVED_SURFACE_KEYS_LOWER: frozenset[str] = frozenset(
    {
        "cell_id",
        "surface_mode",
        "target_field",
        "sample_count",
        "value",
        "mean_value",
        "median_value",
        "p95_value",
        "max_value",
        "mean_confidence",
        "mean_uncertainty_m",
        "dominant_mode",
        "extrude_height_m",
    }
)


def _summarize_cell_records(
    records: Sequence[MergedRecord],
    active_field: str,
    pollutant_surf_cols: Sequence[tuple[str, str, Optional[str]]],
) -> dict[str, object]:
    target_vals = [
        v
        for v in (_extract_record_numeric_val(r, active_field) for r in records)
        if v is not None
    ]
    if target_vals:
        arr = np.asarray(target_vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        med_v = float(np.median(arr))
        p95_v = float(np.percentile(arr, 95.0))
        max_v = float(np.max(arr))
    else:
        mean_v = None
        med_v = None
        p95_v = None
        max_v = None

    confs = [float(r.confidence_score) for r in records]
    uncs = [
        float(r.uncertainty_radius_95_m)
        for r in records
        if r.uncertainty_radius_95_m is not None and math.isfinite(float(r.uncertainty_radius_95_m))
    ]
    modes = [str(r.movement_mode) for r in records if str(r.movement_mode)]
    dom_mode = Counter(modes).most_common(1)[0][0] if modes else "unknown"

    summary: dict[str, object] = {
        "sample_count": len(records),
        "value": mean_v,
        "mean_value": mean_v,
        "median_value": med_v,
        "p95_value": p95_v,
        "max_value": max_v,
        "mean_confidence": float(np.mean(confs)) if confs else None,
        "mean_uncertainty_m": float(np.mean(uncs)) if uncs else None,
        "dominant_mode": dom_mode,
    }
    for col, alloc_col, alloc_mean_col in pollutant_surf_cols:
        cvals = [
            v
            for v in (_extract_record_numeric_val(r, col) for r in records)
            if v is not None
        ]
        cmean = float(np.mean(cvals)) if cvals else None
        summary[alloc_col] = cmean
        if alloc_mean_col is not None:
            summary[alloc_mean_col] = cmean
    return summary


def _build_surface_layer(
    result: MergeResult,
    norm_surface_mode: str,
    active_field: str,
    cell_size_m: float,
) -> Optional[QgsVectorLayer]:
    if norm_surface_mode == "none":
        return None

    specs: list[tuple[str, str]] = [
        ("cell_id", "int"),
        ("surface_mode", "string"),
        ("target_field", "string"),
        ("sample_count", "int"),
        ("value", "double"),
        ("mean_value", "double"),
        ("median_value", "double"),
        ("p95_value", "double"),
        ("max_value", "double"),
        ("mean_confidence", "double"),
        ("mean_uncertainty_m", "double"),
        ("dominant_mode", "string"),
        ("extrude_height_m", "double"),
    ]
    used_lower = {n.lower() for n, _ in specs} | set(_RESERVED_SURFACE_KEYS_LOWER)
    aliases: dict[str, str] = {}
    field_col_map: dict[str, str] = {}
    pollutant_surf_cols: list[tuple[str, str, Optional[str]]] = []
    seen_num: set[str] = set()

    for col in result.numeric_fields:
        if not col or col in seen_num:
            continue
        seen_num.add(col)
        mean_col = f"mean_{col}"
        alloc_mean_col: Optional[str] = None
        if mean_col.lower() not in used_lower:
            specs.append((mean_col, "double"))
            used_lower.add(mean_col.lower())
            alloc_mean_col = mean_col

        if col.lower() not in used_lower:
            alloc_col = col
            used_lower.add(col.lower())
        else:
            alloc_col = _allocate_unique_col(col, used_lower, prefix="edi_surf")
            aliases[alloc_col] = col
        specs.append((alloc_col, "double"))
        field_col_map[col] = alloc_col
        pollutant_surf_cols.append((col, alloc_col, alloc_mean_col))

    lyr = _create_memory_layer("Polygon", "Urban Exposure Surface", specs, aliases=aliases)
    lyr.setCustomProperty("surface_mode", norm_surface_mode)
    lyr.setCustomProperty("edi/field_col_map", json.dumps(field_col_map, ensure_ascii=False))
    fields = lyr.fields()

    resolved_records = [
        rec
        for rec in result.records
        if rec.latitude is not None
        and rec.longitude is not None
        and is_valid_lon_lat(float(rec.longitude), float(rec.latitude))
    ]
    if not resolved_records:
        return lyr

    lats = [float(r.latitude) for r in resolved_records if r.latitude is not None]
    lons = [float(r.longitude) for r in resolved_records if r.longitude is not None]
    projector = MetricProjector.from_coordinates(list(zip(lats, lons)))
    east_arr, north_arr = projector.forward_many(lats, lons)
    step_m = max(5.0, float(cell_size_m))

    cell_entries: list[tuple[list[QgsGeometry], dict[str, object]]] = []

    if norm_surface_mode == "hex_grid":
        hex_r = step_m / math.sqrt(3.0)
        buckets: dict[tuple[int, int], list[MergedRecord]] = {}
        for idx, rec in enumerate(resolved_records):
            e_val = float(east_arr[idx])
            n_val = float(north_arr[idx])
            qf = (math.sqrt(3.0) / 3.0 * e_val - 1.0 / 3.0 * n_val) / hex_r
            rf = (2.0 / 3.0 * n_val) / hex_r
            key = _axial_round(qf, rf)
            buckets.setdefault(key, []).append(rec)

        for (q_idx, r_idx) in sorted(buckets.keys()):
            ce = hex_r * math.sqrt(3.0) * (float(q_idx) + 0.5 * float(r_idx))
            cn = hex_r * 1.5 * float(r_idx)
            e_ring = [ce + hex_r * math.cos(math.radians(30.0 + 60.0 * k)) for k in range(6)]
            n_ring = [cn + hex_r * math.sin(math.radians(30.0 + 60.0 * k)) for k in range(6)]
            geoms = _metric_ring_to_wgs84_geoms(projector, e_ring, n_ring)
            if geoms:
                stats = _summarize_cell_records(
                    buckets[(q_idx, r_idx)],
                    active_field,
                    pollutant_surf_cols,
                )
                cell_entries.append((geoms, stats))

    elif norm_surface_mode == "extruded_25d":
        # Strictly disjoint per-(gx, gy) columns: clamped centroid + 0.32 * step_m half-width
        # guarantees >= 0.12 * step_m gap between adjacent columns (0 pairwise intersections!)
        grid_buckets: dict[tuple[int, int], list[tuple[float, float, MergedRecord]]] = {}
        for idx, rec in enumerate(resolved_records):
            e_val = float(east_arr[idx])
            n_val = float(north_arr[idx])
            gx = int(math.floor(e_val / step_m))
            gy = int(math.floor(n_val / step_m))
            grid_buckets.setdefault((gx, gy), []).append((e_val, n_val, rec))

        half_w = 0.32 * step_m
        for (gx, gy) in sorted(grid_buckets.keys()):
            items = grid_buckets[(gx, gy)]
            mean_e = float(np.mean([it[0] for it in items]))
            mean_n = float(np.mean([it[1] for it in items]))
            clamped_e = max((gx + 0.38) * step_m, min((gx + 0.62) * step_m, mean_e))
            clamped_n = max((gy + 0.38) * step_m, min((gy + 0.62) * step_m, mean_n))
            # Octagonal prism footprint strictly inside [clamped - half_w, clamped + half_w]
            e_ring = [clamped_e + half_w * math.cos(math.radians(22.5 + 45.0 * k)) for k in range(8)]
            n_ring = [clamped_n + half_w * math.sin(math.radians(22.5 + 45.0 * k)) for k in range(8)]
            geoms = _metric_ring_to_wgs84_geoms(projector, e_ring, n_ring)
            if geoms:
                recs_only = [it[2] for it in items]
                stats = _summarize_cell_records(recs_only, active_field, pollutant_surf_cols)
                cell_entries.append((geoms, stats))

    elif norm_surface_mode == "corridor_ribbon":
        half_buf = max(2.5, 0.5 * step_m)
        metric_ribbons: list[QgsGeometry] = []

        for seg in result.segments:
            if len(seg.coordinates) < 2:
                continue
            seg_lats = [float(c.lat) for c in seg.coordinates]
            seg_lons = [float(c.lon) for c in seg.coordinates]
            seg_e, seg_n = projector.forward_many(seg_lats, seg_lons)
            line_m = QgsGeometry.fromPolylineXY(
                [QgsPointXY(float(ex), float(ny)) for ex, ny in zip(seg_e, seg_n)]
            )
            buf_m = line_m.buffer(half_buf, 6)
            if buf_m.isNull() or buf_m.isEmpty():
                continue
            metric_ribbons.append(buf_m)

            pad_s = 2.5
            seg_recs = [
                r
                for r in resolved_records
                if r.session_id == seg.session_id
                and (seg.start_timestamp - pad_s) <= r.timestamp <= (seg.end_timestamp + pad_s)
            ]
            if seg_recs:
                stats = _summarize_cell_records(seg_recs, active_field, pollutant_surf_cols)
            else:
                seg_val = seg.pollutant_means.get(active_field)
                stats = {
                    "sample_count": 0,
                    "value": seg_val,
                    "mean_value": seg_val,
                    "median_value": seg_val,
                    "p95_value": seg.pollutant_maxima.get(active_field, seg_val),
                    "max_value": seg.pollutant_maxima.get(active_field, seg_val),
                    "mean_confidence": seg.mean_confidence,
                    "mean_uncertainty_m": seg.mean_uncertainty_m,
                    "dominant_mode": seg.movement_mode,
                }
                for col, alloc_col, alloc_mean_col in pollutant_surf_cols:
                    mv = seg.pollutant_means.get(col)
                    stats[alloc_col] = mv
                    if alloc_mean_col is not None:
                        stats[alloc_mean_col] = mv

            geoms = _metric_geom_to_wgs84_geoms(projector, buf_m)
            if geoms:
                cell_entries.append((geoms, stats))

        # Include circular dwell buffers for stationary points outside all segment ribbons
        union_ribbon = QgsGeometry.unaryUnion(metric_ribbons) if metric_ribbons else QgsGeometry()
        uncovered_cells: dict[tuple[int, int], list[tuple[float, float, MergedRecord]]] = {}
        for idx, rec in enumerate(resolved_records):
            e_val = float(east_arr[idx])
            n_val = float(north_arr[idx])
            if not union_ribbon.isNull() and not union_ribbon.isEmpty():
                if union_ribbon.contains(QgsPointXY(e_val, n_val)):
                    continue
            gx = int(math.floor(e_val / step_m))
            gy = int(math.floor(n_val / step_m))
            uncovered_cells.setdefault((gx, gy), []).append((e_val, n_val, rec))

        for (gx, gy) in sorted(uncovered_cells.keys()):
            items = uncovered_cells[(gx, gy)]
            mean_e = float(np.mean([it[0] for it in items]))
            mean_n = float(np.mean([it[1] for it in items]))
            disk_m = QgsGeometry.fromPointXY(QgsPointXY(mean_e, mean_n)).buffer(half_buf, 8)
            geoms = _metric_geom_to_wgs84_geoms(projector, disk_m)
            if geoms:
                stats = _summarize_cell_records(
                    [it[2] for it in items],
                    active_field,
                    pollutant_surf_cols,
                )
                cell_entries.append((geoms, stats))

    elif norm_surface_mode == "dwell_hubs":
        hubs = summarize_stationary_hubs(result, active_field, merge_radius_m=max(35.0, step_m), min_records=5)
        rec_by_row = {int(r.source_row): r for r in resolved_records}
        covered_rows: set[int] = set()
        major_hub_en: list[tuple[float, float]] = []

        for h in hubs:
            h_recs = [rec_by_row[sr] for sr in h.member_source_rows if sr in rec_by_row]
            if not h_recs:
                continue
            covered_rows.update(h.member_source_rows)
            he, hn = projector.forward_many([h.latitude], [h.longitude])
            hx, hy = float(he[0]), float(hn[0])
            if h.record_count >= 25 and h.duration_seconds >= 1800.0:
                major_hub_en.append((hx, hy))
            rad_m = min(
                max(14.0, 1.9 * step_m),
                max(12.0, 0.38 * step_m + 7.5 * math.log10(max(5, h.record_count))),
            )
            disk_m = QgsGeometry.fromPointXY(QgsPointXY(hx, hy)).buffer(rad_m, 10)
            geoms = _metric_geom_to_wgs84_geoms(projector, disk_m)
            if geoms:
                stats = _summarize_cell_records(h_recs, active_field, pollutant_surf_cols)
                cell_entries.append((geoms, stats))

        corridor_buf = max(3.0, 0.22 * step_m)
        for seg in result.segments:
            if len(seg.coordinates) < 2:
                continue
            seg_lats = [float(c.lat) for c in seg.coordinates]
            seg_lons = [float(c.lon) for c in seg.coordinates]
            seg_e, seg_n = projector.forward_many(seg_lats, seg_lons)
            if seg.length_m < 135.0 and major_hub_en:
                inside_major = any(
                    all(math.hypot(float(ex) - hx, float(ny) - hy) <= 90.0 for ex, ny in zip(seg_e, seg_n))
                    for hx, hy in major_hub_en
                )
                if inside_major:
                    continue
            line_m = QgsGeometry.fromPolylineXY(
                [QgsPointXY(float(ex), float(ny)) for ex, ny in zip(seg_e, seg_n)]
            )
            buf_m = line_m.buffer(corridor_buf, 6)
            if buf_m.isNull() or buf_m.isEmpty():
                continue
            pad_s = 2.5
            seg_recs = [
                r
                for r in resolved_records
                if int(r.source_row) not in covered_rows
                and r.session_id == seg.session_id
                and (seg.start_timestamp - pad_s) <= r.timestamp <= (seg.end_timestamp + pad_s)
            ]
            if not seg_recs:
                continue
            geoms = _metric_geom_to_wgs84_geoms(projector, buf_m)
            if geoms:
                stats = _summarize_cell_records(seg_recs, active_field, pollutant_surf_cols)
                cell_entries.append((geoms, stats))

    # Compute extrude_height_m across [8.0, 60.0] m
    finite_means = [
        float(st["mean_value"])
        for _, st in cell_entries
        if st.get("mean_value") is not None and math.isfinite(float(st["mean_value"]))  # type: ignore[arg-type]
    ]
    if len(finite_means) >= 2:
        arr_m = np.asarray(finite_means, dtype=np.float64)
        g_min = float(np.min(arr_m))
        g_max = float(np.max(arr_m))
        g_p95 = float(np.percentile(arr_m, 95.0))
        g_tol = max(1e-300, 1e-12 * max(g_max - g_min, abs(g_min), abs(g_max)))
        if g_p95 <= g_min + g_tol:
            g_p95 = g_max
    else:
        g_min = 0.0
        g_p95 = 0.0
        g_tol = 1e-12

    feats: list[QgsFeature] = []
    cell_counter = 1
    for geoms, stats in cell_entries:
        mv_obj = stats.get("mean_value")
        if mv_obj is not None and math.isfinite(float(mv_obj)) and g_p95 > g_min + g_tol:  # type: ignore[arg-type]
            frac = max(0.0, min(1.0, (float(mv_obj) - g_min) / (g_p95 - g_min)))  # type: ignore[arg-type]
            ext_h = 8.0 + frac * 52.0
        else:
            ext_h = 24.0

        row_map = dict(stats)
        row_map["surface_mode"] = norm_surface_mode
        row_map["target_field"] = active_field
        row_map["extrude_height_m"] = ext_h

        for geom in geoms:
            row_map["cell_id"] = cell_counter
            cell_counter += 1
            feat = QgsFeature(fields)
            feat.setGeometry(geom)
            feat.setAttributes([coerce_qgs_attribute(row_map.get(fn), fk) for fn, fk in specs])
            feats.append(feat)

    if feats:
        lyr.dataProvider().addFeatures(feats)
        lyr.updateExtents()
    return lyr


def _has_zip_magic(path_obj: Path) -> bool:
    try:
        with path_obj.open("rb") as handle:
            head = handle.read(4)
    except OSError:
        return False
    return head in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


def _list_safe_kmz_kml_members(kmz_path: Path) -> list[str]:
    members: list[str] = []
    total_bytes = 0
    with zipfile.ZipFile(kmz_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_KMZ_MEMBERS:
            raise ValueError(f"KMZ archive exceeds {MAX_KMZ_MEMBERS} member limit: {kmz_path}")
        for info in infos:
            norm_name = info.filename.replace("\\", "/")
            rel = PurePosixPath(norm_name)
            if rel.is_absolute() or ".." in rel.parts or (len(norm_name) >= 2 and norm_name[1] == ":"):
                raise ValueError(f"Unsafe path inside KMZ archive: {info.filename!r}")
            if info.is_dir():
                continue
            total_bytes += int(info.file_size)
            if total_bytes > MAX_KMZ_UNCOMPRESSED_BYTES:
                raise ValueError(f"KMZ uncompressed size exceeds safety limit: {kmz_path}")
            if rel.suffix.lower() == ".kml":
                members.append(info.filename)
    if not members:
        raise ValueError(f"KMZ archive contains no .kml members: {kmz_path}")
    return members


def _parse_ogr_sublayers(base_layer: QgsVectorLayer) -> list[tuple[str, int, str]]:
    prov = base_layer.dataProvider()
    if prov is None:
        return []
    parsed: list[tuple[str, int, str]] = []
    for entry in prov.subLayers():
        parts = entry.split("!!::!!")
        sname = parts[1] if len(parts) >= 2 else ""
        cnt = 0
        if len(parts) >= 3:
            try:
                cnt = int(parts[2])
            except ValueError:
                cnt = -1
        gtype = parts[3] if len(parts) >= 4 else ""
        if sname:
            parsed.append((sname, cnt, gtype))
    return parsed


def _copy_ogr_sources_to_wgs84_memory(
    sub_layers: Sequence[tuple[str, QgsVectorLayer]],
    target_geom_family: str,
) -> QgsVectorLayer:
    geom_spec = "LineString" if target_geom_family == "line" else "Point"
    specs = [
        ("ref_idx", "int"),
        ("sublayer", "string"),
        ("name", "string"),
        ("description", "string"),
    ]
    mem = _create_memory_layer(geom_spec, "Reference KML/GPX Trajectory", specs)
    fields = mem.fields()
    wgs84 = QgsCoordinateReferenceSystem.fromEpsgId(4326)
    ctx = QgsCoordinateTransformContext()
    feats: list[QgsFeature] = []
    idx_counter = 1

    for sname, src_lyr in sub_layers:
        if not src_lyr.isValid():
            continue
        src_crs = src_lyr.crs()
        xform: Optional[QgsCoordinateTransform] = None
        if src_crs.isValid() and src_crs != wgs84:
            xform = QgsCoordinateTransform(src_crs, wgs84, ctx)

        src_names = {f.name().lower(): f.name() for f in src_lyr.fields()}
        name_col = src_names.get("name")
        desc_col = src_names.get("description") or src_names.get("desc") or src_names.get("cmt")

        for sfeat in src_lyr.getFeatures():
            geom = sfeat.geometry()
            if geom is None or geom.isNull() or geom.isEmpty():
                continue
            g2 = QgsGeometry(geom)
            if xform is not None:
                transform_ok = True
                try:
                    g2.transform(xform)
                except QgsCsException:
                    transform_ok = False
                if not transform_ok:
                    continue
            g2.convertToSingleType()
            # Drop Z/M dimensions so memory & GeoPackage schemas remain uniform 2D WGS84
            flat_wkb = QgsWkbTypes.flatType(g2.wkbType())
            if flat_wkb != g2.wkbType():
                g2.get().dropZValue()
                g2.get().dropMValue()

            name_val = str(sfeat.attribute(name_col) or "") if name_col else ""
            desc_val = str(sfeat.attribute(desc_col) or "") if desc_col else ""

            if target_geom_family == "line":
                lines = g2.asMultiPolyline() if g2.isMultipart() else [g2.asPolyline()]
                for line in lines:
                    valid_pts = [
                        LonLat(lon=float(p.x()), lat=float(p.y()))
                        for p in line
                        if is_valid_lon_lat(float(p.x()), float(p.y()))
                    ]
                    for part in split_antimeridian_linestring(valid_pts):
                        if len(part) < 2:
                            continue
                        nf = QgsFeature(fields)
                        nf.setGeometry(
                            QgsGeometry.fromPolylineXY([QgsPointXY(p.lon, p.lat) for p in part])
                        )
                        nf.setAttributes([idx_counter, sname, name_val, desc_val])
                        idx_counter += 1
                        feats.append(nf)
            else:
                pts = g2.asMultiPoint() if g2.isMultipart() else [g2.asPoint()]
                for pt in pts:
                    lon = float(pt.x())
                    lat = float(pt.y())
                    if not is_valid_lon_lat(lon, lat):
                        continue
                    nf = QgsFeature(fields)
                    nf.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(lon, lat)))
                    nf.setAttributes([idx_counter, sname, name_val, desc_val])
                    idx_counter += 1
                    feats.append(nf)

    if feats:
        mem.dataProvider().addFeatures(feats)
        mem.updateExtents()
    return mem


def _build_reference_kml_layer(kml_target: Path) -> QgsVectorLayer:
    if not kml_target.exists():
        raise FileNotFoundError(f"Reference KML/GPX file not found: {kml_target}")

    ext = kml_target.suffix.lower().lstrip(".")
    is_kmz = (ext == "kmz") or _has_zip_magic(kml_target)
    ogr_targets: list[str] = []
    if is_kmz:
        try:
            for member in _list_safe_kmz_kml_members(kml_target):
                ogr_targets.append(f"/vsizip/{{{kml_target}}}/{member}")
        except zipfile.BadZipFile as exc:
            QgsMessageLog.logMessage(
                f"Malformed KMZ archive {kml_target.name}; returning empty reference layer: {exc}",
                LOG_TAG,
                Qgis.MessageLevel.Warning,
            )
        except ValueError as exc:
            if "contains no .kml members" in str(exc):
                QgsMessageLog.logMessage(
                    f"Empty KMZ archive {kml_target.name}; returning empty reference layer: {exc}",
                    LOG_TAG,
                    Qgis.MessageLevel.Warning,
                )
            else:
                raise
    else:
        ogr_targets.append(str(kml_target))

    line_handles: list[tuple[str, QgsVectorLayer]] = []
    point_handles: list[tuple[str, QgsVectorLayer]] = []

    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        for target in ogr_targets:
            probe = QgsVectorLayer(target, "ref_probe", "ogr")
            if not probe.isValid():
                continue
            subs = _parse_ogr_sublayers(probe)
            is_gpx = (ext == "gpx") or (
                probe.dataProvider() is not None
                and "gpx" in probe.dataProvider().storageType().lower()
            )

            if is_gpx and subs:
                gpx_priority = ("tracks", "routes", "track_points", "route_points", "waypoints")
                chosen_tier: list[tuple[str, int, str]] = []
                for tier_name in gpx_priority:
                    matches = [s for s in subs if s[0].lower() == tier_name and s[1] != 0]
                    if matches:
                        chosen_tier = matches
                        break
                for sname, _, gtype in chosen_tier:
                    sub_lyr = QgsVectorLayer(f"{target}|layername={sname}", sname, "ogr")
                    if sub_lyr.isValid() and sub_lyr.featureCount() > 0:
                        if sub_lyr.geometryType() == QgsWkbTypes.GeometryType.LineGeometry:
                            line_handles.append((sname, sub_lyr))
                        elif sub_lyr.geometryType() == QgsWkbTypes.GeometryType.PointGeometry:
                            point_handles.append((sname, sub_lyr))
            elif subs:
                name_counts = Counter(s[0] for s in subs)
                for sname, cnt, gtype in subs:
                    if cnt == 0:
                        continue
                    uri = f"{target}|layername={sname}"
                    if name_counts[sname] > 1 and gtype:
                        uri = f"{uri}|geometrytype={gtype}"
                    sub_lyr = QgsVectorLayer(uri, sname, "ogr")
                    if not sub_lyr.isValid() or sub_lyr.featureCount() <= 0:
                        continue
                    if sub_lyr.geometryType() == QgsWkbTypes.GeometryType.LineGeometry:
                        line_handles.append((sname, sub_lyr))
                    elif sub_lyr.geometryType() == QgsWkbTypes.GeometryType.PointGeometry:
                        point_handles.append((sname, sub_lyr))
            else:
                if probe.featureCount() > 0:
                    if probe.geometryType() == QgsWkbTypes.GeometryType.LineGeometry:
                        line_handles.append((kml_target.stem, probe))
                    elif probe.geometryType() == QgsWkbTypes.GeometryType.PointGeometry:
                        point_handles.append((kml_target.stem, probe))

        if line_handles:
            return _copy_ogr_sources_to_wgs84_memory(line_handles, "line")
        if point_handles:
            return _copy_ogr_sources_to_wgs84_memory(point_handles, "point")

        # Fallback for gx:Track KMLs where GDAL's minimal KML driver exposes 0 standard features
        fallback_positions = []
        if not is_kmz or ogr_targets:
            try:
                fallback_positions = load_positions_file(kml_target)
            except (ValueError, OSError) as exc:
                QgsMessageLog.logMessage(
                    f"Reference KML/GPX fallback returned 0 features for {kml_target.name}: {exc}",
                    LOG_TAG,
                    Qgis.MessageLevel.Warning,
                )
    finally:
        gdal.PopErrorHandler()

    valid_coords = [
        LonLat(lon=float(p.longitude), lat=float(p.latitude))
        for p in fallback_positions
        if is_valid_lon_lat(float(p.longitude), float(p.latitude))
    ]
    if len(valid_coords) >= 2:
        mem_line = _create_memory_layer(
            "LineString",
            "Reference KML/GPX Trajectory",
            [("ref_idx", "int"), ("sublayer", "string"), ("name", "string"), ("description", "string")],
        )
        line_feats: list[QgsFeature] = []
        for idx, part in enumerate(split_antimeridian_linestring(valid_coords), start=1):
            if len(part) >= 2:
                f = QgsFeature(mem_line.fields())
                f.setGeometry(QgsGeometry.fromPolylineXY([QgsPointXY(p.lon, p.lat) for p in part]))
                f.setAttributes([idx, kml_target.stem, kml_target.name, ""])
                line_feats.append(f)
        if line_feats:
            mem_line.dataProvider().addFeatures(line_feats)
            mem_line.updateExtents()
        return mem_line

    mem_pt = _create_memory_layer(
        "Point",
        "Reference KML/GPX Trajectory",
        [("ref_idx", "int"), ("sublayer", "string"), ("name", "string"), ("description", "string")],
    )
    if valid_coords:
        f = QgsFeature(mem_pt.fields())
        f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(valid_coords[0].lon, valid_coords[0].lat)))
        f.setAttributes([1, kml_target.stem, kml_target.name, ""])
        mem_pt.dataProvider().addFeatures([f])
        mem_pt.updateExtents()
    return mem_pt


def _write_table_to_gpkg(
    mem_layer: QgsVectorLayer,
    gpkg_path: Path,
    table_name: str,
    overwrite_file: bool,
    transform_context: QgsCoordinateTransformContext,
) -> None:
    opts = QgsVectorFileWriter.SaveVectorOptions()
    opts.driverName = "GPKG"
    opts.layerName = table_name
    opts.fileEncoding = "UTF-8"
    opts.actionOnExistingFile = (
        QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteFile
        if overwrite_file
        else QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteLayer
    )

    existing_lower = {f.name().lower() for f in mem_layer.fields()}
    layer_options: list[str] = []
    if "fid" in existing_lower:
        pk_name = "edi_fid"
        suffix = 1
        while pk_name.lower() in existing_lower:
            pk_name = f"edi_fid_{suffix}"
            suffix += 1
        layer_options.append(f"FID={pk_name}")
        existing_lower.add(pk_name.lower())
    if "geom" in existing_lower:
        geom_name = "edi_geom"
        suffix = 1
        while geom_name.lower() in existing_lower:
            geom_name = f"edi_geom_{suffix}"
            suffix += 1
        layer_options.append(f"GEOMETRY_NAME={geom_name}")
        existing_lower.add(geom_name.lower())
    if layer_options:
        opts.layerOptions = layer_options

    write_res = QgsVectorFileWriter.writeAsVectorFormatV3(
        mem_layer,
        str(gpkg_path),
        transform_context,
        opts,
    )
    err_code = write_res[0]
    err_msg = write_res[1] if len(write_res) > 1 else ""
    if err_code != QgsVectorFileWriter.WriterError.NoError:
        raise RuntimeError(
            f"GeoPackage write failed for table {table_name!r} ({err_code}): {err_msg}"
        )


def _open_gpkg_layer(
    gpkg_path: Path,
    table_name: str,
    mem_layer: QgsVectorLayer,
) -> QgsVectorLayer:
    reloaded = QgsVectorLayer(
        f"{gpkg_path}|layername={table_name}",
        mem_layer.name(),
        "ogr",
    )
    if not reloaded.isValid():
        raise RuntimeError(f"Failed to reload GeoPackage layer {table_name!r} from {gpkg_path}.")

    surf_prop = str(mem_layer.customProperty("surface_mode", "") or "")
    if surf_prop:
        reloaded.setCustomProperty("surface_mode", surf_prop)

    col_map_prop = str(mem_layer.customProperty("edi/field_col_map", "") or "")
    if col_map_prop:
        reloaded.setCustomProperty("edi/field_col_map", col_map_prop)

    if hasattr(reloaded, "setFieldAlias"):
        reloaded_fields = reloaded.fields()
        for mem_f in mem_layer.fields():
            alias_txt = str(mem_f.alias() or "")
            if alias_txt:
                r_idx = reloaded_fields.indexFromName(mem_f.name())
                if r_idx >= 0:
                    reloaded.setFieldAlias(r_idx, alias_txt)

    return reloaded


def _cleanup_existing_group_and_gpkg_locks(
    project: QgsProject,
    group_name: str,
    gpkg_target: Optional[Path],
) -> None:
    root = project.layerTreeRoot()
    old_group = root.findGroup(group_name)
    remove_ids: set[str] = set()

    if old_group is not None:
        remove_ids.update(old_group.findLayerIds())

    if gpkg_target is not None:
        gpkg_abs = str(gpkg_target.expanduser().absolute())
        gpkg_res = str(gpkg_target.expanduser().resolve(strict=False))
        for lyr_id, lyr in list(project.mapLayers().items()):
            if not is_layer_alive(lyr):
                continue
            src = str(lyr.source() or "")
            if gpkg_abs in src or gpkg_res in src:
                remove_ids.add(lyr_id)

    if remove_ids:
        project.removeMapLayers(list(remove_ids))

    stale_group = root.findGroup(group_name)
    if stale_group is not None and stale_group.parent() is not None:
        stale_group.parent().removeChildNode(stale_group)


def build_trajectory_layers(
    result: MergeResult,
    project: QgsProject,
    gpkg_path: Optional[Path | str] = None,
    kml_path: Optional[Path | str] = None,
    surface_mode: str = "hex_grid",
    target_field: Optional[str] = None,
    cell_size_m: float = 40.0,
    group_name: str = "Environmental Trajectory",
    show_uncertainty: bool = False,
) -> LayerBundle:
    """Build the 6-layer publication hierarchy in memory or GeoPackage with persisted layer_styles."""
    proj = (
        project
        if (is_project_alive(project) and isinstance(project, QgsProject))
        else QgsProject.instance()
    )
    norm_surface_mode = _normalize_surface_mode(surface_mode)
    active_field = _pick_default_target_field(result, target_field)

    gpkg_target: Optional[Path] = None
    if gpkg_path is not None:
        gpkg_txt = str(gpkg_path).strip()
        if gpkg_txt and gpkg_txt not in {"SKIP_OUTPUT", "TEMPORARY_OUTPUT"}:
            gpkg_target = Path(gpkg_txt).expanduser()

    kml_target: Optional[Path] = None
    if kml_path is not None:
        kml_txt = str(kml_path).strip()
        if kml_txt and kml_txt not in {"SKIP_OUTPUT", "TEMPORARY_OUTPUT"}:
            kml_target = Path(kml_txt).expanduser()

    _cleanup_existing_group_and_gpkg_locks(proj, group_name, gpkg_target)

    anchors_mem = _build_anchors_layer(result)
    points_mem = _build_points_layer(result)
    routes_mem = _build_routes_layer(result)
    uncertainty_mem = _build_uncertainty_layer(result)
    surface_mem = _build_surface_layer(
        result=result,
        norm_surface_mode=norm_surface_mode,
        active_field=active_field,
        cell_size_m=cell_size_m,
    )
    kml_mem = _build_reference_kml_layer(kml_target) if kml_target is not None else None

    if gpkg_target is not None:
        gpkg_target.parent.mkdir(parents=True, exist_ok=True)
        ctx = proj.transformContext()
        table_plan: list[tuple[str, str, Optional[QgsVectorLayer]]] = [
            ("anchors", "observed_gps_anchors", anchors_mem),
            ("points", "sensor_measurements", points_mem),
            ("routes", "trajectory_segments", routes_mem),
            ("surface", "urban_exposure_surface", surface_mem),
            ("uncertainty", "uncertainty_ellipses", uncertainty_mem),
            ("kml", "reference_kml_trajectory", kml_mem),
        ]
        # Pass 1: Complete ALL GeoPackage table writes before opening any OGR QgsVectorLayer handle
        first_table = True
        for _, table_name, mem_lyr in table_plan:
            if mem_lyr is None:
                continue
            _write_table_to_gpkg(
                mem_layer=mem_lyr,
                gpkg_path=gpkg_target,
                table_name=table_name,
                overwrite_file=first_table,
                transform_context=ctx,
            )
            first_table = False

        ensure_gpkg_delete_journal_mode(gpkg_target)

        # Pass 2: Open OGR QgsVectorLayer instances only after all table writes have closed
        reloaded_map: dict[str, Optional[QgsVectorLayer]] = {}
        for slot_key, table_name, mem_lyr in table_plan:
            if mem_lyr is None:
                reloaded_map[slot_key] = None
                continue
            reloaded_map[slot_key] = _open_gpkg_layer(
                gpkg_path=gpkg_target,
                table_name=table_name,
                mem_layer=mem_lyr,
            )

        bundle = LayerBundle(
            group_name=group_name,
            points_layer=reloaded_map["points"],
            anchors_layer=reloaded_map["anchors"],
            routes_layer=reloaded_map["routes"],
            uncertainty_layer=reloaded_map["uncertainty"],
            surface_layer=reloaded_map["surface"],
            kml_layer=reloaded_map["kml"],
            surface_mode=norm_surface_mode,
        )
    else:
        bundle = LayerBundle(
            group_name=group_name,
            points_layer=points_mem,
            anchors_layer=anchors_mem,
            routes_layer=routes_mem,
            uncertainty_layer=uncertainty_mem,
            surface_layer=surface_mem,
            kml_layer=kml_mem,
            surface_mode=norm_surface_mode,
        )

    apply_publication_symbology(
        bundle=bundle,
        result=result,
        field_name=active_field,
        ramp_name="Viridis",
        classification="Quantile",
        classes=7,
        use_who_bands=False,
    )

    root: QgsLayerTreeGroup = proj.layerTreeRoot()
    group = root.insertGroup(0, group_name)
    for lyr in bundle.all_layers():
        proj.addMapLayer(lyr, False)
        node = group.addLayer(lyr)
        if lyr is bundle.uncertainty_layer and not show_uncertainty and node is not None:
            node.setItemVisibilityChecked(False)

    return bundle


def is_layer_alive_project(project: object) -> bool:
    """Return True if project is a non-None, non-deleted QgsProject."""
    return is_project_alive(project)


__all__ = [
    "LayerBundle",
    "build_trajectory_layers",
    "pick_default_target_field",
]
