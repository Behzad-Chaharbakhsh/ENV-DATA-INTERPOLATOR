# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline PyQGIS qgis.analysis and proxy-aware OSRM HMM Viterbi map-matching."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
import urllib.parse
from typing import Optional, Sequence

import numpy as np
from qgis.analysis import (
    QgsGraphAnalyzer,
    QgsGraphBuilder,
    QgsNetworkDistanceStrategy,
    QgsNetworkSpeedStrategy,
    QgsVectorLayerDirector,
)
from qgis.core import (
    NULL,
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsCoordinateTransformContext,
    QgsCsException,
    QgsFeature,
    QgsFeatureRequest,
    QgsFeedback,
    QgsField,
    QgsGeometry,
    QgsMessageLog,
    QgsNetworkAccessManager,
    QgsPointXY,
    QgsRectangle,
    QgsSpatialIndex,
    QgsVectorLayer,
    QgsWkbTypes,
)
from qgis.PyQt import sip
from qgis.PyQt.QtCore import QMetaType, QStandardPaths, QUrl, QVariant
from qgis.PyQt.QtNetwork import QNetworkReply, QNetworkRequest

from .geodesy import MetricProjector, is_valid_lon_lat, safe_azimuth_deg
from .models import LonLat, PositionRecord

_ONEWAY_ALIASES = ("oneway", "one_way", "direction", "dir", "flow", "oneway_dir", "senso_unico")
_BIKE_ONEWAY_ALIASES = ("oneway:bicycle", "oneway_bicycle", "cycleway", "cycleway:left", "cycleway:right")
_JUNCTION_ALIASES = ("junction",)
_HIGHWAY_ALIASES = ("highway", "fclass", "road_class", "type", "class")
_MAXSPEED_ALIASES = ("maxspeed", "speed_kmh", "speed", "max_speed", "vel_max")

_SPEED_NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)")

_HIGHWAY_DEFAULT_KMH: dict[str, float] = {
    "motorway": 90.0,
    "motorway_link": 60.0,
    "trunk": 70.0,
    "trunk_link": 50.0,
    "primary": 50.0,
    "primary_link": 40.0,
    "secondary": 45.0,
    "tertiary": 40.0,
    "residential": 30.0,
    "living_street": 15.0,
    "service": 20.0,
    "unclassified": 35.0,
    "cycleway": 18.0,
    "footway": 5.0,
    "pedestrian": 5.0,
    "path": 6.0,
    "steps": 3.5,
    "track": 15.0,
}


def _make_qgs_field(name: str, is_double: bool = False) -> QgsField:
    if Qgis.QGIS_VERSION_INT >= 33800:
        qmt = QMetaType.Type.Double if is_double else QMetaType.Type.QString
        return QgsField(name, qmt)
    qvt = QVariant.Double if is_double else QVariant.String
    return QgsField(name, qvt)


def _is_null_attr(val: object) -> bool:
    if val is None or val == NULL:
        return True
    if isinstance(val, QVariant) and val.isNull():
        return True
    return False


def _find_field_idx(field_names: Sequence[str], aliases: Sequence[str]) -> int:
    lower_map = {name.strip().lower(): idx for idx, name in enumerate(field_names)}
    for alias in aliases:
        if alias in lower_map:
            return lower_map[alias]
    return -1


def _parse_speed_kmh(raw_val: object, highway_str: str) -> float:
    if not _is_null_attr(raw_val):
        text = str(raw_val).strip().lower()
        match = _SPEED_NUMBER_RE.search(text)
        if match:
            val = float(match.group(1))
            if "mph" in text:
                val *= 1.60934
            if 2.0 <= val <= 160.0:
                return val
    hw = highway_str.strip().lower()
    return _HIGHWAY_DEFAULT_KMH.get(hw, 35.0)


def _normalize_drive_direction(oneway_raw: object, junction_str: str, highway_str: str) -> str:
    if not _is_null_attr(oneway_raw):
        tok = str(oneway_raw).strip().upper()
        if tok in {"YES", "TRUE", "1", "+1", "FT", "F", "FORWARD", "DIRECT", "T", "Y"}:
            return "FT"
        if tok in {"-1", "TF", "REVERSE", "BACKWARD", "R"}:
            return "TF"
        if tok in {"NO", "FALSE", "0", "B", "BOTH", "NONE", "TWO-WAY", "TWOWAY", "N"}:
            return "B"
    if junction_str.strip().lower() == "roundabout":
        return "FT"
    if highway_str.strip().lower() in {"motorway", "motorway_link"}:
        return "FT"
    return "B"


def _normalize_cycle_direction(dir_drive: str, bike_ow_raw: object) -> str:
    if not _is_null_attr(bike_ow_raw):
        tok = str(bike_ow_raw).strip().lower()
        if tok in {"no", "false", "0", "opposite", "opposite_lane", "opposite_track", "both", "b"}:
            return "B"
        if tok in {"-1", "tf", "reverse"}:
            return "TF"
        if tok in {"yes", "true", "1", "ft"}:
            return "FT"
    return dir_drive


def _angle_diff_rad(az1_deg: float, az2_deg: float) -> float:
    diff = ((az1_deg - az2_deg + 180.0) % 360.0) - 180.0
    return math.radians(diff)


@dataclass
class RouteSample:
    """Evaluated map-matched state at an intermediate timestamp along a road polyline."""

    latitude: float
    longitude: float
    east_m: float
    north_m: float
    azimuth_deg: float
    speed_mps: float
    u_raw: float
    u_warped: float


class ParameterizedRoute:
    """Duration-weighted metric polyline with C1 dwell-boundary ease-in/out."""

    def __init__(
        self,
        metric_vertices: np.ndarray,
        wgs84_vertices: Sequence[LonLat],
        edge_distances_m: np.ndarray,
        edge_durations_s: np.ndarray,
        start_timestamp: float,
        end_timestamp: float,
        location_method: str,
        movement_mode: str,
        projector: MetricProjector,
        ease_in: bool = False,
        ease_out: bool = False,
        snap_error_start_m: float = 0.0,
        snap_error_end_m: float = 0.0,
    ) -> None:
        self.metric_vertices = np.asarray(metric_vertices, dtype=np.float64)
        if (
            self.metric_vertices.ndim != 2
            or self.metric_vertices.shape[0] < 2
            or self.metric_vertices.shape[1] < 2
        ):
            raise ValueError("ParameterizedRoute requires at least 2 metric vertices of shape (N, 2).")
        n_verts = int(self.metric_vertices.shape[0])
        n_edges = n_verts - 1
        self.wgs84_vertices = list(wgs84_vertices)
        if len(self.wgs84_vertices) != n_verts:
            raise ValueError(
                f"ParameterizedRoute wgs84_vertices length ({len(self.wgs84_vertices)}) "
                f"must equal metric_vertices length ({n_verts})."
            )
        raw_dists = np.asarray(edge_distances_m, dtype=np.float64)
        raw_durs_in = np.asarray(edge_durations_s, dtype=np.float64)
        if raw_dists.ndim != 1 or len(raw_dists) != n_edges:
            raise ValueError(
                f"ParameterizedRoute edge_distances_m length ({len(raw_dists)}) "
                f"must equal n_edges ({n_edges})."
            )
        if raw_durs_in.ndim != 1 or len(raw_durs_in) != n_edges:
            raise ValueError(
                f"ParameterizedRoute edge_durations_s length ({len(raw_durs_in)}) "
                f"must equal n_edges ({n_edges})."
            )
        if (
            not bool(np.all(np.isfinite(self.metric_vertices)))
            or not bool(np.all(np.isfinite(raw_dists)))
            or not bool(np.all(np.isfinite(raw_durs_in)))
        ):
            raise ValueError("ParameterizedRoute vertices, distances, and durations must be finite.")

        self.edge_distances_m = np.maximum(0.0, raw_dists)
        self.total_length_m = float(np.sum(self.edge_distances_m))
        self.start_timestamp = float(start_timestamp)
        self.end_timestamp = float(end_timestamp)
        self.duration_s = max(1e-6, self.end_timestamp - self.start_timestamp)
        self.location_method = str(location_method)
        self.movement_mode = str(movement_mode)
        self.projector = projector
        self.ease_in = bool(ease_in)
        self.ease_out = bool(ease_out)
        self.snap_error_start_m = float(snap_error_start_m)
        self.snap_error_end_m = float(snap_error_end_m)

        raw_durs = np.maximum(0.0, raw_durs_in)
        total_nom_dur = float(np.sum(raw_durs))
        if total_nom_dur <= 1e-9:
            if self.total_length_m > 1e-9:
                raw_durs = self.edge_distances_m.copy()
                total_nom_dur = self.total_length_m
            else:
                raw_durs = np.ones(n_edges, dtype=np.float64)
                total_nom_dur = float(n_edges)

        cum_tau = np.concatenate(([0.0], np.cumsum(raw_durs) / total_nom_dur))
        cum_tau[-1] = 1.0
        self._cum_norm_tau = cum_tau

    def _warp_time(self, u: float) -> tuple[float, float]:
        u_clamped = max(0.0, min(1.0, float(u)))
        if not self.ease_in and not self.ease_out:
            return u_clamped, 1.0

        dt = self.duration_s
        delta_a = (min(20.0, 0.35 * dt) / dt) if self.ease_in else 0.0
        delta_b = (min(20.0, 0.35 * dt) / dt) if self.ease_out else 0.0
        vc = 1.0 / max(1e-6, 1.0 - 0.5 * delta_a - 0.5 * delta_b)

        if delta_a > 0.0 and u_clamped < delta_a:
            return 0.5 * vc * (u_clamped * u_clamped) / delta_a, vc * (u_clamped / delta_a)
        if delta_b > 0.0 and u_clamped > 1.0 - delta_b:
            rem = 1.0 - u_clamped
            return 1.0 - 0.5 * vc * (rem * rem) / delta_b, vc * (rem / delta_b)
        return 0.5 * vc * delta_a + vc * (u_clamped - delta_a), vc

    def evaluate(self, timestamp: float) -> RouteSample:
        """Evaluate map-matched coordinates, heading, and speed at a query timestamp."""
        u_raw = max(0.0, min(1.0, (float(timestamp) - self.start_timestamp) / self.duration_s))
        u_tilde, du_du = self._warp_time(u_raw)

        n_edges = len(self.edge_distances_m)
        idx = int(np.searchsorted(self._cum_norm_tau, u_tilde, side="right")) - 1
        idx = max(0, min(n_edges - 1, idx))

        t0 = float(self._cum_norm_tau[idx])
        t1 = float(self._cum_norm_tau[idx + 1])
        dtau = t1 - t0
        alpha = max(0.0, min(1.0, (u_tilde - t0) / dtau)) if dtau > 1e-12 else 0.0

        p0 = self.metric_vertices[idx]
        p1 = self.metric_vertices[idx + 1]
        east_m = float((1.0 - alpha) * p0[0] + alpha * p1[0])
        north_m = float((1.0 - alpha) * p0[1] + alpha * p1[1])
        lat, lon = self.projector.to_wgs84(east_m, north_m)

        de = float(p1[0] - p0[0])
        dn = float(p1[1] - p0[1])
        if abs(de) < 1e-9 and abs(dn) < 1e-9:
            de = float(self.metric_vertices[-1, 0] - self.metric_vertices[0, 0])
            dn = float(self.metric_vertices[-1, 1] - self.metric_vertices[0, 1])
        azimuth_deg = safe_azimuth_deg(de, dn)

        edge_len_m = float(self.edge_distances_m[idx])
        edge_real_dt = max(1e-6, dtau * self.duration_s)
        speed_mps = max(0.0, du_du * (edge_len_m / edge_real_dt))

        return RouteSample(
            latitude=lat,
            longitude=lon,
            east_m=east_m,
            north_m=north_m,
            azimuth_deg=azimuth_deg,
            speed_mps=speed_mps,
            u_raw=u_raw,
            u_warped=u_tilde,
        )


@dataclass
class TransitRunInput:
    """Contiguous sequence of transit anchors submitted for HMM Viterbi map-matching."""

    run_id: int
    positions: list[PositionRecord]
    metric_coords: np.ndarray
    movement_mode: str
    ease_in: bool = False
    ease_out: bool = False


@dataclass
class _RoadEdgeMeta:
    fid: int
    geom: QgsGeometry
    length_m: float
    dir_drive: str
    dir_cycle: str
    drive_kmh: float
    cycle_kmh: float
    walk_kmh: float


@dataclass
class _SnapCandidate:
    fid: int
    proj_pt: QgsPointXY
    snap_dist_m: float
    s_along_m: float
    allowed_azimuths: tuple[float, ...]
    drive_kmh: float
    graph_vertex: int = -1


class LocalNetworkMatcher:
    """100% offline qgis.analysis Global HMM Viterbi map-matcher on any Line QgsVectorLayer."""

    def __init__(
        self,
        road_layer: Optional[QgsVectorLayer],
        projector: MetricProjector,
        trajectory_bounds_metric: Optional[tuple[float, float, float, float]] = None,
        max_snap_distance_m: float = 120.0,
        max_candidates: int = 5,
        sigma_z_m: float = 10.0,
        beta_m: float = 20.0,
        topology_tolerance_m: float = 0.05,
    ) -> None:
        self.projector = projector
        self.max_snap_distance_m = max(5.0, float(max_snap_distance_m))
        self.max_candidates = max(1, int(max_candidates))
        self.sigma_z_m = max(2.0, float(sigma_z_m))
        self.beta_m = max(2.0, float(beta_m))
        self.topology_tolerance_m = max(1e-3, float(topology_tolerance_m))
        self.is_ready = False
        self._metric_layer: Optional[QgsVectorLayer] = None
        self._spatial_index: Optional[QgsSpatialIndex] = None
        self._edges: dict[int, _RoadEdgeMeta] = {}

        if road_layer is None or sip.isdeleted(road_layer) or not road_layer.isValid():
            return
        if QgsWkbTypes.geometryType(road_layer.wkbType()) != Qgis.GeometryType.Line:
            return
        if road_layer.featureCount() <= 0:
            return

        self._build_metric_road_network(road_layer, trajectory_bounds_metric)

    def _build_metric_road_network(
        self,
        road_layer: QgsVectorLayer,
        trajectory_bounds_metric: Optional[tuple[float, float, float, float]],
    ) -> None:
        src_crs = (
            road_layer.crs()
            if road_layer.crs().isValid()
            else QgsCoordinateReferenceSystem.fromEpsgId(4326)
        )
        ctx = QgsCoordinateTransformContext()
        to_metric = QgsCoordinateTransform(src_crs, self.projector.metric_crs, ctx)
        from_metric = QgsCoordinateTransform(self.projector.metric_crs, src_crs, ctx)

        request = QgsFeatureRequest()
        if trajectory_bounds_metric is not None:
            min_e, min_n, max_e, max_n = trajectory_bounds_metric
            margin = max(2500.0, 4.0 * self.max_snap_distance_m)
            metric_rect = QgsRectangle(min_e - margin, min_n - margin, max_e + margin, max_n + margin)
            try:
                src_rect = from_metric.transformBoundingBox(metric_rect)
                if not src_rect.isEmpty() and src_rect.isFinite():
                    request.setFilterRect(src_rect)
            except QgsCsException:
                request = QgsFeatureRequest()

        mem_layer = QgsVectorLayer("LineString", "edi_metric_roads", "memory")
        mem_layer.setCrs(self.projector.metric_crs)
        dp = mem_layer.dataProvider()
        if dp is None:
            return
        dp.addAttributes(
            [
                _make_qgs_field("dir_drive", is_double=False),
                _make_qgs_field("dir_cycle", is_double=False),
                _make_qgs_field("drive_kmh", is_double=True),
                _make_qgs_field("cycle_kmh", is_double=True),
                _make_qgs_field("walk_kmh", is_double=True),
            ]
        )
        mem_layer.updateFields()
        target_fields = mem_layer.fields()

        src_field_names = [f.name() for f in road_layer.fields()]
        ow_idx = _find_field_idx(src_field_names, _ONEWAY_ALIASES)
        bow_idx = _find_field_idx(src_field_names, _BIKE_ONEWAY_ALIASES)
        junc_idx = _find_field_idx(src_field_names, _JUNCTION_ALIASES)
        hw_idx = _find_field_idx(src_field_names, _HIGHWAY_ALIASES)
        spd_idx = _find_field_idx(src_field_names, _MAXSPEED_ALIASES)

        new_features: list[QgsFeature] = []
        for feat in road_layer.getFeatures(request):
            geom = feat.geometry()
            if geom is None or geom.isNull() or geom.isEmpty():
                continue
            work_geom = QgsGeometry(geom)
            if QgsWkbTypes.isCurvedType(work_geom.wkbType()):
                curved = work_geom.constGet()
                if curved is not None:
                    work_geom = QgsGeometry(curved.segmentize())
            reprojected = True
            try:
                work_geom.transform(to_metric)
            except QgsCsException:
                reprojected = False
            if not reprojected:
                continue

            attrs = feat.attributes()
            hw_str = str(attrs[hw_idx]) if (hw_idx >= 0 and not _is_null_attr(attrs[hw_idx])) else ""
            junc_str = str(attrs[junc_idx]) if (junc_idx >= 0 and not _is_null_attr(attrs[junc_idx])) else ""
            ow_raw = attrs[ow_idx] if ow_idx >= 0 else None
            bow_raw = attrs[bow_idx] if bow_idx >= 0 else None
            spd_raw = attrs[spd_idx] if spd_idx >= 0 else None

            dir_drive = _normalize_drive_direction(ow_raw, junc_str, hw_str)
            dir_cycle = _normalize_cycle_direction(dir_drive, bow_raw)
            drive_kmh = _parse_speed_kmh(spd_raw, hw_str)
            cycle_kmh = min(22.0, max(10.0, 0.5 * drive_kmh)) if hw_str != "cycleway" else 18.0
            walk_kmh = 3.5 if hw_str.strip().lower() == "steps" else 5.0

            polylines = (
                work_geom.asMultiPolyline()
                if work_geom.isMultipart()
                else [work_geom.asPolyline()]
            )
            for part in polylines:
                if len(part) < 2:
                    continue
                part_geom = QgsGeometry.fromPolylineXY([QgsPointXY(float(p.x()), float(p.y())) for p in part])
                if part_geom.isNull() or part_geom.length() <= 1e-4:
                    continue
                new_f = QgsFeature(target_fields)
                new_f.setGeometry(part_geom)
                new_f.setAttributes([dir_drive, dir_cycle, drive_kmh, cycle_kmh, walk_kmh])
                new_features.append(new_f)

        if not new_features:
            return

        dp.addFeatures(new_features)
        mem_layer.updateExtents()
        if mem_layer.featureCount() <= 0:
            return

        edges: dict[int, _RoadEdgeMeta] = {}
        for stored_f in mem_layer.getFeatures():
            fid = int(stored_f.id())
            g = stored_f.geometry()
            st_attrs = stored_f.attributes()
            edges[fid] = _RoadEdgeMeta(
                fid=fid,
                geom=QgsGeometry(g),
                length_m=float(g.length()),
                dir_drive=str(st_attrs[0]),
                dir_cycle=str(st_attrs[1]),
                drive_kmh=float(st_attrs[2]),
                cycle_kmh=float(st_attrs[3]),
                walk_kmh=float(st_attrs[4]),
            )

        self._metric_layer = mem_layer
        self._edges = edges
        self._spatial_index = QgsSpatialIndex(
            mem_layer.getFeatures(),
            flags=QgsSpatialIndex.FlagStoreFeatureGeometries,
        )
        self.is_ready = True

    def _find_candidates_for_point(
        self,
        east_m: float,
        north_m: float,
        dir_field: int,
    ) -> list[_SnapCandidate]:
        if not self.is_ready or self._spatial_index is None:
            return []

        query_pt = QgsPointXY(float(east_m), float(north_m))
        query_geom = QgsGeometry.fromPointXY(query_pt)
        near_fids = self._spatial_index.nearestNeighbor(
            query_pt,
            self.max_candidates * 3,
            self.max_snap_distance_m,
        )
        if not near_fids:
            return []

        candidates: list[_SnapCandidate] = []
        used_coords: list[tuple[float, float]] = []

        for raw_fid in near_fids:
            meta = self._edges.get(int(raw_fid))
            if meta is None or meta.length_m <= 1e-4:
                continue

            s_along = float(meta.geom.lineLocatePoint(query_geom))
            s_along = max(0.0, min(meta.length_m, s_along))
            interp_geom = meta.geom.interpolate(s_along)
            if interp_geom.isNull() or interp_geom.isEmpty():
                continue
            proj_pt = interp_geom.asPoint()
            snap_dist = math.hypot(float(proj_pt.x()) - east_m, float(proj_pt.y()) - north_m)
            if snap_dist > self.max_snap_distance_m:
                continue

            # Tie-break interior overpass crossings so makeGraph binds distinct features
            px, py = float(proj_pt.x()), float(proj_pt.y())
            if 0.2 < s_along < (meta.length_m - 0.2):
                for ux, uy in used_coords:
                    if math.hypot(px - ux, py - uy) < 0.05:
                        nudged_s = min(meta.length_m - 0.05, s_along + 0.10)
                        nudged_g = meta.geom.interpolate(nudged_s)
                        if not nudged_g.isNull():
                            proj_pt = nudged_g.asPoint()
                            px, py = float(proj_pt.x()), float(proj_pt.y())
                            s_along = nudged_s
                        break

            az_rad = float(meta.geom.interpolateAngle(min(max(0.0, s_along), meta.length_m)))
            az_fwd = (math.degrees(az_rad) + 360.0) % 360.0
            az_rev = (az_fwd + 180.0) % 360.0

            if dir_field == -1:
                allowed = (az_fwd, az_rev)
            else:
                edge_dir = meta.dir_drive if dir_field == 0 else meta.dir_cycle
                if edge_dir == "FT":
                    allowed = (az_fwd,)
                elif edge_dir == "TF":
                    allowed = (az_rev,)
                else:
                    allowed = (az_fwd, az_rev)

            used_coords.append((px, py))
            candidates.append(
                _SnapCandidate(
                    fid=meta.fid,
                    proj_pt=QgsPointXY(px, py),
                    snap_dist_m=snap_dist,
                    s_along_m=s_along,
                    allowed_azimuths=allowed,
                    drive_kmh=meta.drive_kmh,
                )
            )

        candidates.sort(key=lambda c: c.snap_dist_m)
        return candidates[: self.max_candidates]

    def match_runs(
        self,
        runs: Sequence[TransitRunInput],
        feedback: Optional[QgsFeedback] = None,
    ) -> dict[int, list[Optional[ParameterizedRoute]]]:
        """Batch-match transit runs via single-pass QgsGraphBuilder + Broken-Chain Viterbi."""
        results: dict[int, list[Optional[ParameterizedRoute]]] = {
            r.run_id: [None] * max(0, len(r.positions) - 1) for r in runs
        }
        if not self.is_ready or self._metric_layer is None or not runs:
            return results

        mode_groups: dict[str, list[TransitRunInput]] = {}
        for r in runs:
            if len(r.positions) < 2:
                continue
            valid_modes = {"walking", "cycling", "driving", "rapid_transit"}
            key = r.movement_mode if r.movement_mode in valid_modes else "walking"
            group_key = "driving" if key == "rapid_transit" else key
            mode_groups.setdefault(group_key, []).append(r)

        mode_specs = {
            "walking": (-1, 4, 5.0, 2.5, 4.5),
            "cycling": (1, 3, 16.0, 9.0, 15.0),
            "driving": (0, 2, 40.0, 33.0, 55.0),
        }

        for group_key, group_runs in mode_groups.items():
            if feedback is not None and feedback.isCanceled():
                return results
            dir_field, spd_field, default_kmh, v_soft, v_max = mode_specs[group_key]

            run_cands: dict[int, list[list[_SnapCandidate]]] = {}
            unique_pt_map: dict[tuple[int, int], QgsPointXY] = {}

            for r in group_runs:
                step_cands: list[list[_SnapCandidate]] = []
                for k in range(len(r.positions)):
                    c_list = self._find_candidates_for_point(
                        float(r.metric_coords[k, 0]),
                        float(r.metric_coords[k, 1]),
                        dir_field=dir_field,
                    )
                    for cand in c_list:
                        pt_key = (int(round(cand.proj_pt.x() * 1000.0)), int(round(cand.proj_pt.y() * 1000.0)))
                        if pt_key not in unique_pt_map:
                            unique_pt_map[pt_key] = cand.proj_pt
                    step_cands.append(c_list)
                run_cands[r.run_id] = step_cands

            if not unique_pt_map:
                continue

            unique_keys = list(unique_pt_map.keys())
            unique_pts = [unique_pt_map[k] for k in unique_keys]

            director = QgsVectorLayerDirector(
                self._metric_layer,
                dir_field,
                "FT",
                "TF",
                "B",
                QgsVectorLayerDirector.Direction.DirectionBoth,
            )
            director.addStrategy(QgsNetworkDistanceStrategy())
            director.addStrategy(QgsNetworkSpeedStrategy(spd_field, default_kmh, 1000.0 / 3600.0))
            builder = QgsGraphBuilder(self.projector.metric_crs, False, self.topology_tolerance_m, "")
            tied_pts = director.makeGraph(builder, unique_pts, feedback)
            if feedback is not None and feedback.isCanceled():
                return results
            graph = builder.graph()

            key_to_vertex: dict[tuple[int, int], int] = {}
            for key_pt, tied in zip(unique_keys, tied_pts):
                key_to_vertex[key_pt] = int(graph.findVertex(tied))

            for r in group_runs:
                for c_list in run_cands[r.run_id]:
                    for cand in c_list:
                        pt_key = (int(round(cand.proj_pt.x() * 1000.0)), int(round(cand.proj_pt.y() * 1000.0)))
                        cand.graph_vertex = key_to_vertex.get(pt_key, -1)

            dijkstra_cache: dict[int, tuple[list[int], list[float]]] = {}
            for r in group_runs:
                if feedback is not None and feedback.isCanceled():
                    return results
                results[r.run_id] = self._viterbi_match_single_run(
                    run=r,
                    step_cands=run_cands[r.run_id],
                    graph=graph,
                    dijkstra_cache=dijkstra_cache,
                    v_soft=v_soft,
                    v_max=v_max,
                )

        return results

    def _viterbi_match_single_run(
        self,
        run: TransitRunInput,
        step_cands: list[list[_SnapCandidate]],
        graph: object,
        dijkstra_cache: dict[int, tuple[list[int], list[float]]],
        v_soft: float,
        v_max: float,
    ) -> list[Optional[ParameterizedRoute]]:
        n_steps = len(run.positions)
        legs: list[Optional[ParameterizedRoute]] = [None] * (n_steps - 1)
        is_rapid = run.movement_mode == "rapid_transit"

        def _get_dijkstra(v_src: int) -> tuple[list[int], list[float]]:
            cached = dijkstra_cache.get(v_src)
            if cached is None:
                tree, cost = QgsGraphAnalyzer.dijkstra(graph, v_src, 0)
                cached = (list(tree), [float(c) for c in cost])
                dijkstra_cache[v_src] = cached
            return cached

        def _emission_logp(k_idx: int, cand: _SnapCandidate) -> float:
            sig_k = max(self.sigma_z_m, min(35.0, float(run.positions[k_idx].accuracy_m)))
            em = -0.5 * ((cand.snap_dist_m / sig_k) ** 2)
            # Local trajectory chord heading alignment
            if k_idx + 1 < n_steps:
                vec = run.metric_coords[k_idx + 1] - run.metric_coords[k_idx]
                dt_loc = max(1e-6, float(run.positions[k_idx + 1].timestamp - run.positions[k_idx].timestamp))
            else:
                vec = run.metric_coords[k_idx] - run.metric_coords[k_idx - 1]
                dt_loc = max(1e-6, float(run.positions[k_idx].timestamp - run.positions[k_idx - 1].timestamp))
            chord_len = float(np.hypot(vec[0], vec[1]))
            if chord_len >= 8.0 and (chord_len / dt_loc) >= 0.8:
                obs_az = safe_azimuth_deg(float(vec[0]), float(vec[1]))
                min_cos = max(math.cos(_angle_diff_rad(obs_az, a_az)) for a_az in cand.allowed_azimuths)
                em -= 1.5 * (1.0 - min_cos)
            return em

        def _solve_subchain(start_k: int, end_k: int) -> None:
            if end_k - start_k < 1:
                return
            dp: list[np.ndarray] = []
            backptr: list[np.ndarray] = []
            chain_head = start_k

            c0 = step_cands[start_k]
            dp.append(np.array([_emission_logp(start_k, c) for c in c0], dtype=np.float64))
            backptr.append(np.full(len(c0), -1, dtype=int))

            for k in range(start_k + 1, end_k + 1):
                prev_c = step_cands[k - 1]
                curr_c = step_cands[k]
                prev_dp = dp[-1]
                cur_dp = np.full(len(curr_c), -math.inf, dtype=np.float64)
                cur_bp = np.full(len(curr_c), -1, dtype=int)

                dt_k = max(1e-6, float(run.positions[k].timestamp - run.positions[k - 1].timestamp))
                d_euclid = float(np.hypot(*(run.metric_coords[k] - run.metric_coords[k - 1])))
                sig_prev = max(self.sigma_z_m, min(35.0, float(run.positions[k - 1].accuracy_m)))
                sig_curr = max(self.sigma_z_m, min(35.0, float(run.positions[k].accuracy_m)))
                em_arr = np.array([_emission_logp(k, c) for c in curr_c], dtype=np.float64)

                for i_prev, cand_i in enumerate(prev_c):
                    if not math.isfinite(float(prev_dp[i_prev])) or cand_i.graph_vertex < 0:
                        continue
                    if is_rapid and (cand_i.snap_dist_m > 30.0 or cand_i.drive_kmh < 70.0):
                        continue
                    tree_i, cost_i = _get_dijkstra(cand_i.graph_vertex)

                    for j_curr, cand_j in enumerate(curr_c):
                        vj = cand_j.graph_vertex
                        if vj < 0:
                            continue
                        if is_rapid and (cand_j.snap_dist_m > 30.0 or cand_j.drive_kmh < 70.0):
                            continue

                        if vj == cand_i.graph_vertex:
                            d_net = 0.0
                        elif vj < len(cost_i) and tree_i[vj] != -1 and math.isfinite(cost_i[vj]) and cost_i[vj] >= 0.0:
                            d_net = cost_i[vj]
                        else:
                            continue

                        if d_net > v_max * dt_k + 25.0:
                            continue
                        if is_rapid:
                            if d_net > 1.20 * d_euclid + 15.0:
                                continue
                        elif d_net > max(3.5 * d_euclid + 100.0, d_euclid + 800.0):
                            continue

                        # Reject dead-end snap-back / disconnected-island overhang transitions
                        severe_mismatch = (
                            (d_euclid >= 25.0 and d_net < 0.35 * d_euclid)
                            or abs(d_net - d_euclid) > max(45.0, 0.75 * d_euclid)
                        )
                        if severe_mismatch and (
                            cand_j.snap_dist_m > max(35.0, 3.0 * sig_curr)
                            or cand_i.snap_dist_m > max(35.0, 3.0 * sig_prev)
                        ):
                            continue

                        speed_pen = 0.5 * max(0.0, ((d_net - 25.0) / dt_k) - v_soft)
                        trans_logp = -abs(d_net - d_euclid) / self.beta_m - speed_pen
                        step_logp = trans_logp + float(em_arr[j_curr])
                        if step_logp < -20.0:
                            continue
                        if (k - 1) == chain_head and (float(prev_dp[i_prev]) + trans_logp) < -20.0:
                            continue

                        score = float(prev_dp[i_prev]) + step_logp
                        if score > float(cur_dp[j_curr]):
                            cur_dp[j_curr] = score
                            cur_bp[j_curr] = i_prev

                if np.any(np.isfinite(cur_dp)):
                    dp.append(cur_dp)
                    backptr.append(cur_bp)
                else:
                    # Broken-chain Viterbi: finalize chain_head .. k-1 and re-seed at k
                    _backtrack_segment_range(chain_head, k - 1, dp, backptr)
                    chain_head = k
                    dp = [em_arr]
                    backptr = [np.full(len(curr_c), -1, dtype=int)]

            _backtrack_segment_range(chain_head, end_k, dp, backptr)

        def _backtrack_segment_range(
            c_start: int,
            c_end: int,
            dp_list: list[np.ndarray],
            bp_list: list[np.ndarray],
        ) -> None:
            if c_end - c_start < 1 or not dp_list:
                return
            last_scores = dp_list[-1]
            if not np.any(np.isfinite(last_scores)):
                return
            best_state = int(np.argmax(last_scores))
            chosen = [0] * len(dp_list)
            chosen[-1] = best_state
            for rel_k in range(len(dp_list) - 1, 0, -1):
                prev_state = int(bp_list[rel_k][chosen[rel_k]])
                if prev_state < 0:
                    return
                chosen[rel_k - 1] = prev_state

            for rel_k in range(len(dp_list) - 1):
                abs_k = c_start + rel_k
                ci = step_cands[abs_k][chosen[rel_k]]
                cj = step_cands[abs_k + 1][chosen[rel_k + 1]]
                legs[abs_k] = self._build_route_from_graph(
                    graph=graph,
                    dijkstra_cache=dijkstra_cache,
                    cand_start=ci,
                    cand_end=cj,
                    t_start=float(run.positions[abs_k].timestamp),
                    t_end=float(run.positions[abs_k + 1].timestamp),
                    movement_mode=run.movement_mode,
                    ease_in=(run.ease_in and abs_k == 0),
                    ease_out=(run.ease_out and abs_k == n_steps - 2),
                )

        # Partition run at un-snappable anchors (len(step_cands[k]) == 0)
        idx = 0
        while idx < n_steps:
            while idx < n_steps and not step_cands[idx]:
                idx += 1
            if idx >= n_steps:
                break
            sub_end = idx
            while sub_end + 1 < n_steps and step_cands[sub_end + 1]:
                sub_end += 1
            if sub_end > idx:
                _solve_subchain(idx, sub_end)
            idx = sub_end + 1

        return legs

    def _build_route_from_graph(
        self,
        graph: object,
        dijkstra_cache: dict[int, tuple[list[int], list[float]]],
        cand_start: _SnapCandidate,
        cand_end: _SnapCandidate,
        t_start: float,
        t_end: float,
        movement_mode: str,
        ease_in: bool,
        ease_out: bool,
    ) -> Optional[ParameterizedRoute]:
        v_start = cand_start.graph_vertex
        v_end = cand_end.graph_vertex
        if v_start < 0 or v_end < 0:
            return None

        if v_start == v_end:
            px, py = float(cand_start.proj_pt.x()), float(cand_start.proj_pt.y())
            metric_v = np.array([[px, py], [px, py]], dtype=np.float64)
            lat, lon = self.projector.to_wgs84(px, py)
            ll = LonLat(lon=lon, lat=lat)
            return ParameterizedRoute(
                metric_vertices=metric_v,
                wgs84_vertices=[ll, ll],
                edge_distances_m=np.array([0.0], dtype=np.float64),
                edge_durations_s=np.array([max(1e-3, t_end - t_start)], dtype=np.float64),
                start_timestamp=t_start,
                end_timestamp=t_end,
                location_method="hmm_local_network",
                movement_mode=movement_mode,
                projector=self.projector,
                ease_in=ease_in,
                ease_out=ease_out,
                snap_error_start_m=cand_start.snap_dist_m,
                snap_error_end_m=cand_end.snap_dist_m,
            )

        cached = dijkstra_cache.get(v_start)
        if cached is None:
            t_raw, c_raw = QgsGraphAnalyzer.dijkstra(graph, v_start, 0)
            cached = (list(t_raw), [float(x) for x in c_raw])
            dijkstra_cache[v_start] = cached
        tree, _ = cached

        edge_ids: list[int] = []
        cur_v = v_end
        guard = 0
        max_guard = int(graph.edgeCount()) + 5  # type: ignore[attr-defined]
        while cur_v != v_start and guard < max_guard:
            e_id = tree[cur_v]
            if e_id < 0:
                return None
            edge_ids.append(e_id)
            edge_obj = graph.edge(e_id)  # type: ignore[attr-defined]
            cur_v = int(edge_obj.fromVertex())
            guard += 1

        if cur_v != v_start or not edge_ids:
            return None
        edge_ids.reverse()

        pts_xy: list[tuple[float, float]] = []
        dists: list[float] = []
        durs: list[float] = []

        first_v_pt = graph.vertex(v_start).point()  # type: ignore[attr-defined]
        pts_xy.append((float(first_v_pt.x()), float(first_v_pt.y())))

        for e_id in edge_ids:
            e_obj = graph.edge(e_id)  # type: ignore[attr-defined]
            to_pt = graph.vertex(int(e_obj.toVertex())).point()  # type: ignore[attr-defined]
            pts_xy.append((float(to_pt.x()), float(to_pt.y())))
            dists.append(max(0.0, float(e_obj.cost(0))))
            durs.append(max(0.0, float(e_obj.cost(1))))

        metric_v = np.asarray(pts_xy, dtype=np.float64)
        lats, lons = self.projector.to_wgs84_many(metric_v)
        wgs_v = [LonLat(lon=float(lons[i]), lat=float(lats[i])) for i in range(len(metric_v))]

        return ParameterizedRoute(
            metric_vertices=metric_v,
            wgs84_vertices=wgs_v,
            edge_distances_m=np.asarray(dists, dtype=np.float64),
            edge_durations_s=np.asarray(durs, dtype=np.float64),
            start_timestamp=t_start,
            end_timestamp=t_end,
            location_method="hmm_local_network",
            movement_mode=movement_mode,
            projector=self.projector,
            ease_in=ease_in,
            ease_out=ease_out,
            snap_error_start_m=cand_start.snap_dist_m,
            snap_error_end_m=cand_end.snap_dist_m,
        )


class TokenBucketRateLimiter:
    """Thread-safe cancellable token-bucket HTTP rate limiter."""

    def __init__(self, rate_per_sec: float = 1.0, burst: float = 2.0) -> None:
        self.rate = max(0.1, float(rate_per_sec))
        self.burst = max(1.0, float(burst))
        self._tokens = self.burst
        self._last_ts = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, feedback: Optional[QgsFeedback] = None) -> bool:
        while True:
            if feedback is not None and feedback.isCanceled():
                return False
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.burst, self._tokens + (now - self._last_ts) * self.rate)
                self._last_ts = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return True
                wait_s = (1.0 - self._tokens) / self.rate
            time.sleep(min(0.05, max(0.005, wait_s)))


def default_osrm_cache_path() -> Path:
    """Return persistent OSRM cache location outside plugin_dir and system temp dirs."""
    env_override = os.environ.get("ENV_DATA_INTERPOLATOR_CACHE_DIR", "").strip()
    if env_override:
        return Path(env_override) / "osrm_cache.json"

    q_cache = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericCacheLocation)
    base_dir = Path(q_cache) if q_cache else (Path.home() / ".cache")
    return base_dir / "env_data_interpolator" / "osrm_cache.json"


def _qgis_http_get(url: str, feedback: Optional[QgsFeedback] = None) -> tuple[int, bytes, str]:
    """Perform proxy-aware HTTP GET via QgsNetworkAccessManager.blockingGet (zero urllib.request)."""
    req = QNetworkRequest(QUrl(url))
    ua = (
        "QGIS-EnvironmentalDataInterpolator/1.0 "
        "(+https://github.com/Behzad-Chaharbakhsh/ENV-DATA-INTERPOLATOR)"
    )
    req.setHeader(QNetworkRequest.KnownHeaders.UserAgentHeader, ua)
    req.setRawHeader(b"X-QGIS-Plugin", ua.encode("utf-8"))
    nam = QgsNetworkAccessManager.instance()
    reply = (
        nam.blockingGet(req, "", True, feedback)
        if feedback is not None
        else nam.blockingGet(req, "", True)
    )
    status_attr = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
    http_status = int(status_attr) if status_attr is not None else 0
    if reply.error() != QNetworkReply.NetworkError.NoError:
        return http_status, b"", str(reply.errorString())
    return (http_status or 200), bytes(reply.content()), ""


def _is_finite_nonneg_number(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    fval = float(val)
    return math.isfinite(fval) and fval >= 0.0


def _is_valid_osrm_coord_pair(item: object) -> bool:
    if not isinstance(item, (list, tuple)) or len(item) < 2:
        return False
    c0, c1 = item[0], item[1]
    if isinstance(c0, bool) or isinstance(c1, bool):
        return False
    if not isinstance(c0, (int, float)) or not isinstance(c1, (int, float)):
        return False
    return is_valid_lon_lat(float(c0), float(c1))


def _is_valid_osrm_linestring_geom(geom: object) -> bool:
    if not isinstance(geom, dict) or geom.get("type") != "LineString":
        return False
    coords = geom.get("coordinates")
    if not isinstance(coords, list) or len(coords) < 2:
        return False
    return all(_is_valid_osrm_coord_pair(pt) for pt in coords)


def _reject_nonfinite_json_constant(token: str) -> float:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _loads_strict_json(raw_text: str) -> object:
    return json.loads(raw_text, parse_constant=_reject_nonfinite_json_constant)


def _has_only_finite_numbers(root: object) -> bool:
    """Iteratively verify that no float anywhere in a parsed JSON structure is NaN or Inf."""
    stack: list[object] = [root]
    while stack:
        curr = stack.pop()
        if isinstance(curr, float):
            if not math.isfinite(curr):
                return False
        elif isinstance(curr, dict):
            for k, v in curr.items():
                if isinstance(k, float) and not math.isfinite(k):
                    return False
                stack.append(v)
        elif isinstance(curr, (list, tuple)):
            stack.extend(curr)
    return True


def _infer_osrm_kind_from_url(url: str) -> Optional[str]:
    if "/match/v1/" in url:
        return "match"
    if "/route/v1/" in url:
        return "route"
    return None


def _are_valid_osrm_legs_for_coords(legs_obj: object, n_edges: int) -> bool:
    if not isinstance(legs_obj, list) or len(legs_obj) < 1 or n_edges < 1:
        return False

    has_any_ann = False
    has_missing_ann = False
    total_ann_edges = 0

    for leg in legs_obj:
        if not isinstance(leg, dict):
            return False
        for num_key in ("duration", "distance"):
            if num_key in leg and leg[num_key] is not None:
                if not _is_finite_nonneg_number(leg[num_key]):
                    return False

        ann = leg.get("annotation")
        if ann is None:
            has_missing_ann = True
            continue

        has_any_ann = True
        if not isinstance(ann, dict):
            return False
        durs = ann.get("duration")
        dists = ann.get("distance")
        if durs is None and dists is None:
            return False

        dur_len: Optional[int] = None
        dist_len: Optional[int] = None
        if durs is not None:
            if (
                not isinstance(durs, list)
                or len(durs) < 1
                or not all(_is_finite_nonneg_number(x) for x in durs)
            ):
                return False
            dur_len = len(durs)
        if dists is not None:
            if (
                not isinstance(dists, list)
                or len(dists) < 1
                or not all(_is_finite_nonneg_number(x) for x in dists)
            ):
                return False
            dist_len = len(dists)
        if dur_len is not None and dist_len is not None and dur_len != dist_len:
            return False

        leg_edges = dur_len if dur_len is not None else (dist_len or 0)
        if leg_edges < 1:
            return False
        total_ann_edges += leg_edges

    if has_any_ann:
        if has_missing_ann or total_ann_edges != n_edges:
            return False
    return True


def _is_valid_osrm_payload(
    parsed: object,
    expected_kind: Optional[str] = None,
    expected_route_legs: Optional[int] = None,
) -> bool:
    """Validate OSRM /match/v1/ or /route/v1/ JSON schema, finiteness, and WGS84 coords before caching."""
    if not isinstance(parsed, dict) or not _has_only_finite_numbers(parsed):
        return False
    if str(parsed.get("code", "")).lower() != "ok":
        return False

    has_matchings = "matchings" in parsed
    has_routes = "routes" in parsed
    if has_matchings == has_routes:
        return False
    if expected_kind == "match" and not has_matchings:
        return False
    if expected_kind == "route" and not has_routes:
        return False

    if has_matchings:
        matchings = parsed.get("matchings")
        tracepoints = parsed.get("tracepoints")
        if not isinstance(matchings, list) or not matchings:
            return False
        if not isinstance(tracepoints, list) or len(tracepoints) < 2:
            return False

        wps_by_matching: list[list[int]] = [[] for _ in range(len(matchings))]
        non_null_tps = 0
        for tp in tracepoints:
            if tp is None:
                continue
            if not isinstance(tp, dict):
                return False
            loc = tp.get("location")
            if loc is not None and not _is_valid_osrm_coord_pair(loc):
                return False
            m_idx = tp.get("matchings_index")
            wp_idx = tp.get("waypoint_index")
            if isinstance(m_idx, bool) or not isinstance(m_idx, int):
                return False
            if isinstance(wp_idx, bool) or not isinstance(wp_idx, int):
                return False
            if m_idx < 0 or m_idx >= len(matchings) or wp_idx < 0:
                return False
            wps_by_matching[m_idx].append(wp_idx)
            non_null_tps += 1

        if non_null_tps < 2:
            return False

        for m_idx, m_obj in enumerate(matchings):
            if not isinstance(m_obj, dict):
                return False
            geom = m_obj.get("geometry")
            if not _is_valid_osrm_linestring_geom(geom):
                return False
            coords = geom.get("coordinates")  # type: ignore[union-attr]
            n_edges = len(coords) - 1  # type: ignore[arg-type]
            for num_key in ("duration", "distance"):
                if num_key in m_obj and m_obj[num_key] is not None:
                    if not _is_finite_nonneg_number(m_obj[num_key]):
                        return False
            m_legs = m_obj.get("legs")
            if not _are_valid_osrm_legs_for_coords(m_legs, n_edges):
                return False
            wps = wps_by_matching[m_idx]
            if len(wps) < 2 or wps[0] != 0 or wps[-1] != len(m_legs):  # type: ignore[arg-type]
                return False
            for w_pos in range(1, len(wps)):
                step = wps[w_pos] - wps[w_pos - 1]
                if step not in (0, 1):
                    return False

    if has_routes:
        routes = parsed.get("routes")
        if not isinstance(routes, list) or not routes:
            return False
        waypoints = parsed.get("waypoints")
        expected_legs_from_wps: Optional[int] = None
        if waypoints is not None:
            if not isinstance(waypoints, list) or len(waypoints) < 2:
                return False
            for wp in waypoints:
                if not isinstance(wp, dict):
                    return False
                loc = wp.get("location")
                if loc is not None and not _is_valid_osrm_coord_pair(loc):
                    return False
            expected_legs_from_wps = len(waypoints) - 1

        for r_obj in routes:
            if not isinstance(r_obj, dict):
                return False
            geom = r_obj.get("geometry")
            if not _is_valid_osrm_linestring_geom(geom):
                return False
            coords = geom.get("coordinates")  # type: ignore[union-attr]
            n_edges = len(coords) - 1  # type: ignore[arg-type]
            for num_key in ("duration", "distance"):
                if num_key in r_obj and r_obj[num_key] is not None:
                    if not _is_finite_nonneg_number(r_obj[num_key]):
                        return False
            r_legs = r_obj.get("legs")
            if not _are_valid_osrm_legs_for_coords(r_legs, n_edges):
                return False
            if expected_legs_from_wps is not None and len(r_legs) != expected_legs_from_wps:  # type: ignore[arg-type]
                return False
            if expected_route_legs is not None and len(r_legs) != expected_route_legs:  # type: ignore[arg-type]
                return False

    return True


class OsrmNetworkMatcher:
    """Opt-in multi-profile OSRM /match/v1/ & /route/v1/ matcher via QgsNetworkAccessManager."""

    def __init__(
        self,
        base_url: str,
        projector: MetricProjector,
        max_snap_distance_m: float = 120.0,
        cache_path: Optional[Path] = None,
        max_cache_entries: int = 2000,
    ) -> None:
        self.projector = projector
        self.max_snap_distance_m = max(10.0, float(max_snap_distance_m))
        self.max_cache_entries = max(50, int(max_cache_entries))

        raw_url = (base_url or "").strip().rstrip("/")
        had_routed_suffix = False
        for suffix in ("/routed-foot", "/routed-bike", "/routed-car"):
            if raw_url.lower().endswith(suffix):
                raw_url = raw_url[: -len(suffix)]
                had_routed_suffix = True
                break

        self.server_root = raw_url
        parsed = urllib.parse.urlparse(self.server_root) if self.server_root else urllib.parse.urlparse("")
        host = (parsed.hostname or "").lower()
        self.is_ready = bool(self.server_root and parsed.scheme in {"http", "https"} and host)
        self.is_fossgis_de = ("openstreetmap.de" in host) or had_routed_suffix
        is_loopback = host in {"127.0.0.1", "localhost", "::1"}

        self.rate_limiter = (
            TokenBucketRateLimiter(rate_per_sec=100.0, burst=50.0)
            if is_loopback
            else TokenBucketRateLimiter(rate_per_sec=1.0, burst=2.0)
        )
        self.cache_path = Path(cache_path) if cache_path is not None else default_osrm_cache_path()
        self._cache_lock = threading.Lock()
        self._disk_cache: dict[str, dict[str, object]] = {}
        if self.is_ready or cache_path is not None:
            self._load_disk_cache()
        self._session_failures: set[str] = set()

    def _load_disk_cache(self) -> None:
        if not self.cache_path.exists():
            return
        needs_scrub = False
        cleaned: dict[str, dict[str, object]] = {}
        try:
            raw_text = self.cache_path.read_text(encoding="utf-8")
            payload = _loads_strict_json(raw_text)
            if not isinstance(payload, dict):
                needs_scrub = True
            else:
                for k, v in payload.items():
                    key_str = str(k)
                    inferred_kind = _infer_osrm_kind_from_url(key_str)
                    if (
                        isinstance(k, str)
                        and isinstance(v, dict)
                        and _is_valid_osrm_payload(v, expected_kind=inferred_kind)
                    ):
                        cleaned[key_str] = v
                    else:
                        needs_scrub = True
                if len(cleaned) > self.max_cache_entries:
                    needs_scrub = True
        except (OSError, ValueError, RecursionError) as exc:
            QgsMessageLog.logMessage(
                f"Resetting unreadable OSRM cache ({exc})",
                "EnvironmentalDataInterpolator",
                Qgis.MessageLevel.Warning,
            )
            needs_scrub = True

        with self._cache_lock:
            self._disk_cache = cleaned
            if needs_scrub:
                self._save_disk_cache_locked()

    def _save_disk_cache_locked(self) -> None:
        while len(self._disk_cache) > self.max_cache_entries:
            oldest_key = next(iter(self._disk_cache))
            self._disk_cache.pop(oldest_key, None)

        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = self.cache_path.parent / (
                f".osrm_cache.{os.getpid()}.{threading.get_ident()}.pending"
            )
            tmp_file.write_text(
                json.dumps(self._disk_cache, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            tmp_file.replace(self.cache_path)
        except (OSError, ValueError) as exc:
            QgsMessageLog.logMessage(
                f"Could not persist OSRM cache: {exc}",
                "EnvironmentalDataInterpolator",
                Qgis.MessageLevel.Warning,
            )

    @staticmethod
    def _cache_key(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()

    def _fetch_osrm_json_ex(
        self,
        candidate_urls: Sequence[str],
        feedback: Optional[QgsFeedback] = None,
    ) -> tuple[Optional[dict[str, object]], bool, bool]:
        """Fetch OSRM JSON returning (payload, hard_server_error, all_404)."""
        saw_404 = False
        saw_non_404 = False
        for idx, url in enumerate(candidate_urls):
            if feedback is not None and feedback.isCanceled():
                return None, True, False
            expected_kind = _infer_osrm_kind_from_url(url)
            expected_route_legs: Optional[int] = None
            if expected_kind == "route":
                coord_tail = urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]
                if ";" in coord_tail:
                    expected_route_legs = coord_tail.count(";")

            ckey = self._cache_key(url)
            with self._cache_lock:
                cached = self._disk_cache.get(ckey)
                if cached is not None:
                    if _is_valid_osrm_payload(
                        cached,
                        expected_kind=expected_kind,
                        expected_route_legs=expected_route_legs,
                    ):
                        return cached, False, False
                    self._disk_cache.pop(ckey, None)
                    self._save_disk_cache_locked()
                if url in self._session_failures:
                    saw_non_404 = True
                    continue

            if not self.rate_limiter.acquire(feedback=feedback):
                return None, True, False

            status, body, err_msg = _qgis_http_get(url, feedback=feedback)
            if status == 200 and body:
                saw_non_404 = True
                try:
                    parsed = _loads_strict_json(body.decode("utf-8", errors="replace"))
                except (ValueError, RecursionError):
                    parsed = None
                if isinstance(parsed, dict) and _is_valid_osrm_payload(
                    parsed,
                    expected_kind=expected_kind,
                    expected_route_legs=expected_route_legs,
                ):
                    with self._cache_lock:
                        self._disk_cache[ckey] = parsed
                        self._save_disk_cache_locked()
                    return parsed, False, False
                self._session_failures.add(url)
                if isinstance(parsed, dict) and str(parsed.get("code", "")) in {"NoMatch", "NoRoute"}:
                    return None, False, False
                QgsMessageLog.logMessage(
                    f"Rejected malformed OSRM payload from {url}",
                    "EnvironmentalDataInterpolator",
                    Qgis.MessageLevel.Warning,
                )
                return None, False, False
            if status == 404:
                saw_404 = True
                self._session_failures.add(url)
                if idx + 1 < len(candidate_urls):
                    continue
                return None, False, (saw_404 and not saw_non_404)
            if status == 400:
                saw_non_404 = True
                self._session_failures.add(url)
                if idx + 1 < len(candidate_urls):
                    continue
                return None, False, False

            self._session_failures.add(url)
            QgsMessageLog.logMessage(
                f"OSRM HTTP failure (status={status}, err={err_msg})",
                "EnvironmentalDataInterpolator",
                Qgis.MessageLevel.Warning,
            )
            return None, True, False
        return None, False, False

    def _fetch_osrm_json(
        self,
        candidate_urls: Sequence[str],
        feedback: Optional[QgsFeedback] = None,
    ) -> Optional[dict[str, object]]:
        payload, _, _ = self._fetch_osrm_json_ex(candidate_urls, feedback=feedback)
        return payload

    def _build_match_urls(self, chunk: Sequence[PositionRecord], mode: str) -> list[str]:
        coords_str = ";".join(f"{p.longitude:.6f},{p.latitude:.6f}" for p in chunk)
        rads_str = ";".join(
            f"{min(self.max_snap_distance_m, max(15.0, 2.5 * float(p.accuracy_m))):.1f}"
            for p in chunk
        )
        ts_ints: list[int] = []
        for p in chunk:
            cand_t = int(round(float(p.timestamp)))
            if ts_ints and cand_t <= ts_ints[-1]:
                cand_t = ts_ints[-1] + 1
            ts_ints.append(cand_t)
        ts_str = ";".join(str(t) for t in ts_ints)
        query = (
            "overview=full&geometries=geojson&annotations=duration,distance"
            f"&radiuses={rads_str}&timestamps={ts_str}&gaps=ignore"
        )

        if self.is_fossgis_de:
            prefix = {"walking": "routed-foot", "cycling": "routed-bike"}.get(mode, "routed-car")
            return [f"{self.server_root}/{prefix}/match/v1/driving/{coords_str}?{query}"]

        primary_prof = {"walking": "foot", "cycling": "bike"}.get(mode, "driving")
        alt_prof = {"walking": "walking", "cycling": "cycling"}.get(mode, "driving")
        urls = [f"{self.server_root}/match/v1/{primary_prof}/{coords_str}?{query}"]
        if alt_prof != primary_prof:
            urls.append(f"{self.server_root}/match/v1/{alt_prof}/{coords_str}?{query}")
        return urls

    def _build_route_urls(self, p_a: PositionRecord, p_b: PositionRecord, mode: str) -> list[str]:
        coords_str = f"{p_a.longitude:.6f},{p_a.latitude:.6f};{p_b.longitude:.6f},{p_b.latitude:.6f}"
        query = "overview=full&geometries=geojson&annotations=duration,distance"
        if self.is_fossgis_de:
            prefix = {"walking": "routed-foot", "cycling": "routed-bike"}.get(mode, "routed-car")
            return [f"{self.server_root}/{prefix}/route/v1/driving/{coords_str}?{query}"]

        primary_prof = {"walking": "walking", "cycling": "cycling"}.get(mode, "driving")
        alt_prof = {"walking": "foot", "cycling": "bike"}.get(mode, "driving")
        urls = [f"{self.server_root}/route/v1/{primary_prof}/{coords_str}?{query}"]
        if alt_prof != primary_prof:
            urls.append(f"{self.server_root}/route/v1/{alt_prof}/{coords_str}?{query}")
        return urls

    def match_runs(
        self,
        runs: Sequence[TransitRunInput],
        feedback: Optional[QgsFeedback] = None,
    ) -> dict[int, list[Optional[ParameterizedRoute]]]:
        """Match transit runs against OSRM /match/v1/ with /route/v1/ 2-anchor fallback."""
        results: dict[int, list[Optional[ParameterizedRoute]]] = {
            r.run_id: [None] * max(0, len(r.positions) - 1) for r in runs
        }
        if not self.is_ready or not runs:
            return results

        for run in runs:
            if feedback is not None and feedback.isCanceled():
                return results
            if len(run.positions) < 2 or run.movement_mode == "rapid_transit":
                continue

            legs = self._match_single_run(run, feedback=feedback)
            results[run.run_id] = legs
        return results

    def _match_single_run(
        self,
        run: TransitRunInput,
        feedback: Optional[QgsFeedback],
    ) -> list[Optional[ParameterizedRoute]]:
        n_pos = len(run.positions)
        legs: list[Optional[ParameterizedRoute]] = [None] * (n_pos - 1)
        mode = run.movement_mode if run.movement_mode in {"walking", "cycling", "driving"} else "walking"
        v_max = {"walking": 4.5, "cycling": 15.0, "driving": 55.0}[mode]

        chunk_size = 80
        max_fallback_queries = 20
        fallback_queries_used = 0
        route_endpoint_missing = False
        start = 0
        while start < n_pos - 1:
            if feedback is not None and feedback.isCanceled():
                return legs
            end = min(n_pos, start + chunk_size)
            chunk = run.positions[start:end]
            chunk_en = run.metric_coords[start:end]

            payload, hard_err, _ = self._fetch_osrm_json_ex(
                self._build_match_urls(chunk, mode),
                feedback=feedback,
            )
            if payload is not None:
                self._extract_matched_legs(
                    payload=payload,
                    chunk=chunk,
                    chunk_en=chunk_en,
                    offset=start,
                    total_n=n_pos,
                    run=run,
                    v_max=v_max,
                    out_legs=legs,
                )

            if hard_err:
                return legs

            if len(chunk) >= 2 and not route_endpoint_missing:
                for leg_i in range(len(chunk) - 1):
                    if legs[start + leg_i] is not None:
                        continue
                    if fallback_queries_used >= max_fallback_queries:
                        break
                    if feedback is not None and feedback.isCanceled():
                        return legs
                    fallback_queries_used += 1
                    route_payload, route_hard_err, route_all_404 = self._fetch_osrm_json_ex(
                        self._build_route_urls(chunk[leg_i], chunk[leg_i + 1], mode),
                        feedback=feedback,
                    )
                    if route_hard_err:
                        return legs
                    if route_all_404:
                        route_endpoint_missing = True
                        break
                    if route_payload is not None:
                        legs[start + leg_i] = self._parse_route_fallback_leg(
                            payload=route_payload,
                            p_a=chunk[leg_i],
                            p_b=chunk[leg_i + 1],
                            en_a=chunk_en[leg_i],
                            en_b=chunk_en[leg_i + 1],
                            mode=mode,
                            v_max=v_max,
                            ease_in=(run.ease_in and (start + leg_i) == 0),
                            ease_out=(run.ease_out and (start + leg_i + 1) == n_pos - 1),
                        )

            if end >= n_pos:
                break
            start = end - 1

        return legs

    def _extract_matched_legs(
        self,
        payload: dict[str, object],
        chunk: Sequence[PositionRecord],
        chunk_en: np.ndarray,
        offset: int,
        total_n: int,
        run: TransitRunInput,
        v_max: float,
        out_legs: list[Optional[ParameterizedRoute]],
    ) -> None:
        try:
            tracepoints = payload.get("tracepoints")
            matchings = payload.get("matchings")
            if not isinstance(tracepoints, list) or not isinstance(matchings, list):
                return

            matching_vertex_slices: list[tuple[np.ndarray, list[LonLat], list[int]]] = []
            for m_obj in matchings:
                if not isinstance(m_obj, dict):
                    matching_vertex_slices.append((np.zeros((0, 2)), [], []))
                    continue
                geom_obj = m_obj.get("geometry")
                if not _is_valid_osrm_linestring_geom(geom_obj):
                    matching_vertex_slices.append((np.zeros((0, 2)), [], []))
                    continue
                coords_raw = geom_obj.get("coordinates")  # type: ignore[union-attr]
                lons = [float(c[0]) for c in coords_raw]  # type: ignore[index,union-attr]
                lats = [float(c[1]) for c in coords_raw]  # type: ignore[index,union-attr]
                en_all = self.projector.to_metric_many(lats, lons)
                wgs_all = [LonLat(lon=lons[i], lat=lats[i]) for i in range(len(lons))]

                m_legs = m_obj.get("legs")
                offsets: list[int] = []
                if isinstance(m_legs, list) and len(m_legs) >= 1:
                    cand_offsets = [0]
                    all_legs_have_ann = True
                    for lg in m_legs:
                        ann = lg.get("annotation") if isinstance(lg, dict) else None
                        durs = ann.get("duration") if isinstance(ann, dict) else None
                        if (
                            isinstance(durs, list)
                            and len(durs) >= 1
                            and all(_is_finite_nonneg_number(x) for x in durs)
                        ):
                            cand_offsets.append(cand_offsets[-1] + len(durs))
                        else:
                            all_legs_have_ann = False
                            break
                    if (
                        all_legs_have_ann
                        and len(cand_offsets) == len(m_legs) + 1
                        and cand_offsets[-1] == len(en_all) - 1
                    ):
                        offsets = cand_offsets
                matching_vertex_slices.append((en_all, wgs_all, offsets))

            for k in range(1, min(len(chunk), len(tracepoints))):
                tp_prev = tracepoints[k - 1]
                tp_curr = tracepoints[k]
                if not isinstance(tp_prev, dict) or not isinstance(tp_curr, dict):
                    continue
                m_idx = tp_prev.get("matchings_index")
                if m_idx is None or m_idx != tp_curr.get("matchings_index"):
                    continue
                wp_prev = tp_prev.get("waypoint_index")
                wp_curr = tp_curr.get("waypoint_index")
                if (
                    isinstance(wp_prev, bool)
                    or isinstance(wp_curr, bool)
                    or not isinstance(wp_prev, int)
                    or not isinstance(wp_curr, int)
                    or wp_curr != wp_prev + 1
                ):
                    continue
                if isinstance(m_idx, bool) or not isinstance(m_idx, int) or m_idx < 0 or m_idx >= len(matchings):
                    continue

                m_obj = matchings[m_idx]
                if not isinstance(m_obj, dict):
                    continue
                m_legs = m_obj.get("legs")
                if not isinstance(m_legs, list) or wp_prev < 0 or wp_prev >= len(m_legs):
                    continue
                leg_obj = m_legs[wp_prev]
                if not isinstance(leg_obj, dict):
                    continue

                en_all, wgs_all, offsets = matching_vertex_slices[m_idx]
                if len(en_all) < 2:
                    continue

                route = self._build_osrm_leg_route(
                    leg_obj=leg_obj,
                    en_all=en_all,
                    wgs_all=wgs_all,
                    offsets=offsets,
                    num_legs=len(m_legs),
                    wp_idx=wp_prev,
                    tp_prev=tp_prev,
                    tp_curr=tp_curr,
                    p_a=chunk[k - 1],
                    p_b=chunk[k],
                    en_a=chunk_en[k - 1],
                    en_b=chunk_en[k],
                    mode=run.movement_mode,
                    v_max=v_max,
                    ease_in=(run.ease_in and (offset + k - 1) == 0),
                    ease_out=(run.ease_out and (offset + k) == total_n - 1),
                )
                if route is not None:
                    out_legs[offset + k - 1] = route
        except (TypeError, ValueError, IndexError, KeyError, QgsCsException) as exc:
            QgsMessageLog.logMessage(
                f"Ignoring malformed OSRM match payload ({exc})",
                "EnvironmentalDataInterpolator",
                Qgis.MessageLevel.Warning,
            )

    def _build_osrm_leg_route(
        self,
        leg_obj: dict[str, object],
        en_all: np.ndarray,
        wgs_all: list[LonLat],
        offsets: list[int],
        num_legs: int,
        wp_idx: int,
        tp_prev: dict[str, object],
        tp_curr: dict[str, object],
        p_a: PositionRecord,
        p_b: PositionRecord,
        en_a: np.ndarray,
        en_b: np.ndarray,
        mode: str,
        v_max: float,
        ease_in: bool,
        ease_out: bool,
    ) -> Optional[ParameterizedRoute]:
        try:
            ann = leg_obj.get("annotation")
            ann_dur = ann.get("duration") if isinstance(ann, dict) else None
            ann_dist = ann.get("distance") if isinstance(ann, dict) else None

            if (
                len(offsets) == num_legs + 1
                and 0 <= wp_idx < num_legs
                and offsets[-1] == len(en_all) - 1
                and isinstance(ann_dur, list)
                and len(ann_dur) >= 1
                and (offsets[wp_idx + 1] - offsets[wp_idx]) == len(ann_dur)
                and all(_is_finite_nonneg_number(x) for x in ann_dur)
            ):
                v0 = offsets[wp_idx]
                v1 = offsets[wp_idx + 1]
                leg_en = en_all[v0:v1 + 1]
                leg_wgs = wgs_all[v0:v1 + 1]
                durs = np.asarray([float(x) for x in ann_dur], dtype=np.float64)
                if (
                    isinstance(ann_dist, list)
                    and len(ann_dist) == len(ann_dur)
                    and all(_is_finite_nonneg_number(x) for x in ann_dist)
                ):
                    dists = np.asarray([float(x) for x in ann_dist], dtype=np.float64)
                else:
                    dists = np.hypot(np.diff(leg_en[:, 0]), np.diff(leg_en[:, 1]))
            else:
                loc_a = tp_prev.get("location")
                loc_b = tp_curr.get("location")
                if _is_valid_osrm_coord_pair(loc_a) and _is_valid_osrm_coord_pair(loc_b):
                    ea, na = self.projector.to_metric(float(loc_a[1]), float(loc_a[0]))  # type: ignore[index]
                    eb, nb = self.projector.to_metric(float(loc_b[1]), float(loc_b[0]))  # type: ignore[index]
                else:
                    ea, na = float(en_a[0]), float(en_a[1])
                    eb, nb = float(en_b[0]), float(en_b[1])

                d_to_a = np.hypot(en_all[:, 0] - ea, en_all[:, 1] - na)
                i0 = int(np.argmin(d_to_a))
                d_to_b = np.hypot(en_all[i0:, 0] - eb, en_all[i0:, 1] - nb)
                i1 = i0 + int(np.argmin(d_to_b))
                if i1 <= i0:
                    i1 = min(len(en_all) - 1, i0 + 1)
                leg_en = en_all[i0:i1 + 1]
                leg_wgs = wgs_all[i0:i1 + 1]
                dists = np.hypot(np.diff(leg_en[:, 0]), np.diff(leg_en[:, 1]))
                raw_dur = leg_obj.get("duration", 0.0)
                nom_dur = float(raw_dur) if _is_finite_nonneg_number(raw_dur) else 0.0  # type: ignore[arg-type]
                tot_d = float(np.sum(dists))
                if nom_dur > 0.0 and tot_d > 1e-6:
                    durs = dists * (nom_dur / tot_d)
                else:
                    durs = dists.copy()

            if len(leg_en) < 2:
                return None

            dt_k = max(1e-6, float(p_b.timestamp - p_a.timestamp))
            d_euclid = float(np.hypot(*(en_b - en_a)))
            leg_dist = float(np.sum(dists))
            if leg_dist > v_max * dt_k + 25.0:
                return None
            if leg_dist > max(3.5 * d_euclid + 100.0, d_euclid + 800.0):
                return None

            snap_a = float(np.hypot(*(leg_en[0] - en_a)))
            snap_b = float(np.hypot(*(leg_en[-1] - en_b)))
            if snap_a > self.max_snap_distance_m or snap_b > self.max_snap_distance_m:
                return None

            return ParameterizedRoute(
                metric_vertices=leg_en,
                wgs84_vertices=leg_wgs,
                edge_distances_m=dists,
                edge_durations_s=durs,
                start_timestamp=float(p_a.timestamp),
                end_timestamp=float(p_b.timestamp),
                location_method="hmm_osrm_network",
                movement_mode=mode,
                projector=self.projector,
                ease_in=ease_in,
                ease_out=ease_out,
                snap_error_start_m=snap_a,
                snap_error_end_m=snap_b,
            )
        except (TypeError, ValueError, IndexError, KeyError, QgsCsException) as exc:
            QgsMessageLog.logMessage(
                f"Ignoring malformed OSRM leg ({exc})",
                "EnvironmentalDataInterpolator",
                Qgis.MessageLevel.Warning,
            )
            return None

    def _parse_route_fallback_leg(
        self,
        payload: dict[str, object],
        p_a: PositionRecord,
        p_b: PositionRecord,
        en_a: np.ndarray,
        en_b: np.ndarray,
        mode: str,
        v_max: float,
        ease_in: bool,
        ease_out: bool,
    ) -> Optional[ParameterizedRoute]:
        try:
            routes = payload.get("routes")
            if not isinstance(routes, list) or not routes or not isinstance(routes[0], dict):
                return None
            r0 = routes[0]
            geom_obj = r0.get("geometry")
            if not _is_valid_osrm_linestring_geom(geom_obj):
                return None
            coords_raw = geom_obj.get("coordinates")  # type: ignore[union-attr]

            lons = [float(c[0]) for c in coords_raw]  # type: ignore[index,union-attr]
            lats = [float(c[1]) for c in coords_raw]  # type: ignore[index,union-attr]
            leg_en = self.projector.to_metric_many(lats, lons)
            leg_wgs = [LonLat(lon=lons[i], lat=lats[i]) for i in range(len(lons))]

            snap_a = float(np.hypot(*(leg_en[0] - en_a)))
            snap_b = float(np.hypot(*(leg_en[-1] - en_b)))
            if snap_a > self.max_snap_distance_m or snap_b > self.max_snap_distance_m:
                return None

            r_legs = r0.get("legs")
            if not isinstance(r_legs, list) or len(r_legs) != 1 or not isinstance(r_legs[0], dict):
                return None
            leg_obj = r_legs[0]
            ann = leg_obj.get("annotation")
            ann_dur = ann.get("duration") if isinstance(ann, dict) else None
            ann_dist = ann.get("distance") if isinstance(ann, dict) else None

            n_edges = len(leg_en) - 1
            if (
                isinstance(ann_dist, list)
                and len(ann_dist) == n_edges
                and all(_is_finite_nonneg_number(x) for x in ann_dist)
            ):
                dists = np.asarray([float(x) for x in ann_dist], dtype=np.float64)
            else:
                dists = np.hypot(np.diff(leg_en[:, 0]), np.diff(leg_en[:, 1]))

            if (
                isinstance(ann_dur, list)
                and len(ann_dur) == n_edges
                and all(_is_finite_nonneg_number(x) for x in ann_dur)
            ):
                durs = np.asarray([float(x) for x in ann_dur], dtype=np.float64)
            else:
                raw_dur = r0.get("duration", 0.0)
                nom_dur = float(raw_dur) if _is_finite_nonneg_number(raw_dur) else 0.0  # type: ignore[arg-type]
                tot_d = float(np.sum(dists))
                durs = (dists * (nom_dur / tot_d)) if (nom_dur > 0.0 and tot_d > 1e-6) else dists.copy()

            dt_k = max(1e-6, float(p_b.timestamp - p_a.timestamp))
            d_euclid = float(np.hypot(*(en_b - en_a)))
            leg_dist = float(np.sum(dists))
            if leg_dist > v_max * dt_k + 25.0 or leg_dist > max(3.5 * d_euclid + 100.0, d_euclid + 800.0):
                return None

            return ParameterizedRoute(
                metric_vertices=leg_en,
                wgs84_vertices=leg_wgs,
                edge_distances_m=dists,
                edge_durations_s=durs,
                start_timestamp=float(p_a.timestamp),
                end_timestamp=float(p_b.timestamp),
                location_method="hmm_osrm_network",
                movement_mode=mode,
                projector=self.projector,
                ease_in=ease_in,
                ease_out=ease_out,
                snap_error_start_m=snap_a,
                snap_error_end_m=snap_b,
            )
        except (TypeError, ValueError, IndexError, KeyError, QgsCsException) as exc:
            QgsMessageLog.logMessage(
                f"Ignoring malformed OSRM route fallback ({exc})",
                "EnvironmentalDataInterpolator",
                Qgis.MessageLevel.Warning,
            )
            return None
