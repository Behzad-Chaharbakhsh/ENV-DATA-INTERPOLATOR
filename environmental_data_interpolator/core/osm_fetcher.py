# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic OpenStreetMap street-network downloader and local cache via QgsNetworkAccessManager."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Optional, Sequence
import urllib.parse

import numpy as np
from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsFeedback,
    QgsField,
    QgsGeometry,
    QgsMessageLog,
    QgsNetworkAccessManager,
    QgsPointXY,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QMetaType, QStandardPaths, QUrl, QVariant
from qgis.PyQt.QtNetwork import QNetworkReply, QNetworkRequest

from .geodesy import MetricProjector, is_valid_lon_lat
from .models import PositionRecord

DEFAULT_OVERPASS_MIRRORS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
)

_OSM_HIGHWAY_REGEX = (
    "^(primary|primary_link|secondary|secondary_link|tertiary|tertiary_link|"
    "residential|living_street|pedestrian|unclassified|service|footway|path|"
    "cycleway|steps|trunk|trunk_link)$"
)


def _make_str_field(name: str) -> QgsField:
    if Qgis.QGIS_VERSION_INT >= 33800:
        return QgsField(name, QMetaType.Type.QString)
    return QgsField(name, QVariant.String)


def default_osm_cache_dir() -> Path:
    """Return persistent OSM road cache directory outside plugin_dir and system temp folders."""
    env_override = os.environ.get("ENV_DATA_INTERPOLATOR_CACHE_DIR", "").strip()
    if env_override:
        return Path(env_override) / "osm_streets"
    q_cache = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericCacheLocation)
    base_dir = Path(q_cache) if q_cache else (Path.home() / ".cache")
    return base_dir / "env_data_interpolator" / "osm_streets"


def compute_corridor_bboxes(
    positions: Sequence[PositionRecord],
    projector: MetricProjector,
    transit_leg_indices: Optional[Sequence[int]] = None,
    pad_m: float = 380.0,
    merge_gap_m: float = 1600.0,
    max_single_span_m: float = 12000.0,
    max_boxes: int = 6,
) -> list[tuple[float, float, float, float]]:
    """Compute compact (south, west, north, east) WGS84 boxes covering movement corridors."""
    if not positions:
        return []

    lats = np.fromiter((float(p.latitude) for p in positions), dtype=np.float64, count=len(positions))
    lons = np.fromiter((float(p.longitude) for p in positions), dtype=np.float64, count=len(positions))
    en = projector.to_metric_many(lats, lons)

    raw_boxes_en: list[list[float]] = []
    if transit_leg_indices:
        for k in transit_leg_indices:
            if 0 <= k < len(en) - 1:
                e0, n0 = float(en[k, 0]), float(en[k, 1])
                e1, n1 = float(en[k + 1, 0]), float(en[k + 1, 1])
                if math.hypot(e1 - e0, n1 - n0) > max_single_span_m:
                    continue
                raw_boxes_en.append(
                    [
                        min(e0, e1) - pad_m,
                        min(n0, n1) - pad_m,
                        max(e0, e1) + pad_m,
                        max(n0, n1) + pad_m,
                    ]
                )

    if not raw_boxes_en:
        e_min, n_min = float(np.min(en[:, 0])) - pad_m, float(np.min(en[:, 1])) - pad_m
        e_max, n_max = float(np.max(en[:, 0])) + pad_m, float(np.max(en[:, 1])) + pad_m
        if (e_max - e_min) <= max_single_span_m and (n_max - n_min) <= max_single_span_m:
            raw_boxes_en.append([e_min, n_min, e_max, n_max])
        else:
            for pt_e, pt_n in en:
                raw_boxes_en.append(
                    [
                        float(pt_e) - pad_m,
                        float(pt_n) - pad_m,
                        float(pt_e) + pad_m,
                        float(pt_n) + pad_m,
                    ]
                )

    # Iteratively merge nearby or overlapping metric boxes to keep Overpass queries compact
    merged = [list(b) for b in raw_boxes_en]
    changed = True
    while changed and len(merged) > 1:
        changed = False
        next_list: list[list[float]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = list(merged[i])
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                other = merged[j]
                dx = max(0.0, max(cur[0] - other[2], other[0] - cur[2]))
                dy = max(0.0, max(cur[1] - other[3], other[1] - cur[3]))
                cand = [
                    min(cur[0], other[0]),
                    min(cur[1], other[1]),
                    max(cur[2], other[2]),
                    max(cur[3], other[3]),
                ]
                if (
                    math.hypot(dx, dy) <= merge_gap_m
                    and (cand[2] - cand[0]) <= max_single_span_m
                    and (cand[3] - cand[1]) <= max_single_span_m
                ):
                    cur = cand
                    used[j] = True
                    changed = True
            next_list.append(cur)
        merged = next_list

    # Prioritize largest active corridor boxes up to max_boxes
    merged.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    selected = merged[: max(1, int(max_boxes))]

    wgs_boxes: list[tuple[float, float, float, float]] = []
    for e_lo, n_lo, e_hi, n_hi in selected:
        corners = [
            projector.to_wgs84(e_lo, n_lo),
            projector.to_wgs84(e_lo, n_hi),
            projector.to_wgs84(e_hi, n_lo),
            projector.to_wgs84(e_hi, n_hi),
        ]
        c_lats = [c[0] for c in corners if is_valid_lon_lat(c[1], c[0])]
        c_lons = [c[1] for c in corners if is_valid_lon_lat(c[1], c[0])]
        if len(c_lats) == 4:
            south = max(-89.9, round(min(c_lats), 4))
            north = min(89.9, round(max(c_lats), 4))
            west = max(-179.99, round(min(c_lons), 4))
            east = min(179.99, round(max(c_lons), 4))
            if north > south and east > west:
                wgs_boxes.append((south, west, north, east))
    return wgs_boxes


def build_overpass_ql(bboxes: Sequence[tuple[float, float, float, float]], timeout_s: int = 20) -> str:
    """Build a compact Overpass QL union query for walkable, cyclable, and drivable ways."""
    clauses = [
        f'way["highway"~"{_OSM_HIGHWAY_REGEX}"]({s:.4f},{w:.4f},{n:.4f},{e:.4f});'
        for s, w, n, e in bboxes
    ]
    joined = "".join(clauses)
    return f"[out:json][timeout:{max(5, int(timeout_s))}];({joined});out geom;"


_UNREACHABLE_UNTIL: dict[str, float] = {}


def _qgis_overpass_get(
    endpoint_url: str,
    overpass_ql: str,
    feedback: Optional[QgsFeedback] = None,
) -> tuple[int, bytes, str]:
    """Execute Overpass query via QgsNetworkAccessManager (zero urllib.request, proxy-safe)."""
    is_loopback = endpoint_url.startswith("http://127.0.0.1") or endpoint_url.startswith(
        "http://localhost"
    )
    if not is_loopback and os.environ.get("PYTEST_CURRENT_TEST"):
        return 0, b"", "external Overpass disabled during automated pytest run"

    now_mono = time.monotonic()
    if not is_loopback and _UNREACHABLE_UNTIL.get(endpoint_url, 0.0) > now_mono:
        return 0, b"", "Overpass mirror temporarily marked offline"

    sep = "&" if "?" in endpoint_url else "?"
    full_url = f"{endpoint_url}{sep}data={urllib.parse.quote(overpass_ql, safe='')}"
    req = QNetworkRequest(QUrl(full_url))
    if hasattr(req, "setTransferTimeout"):
        req.setTransferTimeout(8000)
    ua = (
        "QGIS-EnvironmentalDataInterpolator/1.1 "
        "(+https://github.com/Behzad-Chaharbakhsh/ENV-DATA-INTERPOLATOR)"
    )
    req.setHeader(QNetworkRequest.KnownHeaders.UserAgentHeader, ua)
    nam = QgsNetworkAccessManager.instance()
    reply = (
        nam.blockingGet(req, "", True, feedback)
        if feedback is not None
        else nam.blockingGet(req, "", True)
    )
    status_attr = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
    http_status = int(status_attr) if status_attr is not None else 0
    if reply.error() != QNetworkReply.NetworkError.NoError:
        if not is_loopback and http_status == 0:
            _UNREACHABLE_UNTIL[endpoint_url] = time.monotonic() + 120.0
        return http_status, b"", str(reply.errorString())
    return (http_status or 200), bytes(reply.content()), ""


def parse_overpass_ways_payload(raw_bytes: bytes) -> list[dict[str, object]]:
    """Extract clean OSM road way dictionaries from an Overpass JSON response."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []
    elements = payload.get("elements")
    if not isinstance(elements, list):
        return []

    ways: list[dict[str, object]] = []
    seen_ids: set[int] = set()
    for elem in elements:
        if not isinstance(elem, dict) or elem.get("type") != "way":
            continue
        way_id = int(elem.get("id", 0) or 0)
        if way_id in seen_ids:
            continue
        geom = elem.get("geometry")
        if not isinstance(geom, list) or len(geom) < 2:
            continue
        coords: list[list[float]] = []
        for pt in geom:
            if not isinstance(pt, dict):
                continue
            lat = pt.get("lat")
            lon = pt.get("lon")
            if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                if is_valid_lon_lat(float(lon), float(lat)):
                    coords.append([round(float(lon), 7), round(float(lat), 7)])
        if len(coords) < 2:
            continue
        tags = elem.get("tags") if isinstance(elem.get("tags"), dict) else {}
        seen_ids.add(way_id)
        ways.append(
            {
                "osm_id": str(way_id),
                "highway": str(tags.get("highway", "residential") or "residential"),
                "oneway": str(tags.get("oneway", "") or ""),
                "oneway:bicycle": str(tags.get("oneway:bicycle", "") or ""),
                "junction": str(tags.get("junction", "") or ""),
                "maxspeed": str(tags.get("maxspeed", "") or ""),
                "name": str(tags.get("name", "") or ""),
                "coords": coords,
            }
        )
    return ways


def build_road_layer_from_ways(
    ways: Sequence[dict[str, object]],
    layer_name: str = "OpenStreetMap Street Network (Auto)",
) -> Optional[QgsVectorLayer]:
    """Construct an in-memory EPSG:4326 LineString QgsVectorLayer compatible with LocalNetworkMatcher."""
    if not ways:
        return None
    vl = QgsVectorLayer("LineString?crs=EPSG:4326", layer_name, "memory")
    vl.setCrs(QgsCoordinateReferenceSystem.fromEpsgId(4326))
    dp = vl.dataProvider()
    if dp is None:
        return None

    field_names = ("osm_id", "highway", "oneway", "oneway:bicycle", "junction", "maxspeed", "name")
    dp.addAttributes([_make_str_field(fn) for fn in field_names])
    vl.updateFields()

    feats: list[QgsFeature] = []
    fields = vl.fields()
    for w_obj in ways:
        coords = w_obj.get("coords")
        if not isinstance(coords, list) or len(coords) < 2:
            continue
        pts = [
            QgsPointXY(float(c[0]), float(c[1]))
            for c in coords
            if isinstance(c, (list, tuple)) and len(c) >= 2
        ]
        if len(pts) < 2:
            continue
        feat = QgsFeature(fields)
        feat.setGeometry(QgsGeometry.fromPolylineXY(pts))
        feat.setAttributes([str(w_obj.get(fn, "") or "") for fn in field_names])
        feats.append(feat)

    if not feats:
        return None
    dp.addFeatures(feats)
    vl.updateExtents()
    return vl


class OverpassStreetFetcher:
    """Automatic, cache-backed OpenStreetMap street network fetcher for urban map-matching."""

    @staticmethod
    def _cache_file_for_bboxes(
        bboxes: Sequence[tuple[float, float, float, float]],
        cache_dir: Optional[Path] = None,
    ) -> Path:
        quantized = [tuple(round(float(v), 3) for v in box) for box in sorted(bboxes)]
        digest = hashlib.sha256(json.dumps(quantized).encode("utf-8")).hexdigest()[:20]
        root = cache_dir if cache_dir is not None else default_osm_cache_dir()
        return root / f"osm_ways_{digest}.json"

    @classmethod
    def fetch_road_layer(
        cls,
        positions: Sequence[PositionRecord],
        projector: MetricProjector,
        transit_leg_indices: Optional[Sequence[int]] = None,
        overpass_url: str = "",
        cache_dir: Optional[Path] = None,
        feedback: Optional[QgsFeedback] = None,
    ) -> tuple[Optional[QgsVectorLayer], str]:
        """Fetch or load cached OpenStreetMap street graph for the trajectory's corridors."""
        bboxes = compute_corridor_bboxes(
            positions=positions,
            projector=projector,
            transit_leg_indices=transit_leg_indices,
        )
        if not bboxes:
            return None, "No bounded street corridors identified for OpenStreetMap download."

        cache_file = cls._cache_file_for_bboxes(bboxes, cache_dir=cache_dir)
        if cache_file.is_file():
            try:
                cached_ways = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached_ways, list) and cached_ways:
                    lyr = build_road_layer_from_ways(cached_ways)
                    if lyr is not None and lyr.featureCount() > 0:
                        return (
                            lyr,
                            f"Loaded cached OpenStreetMap street network ({lyr.featureCount()} ways).",
                        )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                QgsMessageLog.logMessage(
                    f"Ignoring unreadable OSM street cache {cache_file.name}: {exc}",
                    "EnvironmentalDataInterpolator",
                    Qgis.MessageLevel.Warning,
                )

        endpoints: list[str] = []
        primary = str(overpass_url or "").strip()
        if primary:
            endpoints.append(primary)
        for mirror in DEFAULT_OVERPASS_MIRRORS:
            if mirror not in endpoints and (not primary or primary in DEFAULT_OVERPASS_MIRRORS):
                endpoints.append(mirror)

        query_ql = build_overpass_ql(bboxes)
        last_err = "no Overpass endpoint configured"
        for ep in endpoints:
            if feedback is not None and feedback.isCanceled():
                return None, "OpenStreetMap download canceled."
            is_allowed_ep = (
                ep.startswith("https://")
                or ep.startswith("http://127.0.0.1")
                or ep.startswith("http://localhost")
            )
            if not is_allowed_ep:
                last_err = f"Rejected insecure Overpass URL: {ep}"
                continue
            status, body, err_txt = _qgis_overpass_get(ep, query_ql, feedback=feedback)
            if status == 200 and body:
                ways = parse_overpass_ways_payload(body)
                if ways:
                    try:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(json.dumps(ways), encoding="utf-8")
                    except OSError as exc:
                        QgsMessageLog.logMessage(
                            f"Could not write OSM street cache {cache_file.name}: {exc}",
                            "EnvironmentalDataInterpolator",
                            Qgis.MessageLevel.Warning,
                        )
                    lyr = build_road_layer_from_ways(ways)
                    if lyr is not None and lyr.featureCount() > 0:
                        msg = (
                            f"Downloaded OpenStreetMap street network "
                            f"({lyr.featureCount()} street ways across {len(bboxes)} corridor(s))."
                        )
                        return lyr, msg
                last_err = "Overpass returned 0 street ways in corridor bounds"
            else:
                last_err = err_txt or f"HTTP {status}"

        return None, f"Auto OpenStreetMap download unavailable ({last_err}); used kinematic fallback."
