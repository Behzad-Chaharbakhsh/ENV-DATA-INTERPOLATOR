"""Closed-form WGS84/UTM urban trajectory oracles, road networks, and CSV/KML/GPX/model builders."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple, Optional, Sequence
from xml.sax.saxutils import escape as xml_escape

import numpy as np

from e2e_tests.conftest import ensure_qgis_app, load_public_api

DEFAULT_ORIGIN_LON = 7.657120
DEFAULT_ORIGIN_LAT = 45.066250
DEFAULT_UTM_EPSG = 32632


class GroundTruthPoint(NamedTuple):
    timestamp: float
    datetime_utc: str
    lon: float
    lat: float
    east_m: float
    north_m: float
    speed_mps: float
    azimuth_deg: float
    altitude_m: float = 245.0
    regime_expected: str = "transit_interpolated"


@dataclass
class SyntheticCampaign:
    truth_1hz: dict[int, GroundTruthPoint]
    sparse_fixes: list[GroundTruthPoint]
    measure_epochs: list[float]
    origin_lon: float = DEFAULT_ORIGIN_LON
    origin_lat: float = DEFAULT_ORIGIN_LAT
    utm_epsg: int = DEFAULT_UTM_EPSG


def epoch_to_utc_str(ts: float, iso_t: bool = False) -> str:
    dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
    if iso_t:
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return dt.strftime("%Y-%m-%d %H:%M:%S")


_DA_CACHE: Any = None


def _get_wgs84_da() -> Any:
    global _DA_CACHE
    ensure_qgis_app()
    if _DA_CACHE is None:
        from qgis.core import (
            QgsCoordinateReferenceSystem,
            QgsCoordinateTransformContext,
            QgsDistanceArea,
        )

        da = QgsDistanceArea()
        da.setSourceCrs(
            QgsCoordinateReferenceSystem.fromEpsgId(4326),
            QgsCoordinateTransformContext(),
        )
        da.setEllipsoid("WGS84")
        _DA_CACHE = da
    return _DA_CACHE


def geodesic_distance_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Exact WGS84 ellipsoidal distance in meters via QgsDistanceArea."""
    da = _get_wgs84_da()
    from qgis.core import QgsPointXY

    return float(da.measureLine(QgsPointXY(float(lon1), float(lat1)), QgsPointXY(float(lon2), float(lat2))))


def geodesic_project(
    lon: float, lat: float, distance_m: float, azimuth_deg: float
) -> tuple[float, float]:
    """Project (lon, lat) along clockwise-from-North azimuth_deg by distance_m on WGS84 ellipsoid."""
    da = _get_wgs84_da()
    from qgis.core import QgsPointXY

    pt = da.computeSpheroidProject(
        QgsPointXY(float(lon), float(lat)),
        float(distance_m),
        math.radians(float(azimuth_deg)),
    )
    return float(pt.x()), float(pt.y())


def enu_to_wgs84(
    east_m: float,
    north_m: float,
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> tuple[float, float]:
    """Convert metric (east_m, north_m) offsets from origin into WGS84 (lon, lat)."""
    ensure_qgis_app()
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsCoordinateTransform,
        QgsPointXY,
        QgsProject,
    )

    crs_wgs = QgsCoordinateReferenceSystem.fromEpsgId(4326)
    crs_utm = QgsCoordinateReferenceSystem.fromEpsgId(int(utm_epsg))
    ctx = QgsProject.instance().transformContext()
    fwd = QgsCoordinateTransform(crs_wgs, crs_utm, ctx)
    inv = QgsCoordinateTransform(crs_utm, crs_wgs, ctx)
    origin_xy = fwd.transform(QgsPointXY(float(origin_lon), float(origin_lat)))
    target_xy = QgsPointXY(origin_xy.x() + float(east_m), origin_xy.y() + float(north_m))
    wgs_pt = inv.transform(target_xy)
    return float(wgs_pt.x()), float(wgs_pt.y())


def wgs84_to_enu(
    lon: float,
    lat: float,
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) into metric (east_m, north_m) relative to origin."""
    ensure_qgis_app()
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsCoordinateTransform,
        QgsPointXY,
        QgsProject,
    )

    crs_wgs = QgsCoordinateReferenceSystem.fromEpsgId(4326)
    crs_utm = QgsCoordinateReferenceSystem.fromEpsgId(int(utm_epsg))
    fwd = QgsCoordinateTransform(crs_wgs, crs_utm, QgsProject.instance().transformContext())
    origin_xy = fwd.transform(QgsPointXY(float(origin_lon), float(origin_lat)))
    pt_xy = fwd.transform(QgsPointXY(float(lon), float(lat)))
    return float(pt_xy.x() - origin_xy.x()), float(pt_xy.y() - origin_xy.y())


def min_distance_to_layer_m(
    lon: float, lat: float, road_layer: Any, utm_epsg: int = DEFAULT_UTM_EPSG
) -> float:
    """Compute exact metric distance (m) from WGS84 (lon, lat) to nearest feature in road_layer."""
    ensure_qgis_app()
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsCoordinateTransform,
        QgsGeometry,
        QgsPointXY,
        QgsProject,
    )

    ctx = QgsProject.instance().transformContext()
    crs_utm = QgsCoordinateReferenceSystem.fromEpsgId(int(utm_epsg))
    crs_wgs = QgsCoordinateReferenceSystem.fromEpsgId(4326)
    pt_utm = QgsCoordinateTransform(crs_wgs, crs_utm, ctx).transform(
        QgsPointXY(float(lon), float(lat))
    )
    pt_geom = QgsGeometry.fromPointXY(pt_utm)
    layer_xform = QgsCoordinateTransform(road_layer.crs(), crs_utm, ctx)

    best = float("inf")
    for feat in road_layer.getFeatures():
        g = QgsGeometry(feat.geometry())
        if g.isEmpty():
            continue
        g.transform(layer_xform)
        d = float(g.distance(pt_geom))
        if d < best:
            best = d
    return best


# ---------------------------------------------------------------------------
# Analytical Trajectory Builders
# ---------------------------------------------------------------------------
def build_collinear_walk(
    t0: float = 1771518000.0,
    duration_s: int = 300,
    speed_mps: float = 1.5,
    azimuth_deg: float = 90.0,
    fix_step_s: int = 60,
    measure_step_s: int = 10,
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> SyntheticCampaign:
    """Constant-velocity geodesic walk along azimuth_deg."""
    truth: dict[int, GroundTruthPoint] = {}
    az_norm = float(azimuth_deg) % 360.0
    az_rad = math.radians(az_norm)
    for dt_s in range(0, duration_s + 1):
        ts = float(t0 + dt_s)
        dist = float(speed_mps * dt_s)
        lon, lat = geodesic_project(origin_lon, origin_lat, dist, az_norm)
        east_m = dist * math.sin(az_rad)
        north_m = dist * math.cos(az_rad)
        truth[int(round(ts))] = GroundTruthPoint(
            timestamp=ts,
            datetime_utc=epoch_to_utc_str(ts),
            lon=lon,
            lat=lat,
            east_m=east_m,
            north_m=north_m,
            speed_mps=float(speed_mps),
            azimuth_deg=az_norm,
        )
    sparse = [truth[int(round(t0 + s))] for s in range(0, duration_s + 1, fix_step_s)]
    measures = [float(t0 + s) for s in range(0, duration_s + 1, measure_step_s)]
    return SyntheticCampaign(
        truth_1hz=truth,
        sparse_fixes=sparse,
        measure_epochs=measures,
        origin_lon=origin_lon,
        origin_lat=origin_lat,
        utm_epsg=utm_epsg,
    )


def build_orthogonal_corner_turn(
    t0: float = 1771518000.0,
    leg_seconds: int = 120,
    speed_mps: float = 2.0,
    turn_deg: float = 90.0,
    fix_step_s: int = 30,
    measure_step_s: int = 5,
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> SyntheticCampaign:
    """Leg 1 due East (azimuth 90°), turning left by turn_deg at t0 + leg_seconds (90° -> due North)."""
    total_s = 2 * leg_seconds
    corner_east = float(speed_mps * leg_seconds)
    # Left turn of 90° from East (90°) -> North (0°); 180° hairpin from East -> West (270°)
    az2 = (90.0 - float(turn_deg)) % 360.0
    az2_rad = math.radians(az2)

    truth: dict[int, GroundTruthPoint] = {}
    for dt_s in range(0, total_s + 1):
        ts = float(t0 + dt_s)
        if dt_s <= leg_seconds:
            east_m = float(speed_mps * dt_s)
            north_m = 0.0
            az = 90.0
        else:
            s2 = float(dt_s - leg_seconds)
            east_m = corner_east + float(speed_mps * s2) * math.sin(az2_rad)
            north_m = float(speed_mps * s2) * math.cos(az2_rad)
            az = az2
        lon, lat = enu_to_wgs84(east_m, north_m, origin_lon, origin_lat, utm_epsg)
        truth[int(round(ts))] = GroundTruthPoint(
            timestamp=ts,
            datetime_utc=epoch_to_utc_str(ts),
            lon=lon,
            lat=lat,
            east_m=east_m,
            north_m=north_m,
            speed_mps=float(speed_mps),
            azimuth_deg=az,
        )
    sparse = [truth[int(round(t0 + s))] for s in range(0, total_s + 1, fix_step_s)]
    measures = [float(t0 + s) for s in range(0, total_s + 1, measure_step_s)]
    return SyntheticCampaign(
        truth_1hz=truth,
        sparse_fixes=sparse,
        measure_epochs=measures,
        origin_lon=origin_lon,
        origin_lat=origin_lat,
        utm_epsg=utm_epsg,
    )


def build_curved_arterial(
    t0: float = 1771518000.0,
    duration_s: int = 180,
    radius_m: float = 400.0,
    speed_mps: float = 8.0,
    fix_step_s: int = 30,
    measure_step_s: int = 5,
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> SyntheticCampaign:
    """Smooth circular arterial drive E(t)=R*sin(w*t), N(t)=R*(1-cos(w*t))."""
    omega = float(speed_mps) / float(radius_m)
    truth: dict[int, GroundTruthPoint] = {}
    for dt_s in range(0, duration_s + 1):
        ts = float(t0 + dt_s)
        theta = omega * dt_s
        east_m = float(radius_m) * math.sin(theta)
        north_m = float(radius_m) * (1.0 - math.cos(theta))
        vx = float(speed_mps) * math.cos(theta)
        vy = float(speed_mps) * math.sin(theta)
        az = math.degrees(math.atan2(vx, vy)) % 360.0
        lon, lat = enu_to_wgs84(east_m, north_m, origin_lon, origin_lat, utm_epsg)
        truth[int(round(ts))] = GroundTruthPoint(
            timestamp=ts,
            datetime_utc=epoch_to_utc_str(ts),
            lon=lon,
            lat=lat,
            east_m=east_m,
            north_m=north_m,
            speed_mps=float(speed_mps),
            azimuth_deg=az,
        )
    sparse = [truth[int(round(t0 + s))] for s in range(0, duration_s + 1, fix_step_s)]
    measures = [float(t0 + s) for s in range(0, duration_s + 1, measure_step_s)]
    return SyntheticCampaign(
        truth_1hz=truth,
        sparse_fixes=sparse,
        measure_epochs=measures,
        origin_lon=origin_lon,
        origin_lat=origin_lat,
        utm_epsg=utm_epsg,
    )


def build_dwell_transit_dwell(
    t0: float = 1771518000.0,
    dwell1_s: int = 300,
    transit_s: int = 240,
    dwell2_s: int = 300,
    transit_dist_m: float = 360.0,
    jitter_sigma_m: float = 2.0,
    fix_step_s: int = 30,
    measure_step_s: int = 10,
    seed: int = 42,
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> SyntheticCampaign:
    """Stationary cluster 1 at (0,0) -> smooth Eastward transit -> stationary cluster 2."""
    rng = np.random.default_rng(seed)
    total_s = dwell1_s + transit_s + dwell2_s
    truth: dict[int, GroundTruthPoint] = {}

    for dt_s in range(0, total_s + 1):
        ts = float(t0 + dt_s)
        if dt_s <= dwell1_s:
            east_m, north_m = 0.0, 0.0
            spd, az, reg = 0.0, 0.0, "dwell_hold"
        elif dt_s <= dwell1_s + transit_s:
            u = (dt_s - dwell1_s) / float(transit_s)
            # Smooth Hermite ease-in/ease-out S-curve 3u^2 - 2u^3
            s_frac = 3.0 * u * u - 2.0 * u * u * u
            ds_du = 6.0 * u * (1.0 - u)
            east_m = float(transit_dist_m) * s_frac
            north_m = 0.0
            spd = float(transit_dist_m / transit_s) * ds_du
            az = 90.0
            reg = "transit_interpolated"
        else:
            east_m, north_m = float(transit_dist_m), 0.0
            spd, az, reg = 0.0, 0.0, "dwell_hold"

        lon, lat = enu_to_wgs84(east_m, north_m, origin_lon, origin_lat, utm_epsg)
        truth[int(round(ts))] = GroundTruthPoint(
            timestamp=ts,
            datetime_utc=epoch_to_utc_str(ts),
            lon=lon,
            lat=lat,
            east_m=east_m,
            north_m=north_m,
            speed_mps=spd,
            azimuth_deg=az,
            regime_expected=reg,
        )

    sparse: list[GroundTruthPoint] = []
    for s in range(0, total_s + 1, fix_step_s):
        gt = truth[int(round(t0 + s))]
        if gt.regime_expected == "dwell_hold" and jitter_sigma_m > 0.0:
            je = float(rng.normal(0.0, jitter_sigma_m))
            jn = float(rng.normal(0.0, jitter_sigma_m))
            jlon, jlat = enu_to_wgs84(
                gt.east_m + je, gt.north_m + jn, origin_lon, origin_lat, utm_epsg
            )
            sparse.append(
                gt._replace(lon=jlon, lat=jlat, east_m=gt.east_m + je, north_m=gt.north_m + jn)
            )
        else:
            sparse.append(gt)

    measures = [float(t0 + s) for s in range(0, total_s + 1, measure_step_s)]
    return SyntheticCampaign(
        truth_1hz=truth,
        sparse_fixes=sparse,
        measure_epochs=measures,
        origin_lon=origin_lon,
        origin_lat=origin_lat,
        utm_epsg=utm_epsg,
    )


def build_noisy_burst(
    t0: float = 1771518000.0,
    duration_s: int = 180,
    speed_mps: float = 3.0,
    fix_step_s: int = 5,
    noise_sigma_m: float = 9.0,
    seed: int = 7,
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> SyntheticCampaign:
    """High-cadence GNSS fixes with Gaussian cross/along-track noise along an Eastward path."""
    rng = np.random.default_rng(seed)
    truth: dict[int, GroundTruthPoint] = {}
    for dt_s in range(0, duration_s + 1):
        ts = float(t0 + dt_s)
        east_m = float(speed_mps * dt_s)
        lon, lat = enu_to_wgs84(east_m, 0.0, origin_lon, origin_lat, utm_epsg)
        truth[int(round(ts))] = GroundTruthPoint(
            timestamp=ts,
            datetime_utc=epoch_to_utc_str(ts),
            lon=lon,
            lat=lat,
            east_m=east_m,
            north_m=0.0,
            speed_mps=float(speed_mps),
            azimuth_deg=90.0,
        )

    sparse: list[GroundTruthPoint] = []
    for s in range(0, duration_s + 1, fix_step_s):
        gt = truth[int(round(t0 + s))]
        ne = float(rng.normal(0.0, noise_sigma_m * 0.5))
        nn = float(rng.normal(0.0, noise_sigma_m))
        nlon, nlat = enu_to_wgs84(gt.east_m + ne, nn, origin_lon, origin_lat, utm_epsg)
        sparse.append(gt._replace(lon=nlon, lat=nlat, east_m=gt.east_m + ne, north_m=nn))

    measures = [float(t0 + s + 2.5) for s in range(0, duration_s, fix_step_s)]
    return SyntheticCampaign(
        truth_1hz=truth,
        sparse_fixes=sparse,
        measure_epochs=measures,
        origin_lon=origin_lon,
        origin_lat=origin_lat,
        utm_epsg=utm_epsg,
    )


def inject_ping_pong_spikes(
    fixes: Sequence[GroundTruthPoint],
    spike_specs: Sequence[tuple[int, float, float]],
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> list[GroundTruthPoint]:
    """Displace specified fix indices by (offset_east_m, offset_north_m) without changing timestamp."""
    out = list(fixes)
    for idx, de_m, dn_m in spike_specs:
        base = out[idx]
        new_e = base.east_m + float(de_m)
        new_n = base.north_m + float(dn_m)
        slon, slat = enu_to_wgs84(new_e, new_n, origin_lon, origin_lat, utm_epsg)
        out[idx] = base._replace(lon=slon, lat=slat, east_m=new_e, north_m=new_n)
    return out


def build_relocation_gap(
    t0: float = 1771518000.0,
    gap_seconds: float = 65000.0,
    relocation_dist_m: float = 6500.0,
    measure_step_s: int = 600,
    origin_lon: float = 7.582100,
    origin_lat: float = 45.062000,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> SyntheticCampaign:
    """Collegno pre-gap walk -> multi-hour/multi-km unmonitored relocation -> Turin post-gap walk."""
    truth: dict[int, GroundTruthPoint] = {}
    sparse: list[GroundTruthPoint] = []
    # Pre-gap 180 s walk
    for s in (0, 60, 120, 180):
        ts = float(t0 + s)
        east_m = 1.5 * s
        lon, lat = enu_to_wgs84(east_m, 0.0, origin_lon, origin_lat, utm_epsg)
        pt = GroundTruthPoint(
            timestamp=ts,
            datetime_utc=epoch_to_utc_str(ts),
            lon=lon,
            lat=lat,
            east_m=east_m,
            north_m=0.0,
            speed_mps=1.5,
            azimuth_deg=90.0,
        )
        truth[int(round(ts))] = pt
        sparse.append(pt)

    # Post-gap 180 s walk after gap_seconds
    t_resume = float(t0 + 180.0 + gap_seconds)
    for s in (0, 60, 120, 180):
        ts = t_resume + s
        east_m = float(relocation_dist_m) + 1.5 * s
        lon, lat = enu_to_wgs84(east_m, 400.0, origin_lon, origin_lat, utm_epsg)
        pt = GroundTruthPoint(
            timestamp=ts,
            datetime_utc=epoch_to_utc_str(ts),
            lon=lon,
            lat=lat,
            east_m=east_m,
            north_m=400.0,
            speed_mps=1.5,
            azimuth_deg=90.0,
        )
        truth[int(round(ts))] = pt
        sparse.append(pt)

    measures: list[float] = [float(t0 + 30), float(t0 + 180 + 45)]
    cur = float(t0 + 180 + measure_step_s)
    while cur < t_resume - 120.0:
        measures.append(cur)
        cur += float(measure_step_s)
    measures.extend([t_resume - 45.0, t_resume + 30.0])
    measures.sort()
    return SyntheticCampaign(
        truth_1hz=truth,
        sparse_fixes=sparse,
        measure_epochs=measures,
        origin_lon=origin_lon,
        origin_lat=origin_lat,
        utm_epsg=utm_epsg,
    )


# ---------------------------------------------------------------------------
# Urban Road Network Builders (QgsVectorLayer)
# ---------------------------------------------------------------------------
def _make_qgs_field(name: str, type_name: str) -> Any:
    ensure_qgis_app()
    from qgis.PyQt.QtCore import QVariant
    from qgis.core import Qgis, QgsField

    if Qgis.QGIS_VERSION_INT >= 33800:
        from qgis.PyQt.QtCore import QMetaType

        meta_map = {
            "string": QMetaType.Type.QString,
            "double": QMetaType.Type.Double,
            "int": QMetaType.Type.Int,
            "longlong": QMetaType.Type.LongLong,
            "bool": QMetaType.Type.Bool,
        }
        return QgsField(name, meta_map.get(type_name, QMetaType.Type.QString))

    var_map = {
        "string": QVariant.String,
        "double": QVariant.Double,
        "int": QVariant.Int,
        "longlong": QVariant.LongLong,
        "bool": QVariant.Bool,
    }
    return QgsField(name, var_map.get(type_name, QVariant.String))


def _create_road_memory_layer(name: str, crs_epsg: int = 4326) -> Any:
    ensure_qgis_app()
    from qgis.core import QgsVectorLayer

    vl = QgsVectorLayer(f"LineString?crs=epsg:{int(crs_epsg)}", name, "memory")
    pr = vl.dataProvider()
    pr.addAttributes(
        [
            _make_qgs_field("road_id", "string"),
            _make_qgs_field("oneway", "string"),
            _make_qgs_field("speed_kmh", "double"),
            _make_qgs_field("maxspeed", "double"),
        ]
    )
    vl.updateFields()
    return vl


def _add_road_edge(
    vl: Any,
    pts_wgs84: Sequence[tuple[float, float]],
    road_id: str,
    oneway: str = "B",
    speed_kmh: float = 40.0,
) -> None:
    from qgis.core import QgsFeature, QgsGeometry, QgsPointXY

    feat = QgsFeature(vl.fields())
    feat.setGeometry(
        QgsGeometry.fromPolylineXY([QgsPointXY(float(x), float(y)) for x, y in pts_wgs84])
    )
    feat.setAttributes([road_id, oneway, float(speed_kmh), float(speed_kmh)])
    vl.dataProvider().addFeatures([feat])


def build_urban_grid_layer(
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    n_blocks_x: int = 4,
    n_blocks_y: int = 4,
    block_size_m: float = 120.0,
    crs_epsg: int = 4326,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> Any:
    """Topological orthogonal street grid split cleanly at every intersection node."""
    vl = _create_road_memory_layer("synthetic_urban_grid", crs_epsg=crs_epsg)
    nodes: dict[tuple[int, int], tuple[float, float]] = {}
    for ix in range(n_blocks_x + 1):
        for iy in range(n_blocks_y + 1):
            nodes[(ix, iy)] = enu_to_wgs84(
                ix * block_size_m, iy * block_size_m, origin_lon, origin_lat, utm_epsg
            )

    edge_idx = 0
    for iy in range(n_blocks_y + 1):
        for ix in range(n_blocks_x):
            edge_idx += 1
            _add_road_edge(
                vl,
                [nodes[(ix, iy)], nodes[(ix + 1, iy)]],
                f"h_{edge_idx}",
                oneway="B",
                speed_kmh=40.0,
            )
    for ix in range(n_blocks_x + 1):
        for iy in range(n_blocks_y):
            edge_idx += 1
            _add_road_edge(
                vl,
                [nodes[(ix, iy)], nodes[(ix, iy + 1)]],
                f"v_{edge_idx}",
                oneway="B",
                speed_kmh=40.0,
            )
    vl.updateExtents()
    return vl


def build_controviali_avenue_layer(
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    length_m: float = 600.0,
    separation_m: float = 22.0,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> Any:
    """Turin-style divided boulevard (main corso N=0 + lateral controviale N=+separation_m)."""
    vl = _create_road_memory_layer("synthetic_controviali", crs_epsg=4326)
    xs = np.linspace(0.0, float(length_m), 7)
    corso_pts = [enu_to_wgs84(float(x), 0.0, origin_lon, origin_lat, utm_epsg) for x in xs]
    contro_pts = [
        enu_to_wgs84(float(x), float(separation_m), origin_lon, origin_lat, utm_epsg) for x in xs
    ]
    for i in range(len(xs) - 1):
        _add_road_edge(vl, [corso_pts[i], corso_pts[i + 1]], f"corso_{i}", "B", 50.0)
        _add_road_edge(vl, [contro_pts[i], contro_pts[i + 1]], f"controviale_{i}", "B", 30.0)
    # Cross-streets ONLY at endpoints x=0 and x=length_m
    _add_road_edge(vl, [corso_pts[0], contro_pts[0]], "cross_west", "B", 25.0)
    _add_road_edge(vl, [corso_pts[-1], contro_pts[-1]], "cross_east", "B", 25.0)
    vl.updateExtents()
    return vl


def build_oneway_loop_layer(
    origin_lon: float = 7.657000,
    origin_lat: float = 45.066250,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> Any:
    """4-edge urban block: South street Eastbound-only ('FT'), North loop Westbound-only ('FT')."""
    vl = _create_road_memory_layer("synthetic_oneway_loop", crs_epsg=4326)
    sw = enu_to_wgs84(0.0, 0.0, origin_lon, origin_lat, utm_epsg)
    se = enu_to_wgs84(157.0, 0.0, origin_lon, origin_lat, utm_epsg)
    ne = enu_to_wgs84(157.0, 100.0, origin_lon, origin_lat, utm_epsg)
    nw = enu_to_wgs84(0.0, 100.0, origin_lon, origin_lat, utm_epsg)

    # South: sw -> se (Eastbound only 'FT')
    _add_road_edge(vl, [sw, se], "south_eb_only", oneway="FT", speed_kmh=40.0)
    # East: se -> ne (Bidirectional 'B')
    _add_road_edge(vl, [se, ne], "east_connector", oneway="B", speed_kmh=40.0)
    # North: ne -> nw (Westbound only 'FT' along geometry direction ne->nw)
    _add_road_edge(vl, [ne, nw], "north_wb_only", oneway="FT", speed_kmh=40.0)
    # West: nw -> sw (Bidirectional 'B')
    _add_road_edge(vl, [nw, sw], "west_connector", oneway="B", speed_kmh=40.0)
    vl.updateExtents()
    return vl


def build_two_speed_arterial_layer(
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> Any:
    """Two connected collinear 200 m edges: slow 18 km/h (5 m/s) then fast 72 km/h (20 m/s)."""
    vl = _create_road_memory_layer("synthetic_two_speed", crs_epsg=4326)
    p0 = enu_to_wgs84(0.0, 0.0, origin_lon, origin_lat, utm_epsg)
    p1 = enu_to_wgs84(200.0, 0.0, origin_lon, origin_lat, utm_epsg)
    p2 = enu_to_wgs84(400.0, 0.0, origin_lon, origin_lat, utm_epsg)
    _add_road_edge(vl, [p0, p1], "edge_slow", oneway="B", speed_kmh=18.0)
    _add_road_edge(vl, [p1, p2], "edge_fast", oneway="B", speed_kmh=72.0)
    vl.updateExtents()
    return vl


def build_empty_road_layer() -> Any:
    """Valid LineString?crs=epsg:4326 layer with 0 features (tests (0,0) Null Island trap)."""
    vl = _create_road_memory_layer("synthetic_empty_roads", crs_epsg=4326)
    vl.updateExtents()
    return vl


def build_disconnected_road_layer(
    origin_lon: float = DEFAULT_ORIGIN_LON,
    origin_lat: float = DEFAULT_ORIGIN_LAT,
    utm_epsg: int = DEFAULT_UTM_EPSG,
) -> Any:
    """Two disjoint street components with zero connecting path."""
    vl = _create_road_memory_layer("synthetic_disconnected_roads", crs_epsg=4326)
    w0 = enu_to_wgs84(0.0, 0.0, origin_lon, origin_lat, utm_epsg)
    w1 = enu_to_wgs84(100.0, 0.0, origin_lon, origin_lat, utm_epsg)
    e0 = enu_to_wgs84(250.0, 0.0, origin_lon, origin_lat, utm_epsg)
    e1 = enu_to_wgs84(350.0, 0.0, origin_lon, origin_lat, utm_epsg)
    _add_road_edge(vl, [w0, w1], "comp_west", oneway="B", speed_kmh=40.0)
    _add_road_edge(vl, [e0, e1], "comp_east", oneway="B", speed_kmh=40.0)
    vl.updateExtents()
    return vl


def save_vector_layer_to_geojson(layer: Any, out_path: Path) -> Path:
    """Persist an in-memory road QgsVectorLayer to a GeoJSON file on disk."""
    features = []
    field_names = [f.name() for f in layer.fields()]
    for feat in layer.getFeatures():
        geom_json = json.loads(feat.geometry().asJson())
        props = {fn: feat[fn] for fn in field_names}
        features.append({"type": "Feature", "geometry": geom_json, "properties": props})
    payload = {"type": "FeatureCollection", "features": features}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# File Format Writers (CSV, KML, GPX)
# ---------------------------------------------------------------------------
PLUME_FIELDNAMES = [
    "timestamp",
    "date (UTC)",
    "NO2 (ppb)",
    "VOC (ppb)",
    "pm 10 (ug/m3)",
    "pm 2.5 (ug/m3)",
    "pm 1 (ug/m3)",
    "NO2 (Plume AQI)",
    "VOC (Plume AQI)",
    "pm 10 (Plume AQI)",
    "pm 2.5 (Plume AQI)",
    "pm 1 (Plume AQI)",
]


def write_plume_measures_csv(
    path: Path,
    epochs: Sequence[float],
    inject_row5001_dup: bool = False,
    sentinel_zero_indices: Sequence[int] = (),
) -> Path:
    """Write authentic Plume Flow 2 12-column sensor CSV."""
    sentinel_set = set(sentinel_zero_indices)
    rows: list[dict[str, str]] = []
    for i, ts in enumerate(epochs):
        no2 = round(14.0 + 3.5 * math.sin(i * 0.25), 2)
        voc = round(120.0 + 15.0 * math.cos(i * 0.15), 1)
        pm10 = round(22.5 + 4.0 * math.sin(i * 0.2), 2)
        pm25 = round(13.2 + 2.5 * math.sin(i * 0.2), 2)
        pm1 = round(7.4 + 1.2 * math.sin(i * 0.2), 2)
        ts_val = int(ts) if float(ts).is_integer() else round(float(ts), 3)
        row = {
            "timestamp": str(ts_val),
            "date (UTC)": epoch_to_utc_str(ts),
            "NO2 (ppb)": f"{no2:.2f}",
            "VOC (ppb)": f"{voc:.1f}",
            "pm 10 (ug/m3)": "" if i in sentinel_set else f"{pm10:.2f}",
            "pm 2.5 (ug/m3)": "" if i in sentinel_set else f"{pm25:.2f}",
            "pm 1 (ug/m3)": "" if i in sentinel_set else f"{pm1:.2f}",
            "NO2 (Plume AQI)": str(max(1, int(round(no2)))),
            "VOC (Plume AQI)": str(max(1, int(round(voc / 10.0)))),
            "pm 10 (Plume AQI)": "0" if i in sentinel_set else str(max(1, int(round(pm10)))),
            "pm 2.5 (Plume AQI)": "0" if i in sentinel_set else str(max(1, int(round(pm25 * 1.5)))),
            "pm 1 (Plume AQI)": "0" if i in sentinel_set else str(max(1, int(round(pm1 * 1.5)))),
        }
        rows.append(row)

    if inject_row5001_dup and rows:
        mid = len(rows) // 2
        rows.insert(mid, dict(rows[-1]))

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PLUME_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_plume_positions_csv(path: Path, fixes: Sequence[GroundTruthPoint]) -> Path:
    """Write Plume positions CSV (timestamp,date,latitude,longitude)."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["timestamp", "date", "latitude", "longitude"])
        writer.writeheader()
        for f in fixes:
            ts_val = int(f.timestamp) if float(f.timestamp).is_integer() else round(f.timestamp, 3)
            writer.writerow(
                {
                    "timestamp": str(ts_val),
                    "date": f.datetime_utc,
                    "latitude": f"{f.lat:.8f}",
                    "longitude": f"{f.lon:.8f}",
                }
            )
    return path


def write_meteotracker_csv(path: Path, rows: Sequence[dict[str, object]]) -> Path:
    """Write Meteotracker combined CSV using ISO-8601 'date' (no 'timestamp' or 'date (UTC)')."""
    fieldnames = ["date", "lat", "lon", "pm2.5", "pm10", "temp_c", "speed_mps", "altitude_m"]
    if rows:
        extra = [k for k in rows[0].keys() if k not in fieldnames]
        fieldnames = fieldnames + extra
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return path


def write_generic_alias_csv(
    path: Path, rows: Sequence[dict[str, object]], fieldnames: Sequence[str]
) -> Path:
    """Write arbitrary schema-alias CSV."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return path


def write_kml_points(
    path: Path,
    fixes: Sequence[GroundTruthPoint],
    include_timestamps: bool = True,
    include_altitude: bool = True,
) -> Path:
    """Write KML 2.2 <Placemark><Point> features."""
    placemarks: list[str] = []
    for idx, f in enumerate(fixes):
        ts_xml = ""
        if include_timestamps:
            iso = epoch_to_utc_str(f.timestamp, iso_t=True)
            ts_xml = f"<TimeStamp><when>{iso}</when></TimeStamp>"
        coord = (
            f"{f.lon:.8f},{f.lat:.8f},{f.altitude_m:.2f}"
            if include_altitude
            else f"{f.lon:.8f},{f.lat:.8f}"
        )
        placemarks.append(
            f"    <Placemark><name>Fix {idx}</name>{ts_xml}"
            f"<Point><coordinates>{coord}</coordinates></Point></Placemark>"
        )
    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        + "\n".join(placemarks)
        + "\n  </Document>\n</kml>\n"
    )
    path.write_text(kml, encoding="utf-8")
    return path


def write_kml_linestring(
    path: Path, fixes: Sequence[GroundTruthPoint], include_timespan: bool = True
) -> Path:
    """Write KML 2.2 <Placemark><LineString> with optional <TimeSpan>."""
    ts_xml = ""
    if include_timespan and fixes:
        b_iso = epoch_to_utc_str(fixes[0].timestamp, iso_t=True)
        e_iso = epoch_to_utc_str(fixes[-1].timestamp, iso_t=True)
        ts_xml = f"<TimeSpan><begin>{b_iso}</begin><end>{e_iso}</end></TimeSpan>"
    coords = " ".join(f"{f.lon:.8f},{f.lat:.8f},{f.altitude_m:.2f}" for f in fixes)
    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        f"    <Placemark><name>TrackLine</name>{ts_xml}"
        f"<LineString><coordinates>{coords}</coordinates></LineString></Placemark>\n"
        "  </Document>\n</kml>\n"
    )
    path.write_text(kml, encoding="utf-8")
    return path


def write_kml_gx_track(
    path: Path, fixes: Sequence[GroundTruthPoint], include_when: bool = True
) -> Path:
    """Write KML 2.2 <gx:Track> with <when> and <gx:coord> elements."""
    when_lines = (
        [f"        <when>{epoch_to_utc_str(f.timestamp, iso_t=True)}</when>" for f in fixes]
        if include_when
        else []
    )
    coord_lines = [
        f"        <gx:coord>{f.lon:.8f} {f.lat:.8f} {f.altitude_m:.2f}</gx:coord>" for f in fixes
    ]
    body = "\n".join(when_lines + coord_lines)
    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2" '
        'xmlns:gx="http://www.google.com/kml/ext/2.2">\n'
        "  <Document>\n"
        "    <Placemark><name>GxTrack</name>\n"
        "      <gx:Track>\n"
        f"{body}\n"
        "      </gx:Track>\n"
        "    </Placemark>\n"
        "  </Document>\n</kml>\n"
    )
    path.write_text(kml, encoding="utf-8")
    return path


def write_gpx_track(
    path: Path, fixes: Sequence[GroundTruthPoint], as_waypoints: bool = False
) -> Path:
    """Write GPX 1.1 <trk><trkseg><trkpt> (or <wpt> when as_waypoints=True)."""
    if as_waypoints:
        pts = "\n".join(
            f'  <wpt lat="{f.lat:.8f}" lon="{f.lon:.8f}">'
            f"<ele>{f.altitude_m:.2f}</ele>"
            f"<time>{xml_escape(epoch_to_utc_str(f.timestamp, iso_t=True))}</time></wpt>"
            for f in fixes
        )
        inner = pts
    else:
        pts = "\n".join(
            f'      <trkpt lat="{f.lat:.8f}" lon="{f.lon:.8f}">'
            f"<ele>{f.altitude_m:.2f}</ele>"
            f"<time>{xml_escape(epoch_to_utc_str(f.timestamp, iso_t=True))}</time></trkpt>"
            for f in fixes
        )
        inner = f"  <trk><name>UrbanTransect</name>\n    <trkseg>\n{pts}\n    </trkseg>\n  </trk>"

    gpx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="EDI-E2E" '
        'xmlns="http://www.topografix.com/GPX/1/1">\n'
        f"{inner}\n</gpx>\n"
    )
    path.write_text(gpx, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Synthetic MergeResult & ValidationReport Builders (for isolated F11..F17 tests)
# ---------------------------------------------------------------------------
def build_synthetic_merge_result(
    n_records: int = 36,
    include_unresolved: bool = False,
    custom_field_types: Optional[dict[str, str]] = None,
    constant_value: Optional[float] = None,
    zero_numeric_fields: bool = False,
) -> Any:
    """Construct a contract-exact MergeResult via lazy public core.models dataclasses."""
    (
        LonLat,
        PositionRecord,
        MergedRecord,
        TrajectorySegment,
        MergeDiagnostics,
        MergeResult,
    ) = load_public_api(
        "core.models",
        "LonLat",
        "PositionRecord",
        "MergedRecord",
        "TrajectorySegment",
        "MergeDiagnostics",
        "MergeResult",
    )

    t0 = 1771518000.0
    if zero_numeric_fields:
        field_order = ["timestamp", "date (UTC)", "sensor_note"]
        numeric_fields: list[str] = []
        field_types = {"timestamp": "string", "date (UTC)": "string", "sensor_note": "string"}
    else:
        field_order = [
            "PM2.5 (ug/m3)",
            "PM10 (ug/m3)",
            "NO2 (ppb)",
            "PM2.5 AQI",
        ]
        numeric_fields = list(field_order)
        field_types = {
            "PM2.5 (ug/m3)": "double",
            "PM10 (ug/m3)": "double",
            "NO2 (ppb)": "double",
            "PM2.5 AQI": "int",
        }
    if custom_field_types is not None:
        for k, v in custom_field_types.items():
            if k not in field_order:
                field_order.append(k)
            field_types[k] = v
            if v in ("double", "int", "longlong") and k not in numeric_fields:
                numeric_fields.append(k)

    records: list[Any] = []
    clean_positions: list[Any] = []
    seg_coords_net: list[Any] = []
    seg_coords_kin: list[Any] = []

    for i in range(n_records):
        ts = t0 + i * 30.0
        dt_utc = epoch_to_utc_str(ts)
        lon = 7.6570 + i * 0.00055
        lat = 45.0660 + 0.0035 * math.sin(i * 0.18)
        seg_pt = LonLat(lon=lon, lat=lat)

        if include_unresolved and i >= n_records - 3:
            regime = "unresolved_gap"
            loc_method = "unresolved"
            mode = "unknown"
            rec_lat: Optional[float] = None
            rec_lon: Optional[float] = None
            r95: Optional[float] = None
            sig_a: Optional[float] = None
            sig_c: Optional[float] = None
            conf = 0
            spd: Optional[float] = None
        elif i % 6 == 0:
            regime = "exact_match"
            loc_method = "exact_match"
            mode = "walking"
            rec_lat, rec_lon = lat, lon
            r95, sig_a, sig_c = 8.0, 5.0, 4.0
            conf = round(100.0 * math.exp(-8.0 / 120.0))
            spd = 1.6
            clean_positions.append(
                PositionRecord(
                    source_row=i + 1,
                    timestamp=ts,
                    datetime_utc=dt_utc,
                    latitude=lat,
                    longitude=lon,
                    accuracy_m=6.0,
                    speed_mps=1.6,
                    altitude_m=245.0,
                )
            )
        elif i < 6:
            regime = "dwell_hold"
            loc_method = "dwell_cluster"
            mode = "stationary"
            rec_lat, rec_lon = 45.0660, 7.6570
            r95, sig_a, sig_c = 12.0, 6.0, 6.0
            conf = round(100.0 * math.exp(-12.0 / 120.0))
            spd = 0.1
        elif i < n_records // 2:
            regime = "transit_interpolated"
            loc_method = "hmm_local_network"
            mode = "walking"
            rec_lat, rec_lon = lat, lon
            r95, sig_a, sig_c = 18.5, 11.0, 4.5
            conf = round(100.0 * math.exp(-18.5 / 120.0))
            spd = 1.5
        else:
            regime = "transit_interpolated"
            loc_method = "turn_damped_pchip"
            mode = "cycling"
            rec_lat, rec_lon = lat, lon
            r95, sig_a, sig_c = 26.0, 14.0, 9.0
            conf = round(100.0 * math.exp(-26.0 / 120.0))
            spd = 4.6

        if rec_lat is not None and rec_lon is not None:
            if i <= n_records // 2:
                seg_coords_net.append(seg_pt)
            if i >= n_records // 2 - 1:
                seg_coords_kin.append(seg_pt)

        if zero_numeric_fields:
            vals = {"timestamp": str(int(ts)), "date (UTC)": dt_utc, "sensor_note": f"obs_{i}"}
            num_vals: dict[str, Optional[float]] = {}
        else:
            pm25 = (
                float(constant_value)
                if constant_value is not None
                else round(4.0 + (i * 2.4) % 82.0, 2)
            )
            pm10 = (
                float(constant_value)
                if constant_value is not None
                else round(pm25 * 1.65 + 3.0, 2)
            )
            no2 = (
                float(constant_value)
                if constant_value is not None
                else round(12.0 + 18.0 * abs(math.sin(i * 0.22)), 2)
            )
            aqi = int(round(pm25 * 1.4))
            vals = {
                "PM2.5 (ug/m3)": f"{pm25:.2f}",
                "PM10 (ug/m3)": f"{pm10:.2f}",
                "NO2 (ppb)": f"{no2:.2f}",
                "PM2.5 AQI": str(aqi),
            }
            num_vals = {
                "PM2.5 (ug/m3)": pm25,
                "PM10 (ug/m3)": pm10,
                "NO2 (ppb)": no2,
                "PM2.5 AQI": float(aqi),
            }

        if custom_field_types is not None:
            for k, t_desc in custom_field_types.items():
                if k in vals:
                    continue
                if t_desc == "int":
                    vals[k] = str(10 + i)
                    num_vals[k] = float(10 + i)
                elif t_desc == "longlong":
                    vals[k] = str(1771518000000 + i * 1000)
                    num_vals[k] = float(1771518000000 + i * 1000)
                elif t_desc == "double":
                    vals[k] = f"{1.25 * (i + 1):.3f}"
                    num_vals[k] = 1.25 * (i + 1)
                elif t_desc == "bool":
                    vals[k] = "true" if (i % 2 == 0) else "false"
                    num_vals[k] = None
                else:
                    vals[k] = f"label_{i}"
                    num_vals[k] = None

        records.append(
            MergedRecord(
                source_row=i + 1,
                timestamp=ts,
                datetime_utc=dt_utc,
                latitude=rec_lat,
                longitude=rec_lon,
                values=vals,
                numeric_values=num_vals,
                regime=regime,
                location_method=loc_method,
                movement_mode=mode,
                confidence_score=conf,
                uncertainty_radius_95_m=r95,
                sigma_along_m=sig_a,
                sigma_cross_m=sig_c,
                azimuth_deg=float((75.0 + i * 4.0) % 360.0),
                speed_mps=spd,
                gap_seconds=180.0 if regime != "unresolved_gap" else 7200.0,
                anchor_distance_m=25.0 if regime != "unresolved_gap" else None,
                session_id=1,
                dwell_cluster_id=1 if regime == "dwell_hold" else None,
                notes="",
            )
        )

    segments: list[Any] = []
    if len(seg_coords_net) >= 2:
        segments.append(
            TrajectorySegment(
                segment_id=1,
                session_id=1,
                start_timestamp=t0,
                end_timestamp=t0 + (n_records // 2) * 30.0,
                location_method="hmm_local_network",
                movement_mode="walking",
                length_m=420.0,
                duration_s=float((n_records // 2) * 30.0),
                mean_speed_mps=1.5,
                mean_confidence=86.0,
                mean_uncertainty_m=16.5,
                coordinates=seg_coords_net,
                pollutant_means={"PM2.5 (ug/m3)": 24.5} if not zero_numeric_fields else {},
                pollutant_maxima={"PM2.5 (ug/m3)": 62.0} if not zero_numeric_fields else {},
            )
        )
    if len(seg_coords_kin) >= 2:
        segments.append(
            TrajectorySegment(
                segment_id=2,
                session_id=1,
                start_timestamp=t0 + (n_records // 2) * 30.0,
                end_timestamp=t0 + (n_records - 1) * 30.0,
                location_method="turn_damped_pchip",
                movement_mode="cycling",
                length_m=680.0,
                duration_s=float((n_records - n_records // 2) * 30.0),
                mean_speed_mps=4.5,
                mean_confidence=80.0,
                mean_uncertainty_m=24.0,
                coordinates=seg_coords_kin,
                pollutant_means={"PM2.5 (ug/m3)": 31.2} if not zero_numeric_fields else {},
                pollutant_maxima={"PM2.5 (ug/m3)": 78.4} if not zero_numeric_fields else {},
            )
        )

    resolved_n = sum(1 for r in records if r.latitude is not None)
    unres_n = len(records) - resolved_n
    interp_n = sum(1 for r in records if r.regime == "transit_interpolated")
    method_counts: dict[str, int] = {}
    regime_counts: dict[str, int] = {}
    mode_counts: dict[str, int] = {}
    for r in records:
        method_counts[r.location_method] = method_counts.get(r.location_method, 0) + 1
        regime_counts[r.regime] = regime_counts.get(r.regime, 0) + 1
        mode_counts[r.movement_mode] = mode_counts.get(r.movement_mode, 0) + 1

    diag = MergeDiagnostics(
        total_measures_raw=len(records),
        total_measures_dedup=len(records),
        duplicates_removed=0,
        sentinel_zeros_masked=0,
        total_positions_raw=len(clean_positions) + 1,
        multipath_outliers_flagged=1,
        clean_positions_used=len(clean_positions),
        dwell_clusters_found=1,
        resolved_count=resolved_n,
        interpolated_count=interp_n,
        unresolved_count=unres_n,
        method_counts=method_counts,
        regime_counts=regime_counts,
        mode_counts=mode_counts,
        conformal_q95_by_mode={"walking": 1.12, "cycling": 1.24},
        detected_projected_epsg=32632,
        messages=["Synthetic campaign ready"],
    )
    flagged = [
        PositionRecord(
            source_row=999,
            timestamp=t0 + 75.0,
            datetime_utc=epoch_to_utc_str(t0 + 75.0),
            latitude=45.0850,
            longitude=7.6570,
            accuracy_m=25.0,
            is_outlier=True,
            outlier_reason="kinematic_ping_pong_spike",
        )
    ]
    return MergeResult(
        records=records,
        segments=segments,
        clean_positions=clean_positions,
        flagged_outliers=flagged,
        field_order=field_order,
        numeric_fields=numeric_fields,
        field_types=field_types,
        diagnostics=diag,
    )


def build_synthetic_cv_report() -> Any:
    """Construct a contract-exact ValidationReport via lazy public core.models dataclasses."""
    MethodValidationMetrics, ValidationReport = load_public_api(
        "core.models", "MethodValidationMetrics", "ValidationReport"
    )
    m1 = MethodValidationMetrics(
        method="turn_damped_pchip",
        holdout_mode="loocv",
        n_evaluated=24,
        mean_error_m=9.2,
        median_error_m=7.8,
        p90_error_m=16.4,
        max_error_m=22.1,
        rmse_m=11.4,
        improvement_vs_legacy_pct=62.5,
        empirical_coverage_95=0.958,
    )
    m2 = MethodValidationMetrics(
        method="kalman_rts",
        holdout_mode="loocv",
        n_evaluated=24,
        mean_error_m=10.8,
        median_error_m=9.1,
        p90_error_m=18.9,
        max_error_m=25.4,
        rmse_m=13.1,
        improvement_vs_legacy_pct=56.2,
        empirical_coverage_95=0.917,
    )
    return ValidationReport(
        metrics=[m1, m2],
        best_method="turn_damped_pchip",
        best_median_error_m=7.8,
        best_rmse_m=11.4,
        legacy_median_error_m=20.8,
        legacy_rmse_m=28.6,
        per_point_errors={
            "turn_damped_pchip": [4.1, 6.2, 7.8, 9.5, 14.2, 18.0],
            "kalman_rts": [5.0, 7.4, 9.1, 11.2, 16.0, 20.5],
        },
        summary_text="Best method turn_damped_pchip achieved 7.8 m median error (RMSE 11.4 m).",
    )
