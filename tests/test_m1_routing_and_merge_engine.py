# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 Unit & Integration Tests: Offline qgis.analysis & Proxy-Aware OSRM HMM Map-Matching + MergeEngine (F7)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import urllib.parse

import numpy as np
import pytest
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsFeedback,
    QgsField,
    QgsGeometry,
    QgsPointXY,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QMetaType, QVariant

from environmental_data_interpolator.core import (
    EngineOptions,
    LonLat,
    MeasureRecord,
    MergeEngine,
    PositionRecord,
    load_measures_csv,
    load_positions_file,
)
from environmental_data_interpolator.core.geodesy import MetricProjector
from environmental_data_interpolator.core.routing import (
    LocalNetworkMatcher,
    OsrmNetworkMatcher,
    ParameterizedRoute,
    TransitRunInput,
)

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "environmental_data_interpolator" / "sample"


def _ensure_qgis() -> QgsApplication:
    app = QgsApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        QgsApplication.setPrefixPath("/usr", True)
        app = QgsApplication([], False)
        app.initQgis()
        setattr(sys, "_edi_qgs_app", app)
    return app


_QGS_APP = _ensure_qgis()


def _qgs_field(name: str, is_double: bool = False) -> QgsField:
    if Qgis.QGIS_VERSION_INT >= 33800:
        return QgsField(name, QMetaType.Type.Double if is_double else QMetaType.Type.QString)
    return QgsField(name, QVariant.Double if is_double else QVariant.String)


def _build_controviali_road_layer(projector: MetricProjector) -> QgsVectorLayer:
    """Build parallel divided boulevards in WGS84: y=0 Eastbound ('yes'), y=16m Westbound ('-1')."""
    vl = QgsVectorLayer("LineString?crs=EPSG:4326", "controviali", "memory")
    dp = vl.dataProvider()
    assert dp is not None
    dp.addAttributes([_qgs_field("oneway"), _qgs_field("maxspeed", is_double=True)])
    vl.updateFields()

    def _add_metric_line(pts_en: list[tuple[float, float]], ow: str, kmh: float) -> None:
        wgs_pts = []
        for e_m, n_m in pts_en:
            lat, lon = projector.to_wgs84(e_m, n_m)
            wgs_pts.append(QgsPointXY(lon, lat))
        feat = QgsFeature(vl.fields())
        feat.setGeometry(QgsGeometry.fromPolylineXY(wgs_pts))
        feat.setAttributes([ow, kmh])
        dp.addFeatures([feat])

    _add_metric_line([(0.0, 0.0), (150.0, 0.0), (300.0, 0.0)], "yes", 50.0)
    _add_metric_line([(0.0, 16.0), (150.0, 16.0), (300.0, 16.0)], "-1", 50.0)
    vl.updateExtents()
    return vl


def test_offline_hmm_viterbi_controviali_oneway_vs_walking() -> None:
    proj = MetricProjector(45.0700, 7.6800)
    road_layer = _build_controviali_road_layer(proj)

    # Westbound trajectory (x: 270 -> 160 -> 40) slightly closer to Eastbound y=0 (at y=4m) than Westbound y=16m
    en_pts = np.array([[270.0, 4.0], [160.0, 5.0], [40.0, 3.5]], dtype=np.float64)
    ts_pts = [1000.0, 1015.0, 1030.0]
    positions = []
    for idx, ((e_m, n_m), ts) in enumerate(zip(en_pts, ts_pts), start=1):
        lat, lon = proj.to_wgs84(float(e_m), float(n_m))
        positions.append(PositionRecord(idx, ts, "1970-01-01 00:16:40", lat, lon, 12.0))

    matcher = LocalNetworkMatcher(road_layer, proj, max_snap_distance_m=80.0)
    assert matcher.is_ready is True

    # Driving MUST obey one-way attributes and snap onto Westbound y=16m
    drive_run = TransitRunInput(0, positions, en_pts, movement_mode="driving")
    drive_res = matcher.match_runs([drive_run])[0]
    assert drive_res[0] is not None and drive_res[1] is not None
    s_drive = drive_res[0].evaluate(1007.5)
    assert s_drive.north_m == pytest.approx(16.0, abs=0.2)
    assert s_drive.azimuth_deg == pytest.approx(270.0, abs=1.0)

    # Walking ignores vehicular one-ways (bidirectional) and snaps onto nearest sidewalk y=0m
    walk_times = [1000.0, 1090.0, 1180.0]
    walk_pos = [
        PositionRecord(p.source_row, wt, p.datetime_utc, p.latitude, p.longitude, p.accuracy_m)
        for p, wt in zip(positions, walk_times)
    ]
    walk_run = TransitRunInput(1, walk_pos, en_pts, movement_mode="walking")
    walk_res = matcher.match_runs([walk_run])[1]
    assert walk_res[0] is not None and walk_res[1] is not None
    s_walk = walk_res[0].evaluate(1045.0)
    assert s_walk.north_m == pytest.approx(0.0, abs=0.2)


def test_offline_duration_weighted_parameterization_and_empty_layer_guard() -> None:
    proj = MetricProjector(45.0700, 7.6800)

    # Empty road layer guard: must never crash or snap to (0, 0) Null Island
    empty_vl = QgsVectorLayer("LineString?crs=EPSG:4326", "empty_roads", "memory")
    empty_matcher = LocalNetworkMatcher(empty_vl, proj)
    assert empty_matcher.is_ready is False

    # Two equal-length 100m edges: first fast (50 km/h -> 7.2s), second slow (10 km/h -> 36.0s; 1:5 duration ratio)
    vl = QgsVectorLayer("LineString", "two_speed", "memory")
    vl.setCrs(proj.metric_crs)
    dp = vl.dataProvider()
    assert dp is not None
    dp.addAttributes([_qgs_field("oneway"), _qgs_field("maxspeed", is_double=True)])
    vl.updateFields()
    for x0, x1, kmh in ((0.0, 100.0, 50.0), (100.0, 200.0, 10.0)):
        f = QgsFeature(vl.fields())
        f.setGeometry(QgsGeometry.fromPolylineXY([QgsPointXY(x0, 0.0), QgsPointXY(x1, 0.0)]))
        f.setAttributes(["yes", kmh])
        dp.addFeatures([f])
    vl.updateExtents()

    p0_lat, p0_lon = proj.to_wgs84(0.0, 1.0)
    p1_lat, p1_lon = proj.to_wgs84(200.0, 1.0)
    pos = [
        PositionRecord(1, 0.0, "1970-01-01 00:00:00", p0_lat, p0_lon, 5.0),
        PositionRecord(2, 60.0, "1970-01-01 00:01:00", p1_lat, p1_lon, 5.0),
    ]
    en = np.array([[0.0, 1.0], [200.0, 1.0]], dtype=np.float64)
    matcher = LocalNetworkMatcher(vl, proj)
    route = matcher.match_runs([TransitRunInput(0, pos, en, "driving")])[0][0]
    assert route is not None

    # At t = 10s (1/6th of 60s total), fast first 100m edge should JUST reach the junction x = 100m!
    at_10s = route.evaluate(10.0)
    assert at_10s.east_m == pytest.approx(100.0, abs=1.0)


def test_broken_chain_viterbi_partial_fallback_in_merge_engine() -> None:
    proj = MetricProjector(45.0700, 7.6800)
    road_layer = _build_controviali_road_layer(proj)

    # Leg 0->1 is on-road Eastbound; Leg 1->2 goes 500m North into a park (off-network > 120m)
    coords_en = [(20.0, 2.0), (140.0, 2.0), (140.0, 500.0)]
    times = [1000.0, 1020.0, 1080.0]
    pos = []
    for i, ((e_m, n_m), t_s) in enumerate(zip(coords_en, times), start=1):
        lat, lon = proj.to_wgs84(e_m, n_m)
        pos.append(PositionRecord(i, t_s, "1970-01-01 00:16:40", lat, lon, 6.0))

    meas = [
        MeasureRecord(1, 1010.0, "1970-01-01 00:16:50", {"NO2": "20"}, {"NO2": 20.0}),
        MeasureRecord(2, 1050.0, "1970-01-01 00:17:30", {"NO2": "25"}, {"NO2": 25.0}),
    ]
    res = MergeEngine.merge(
        meas,
        pos,
        ["NO2"],
        options=EngineOptions(interpolation_method="auto_hybrid", prefer_network=True),
        road_layer=road_layer,
    )
    assert res.records[0].location_method == "hmm_local_network"
    assert res.records[1].location_method == "turn_damped_pchip"


def test_osrm_network_matcher_qgs_nam_ephemeral_server_cache_and_503_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENV_DATA_INTERPOLATOR_CACHE_DIR", str(tmp_path / "osrm_cache"))
    proj = MetricProjector(45.0700, 7.6800)

    state: dict[str, object] = {"calls": 0, "fail_503": False, "headers": {}, "paths": []}
    lat0, lon0 = proj.to_wgs84(0.0, 0.0)
    lat1, lon1 = proj.to_wgs84(80.0, 0.0)
    lat2, lon2 = proj.to_wgs84(80.0, 80.0)

    class _MockOsrmHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            state["calls"] = int(state["calls"]) + 1  # type: ignore[arg-type]
            state["headers"] = {k: v for k, v in self.headers.items()}
            parsed_u = urllib.parse.urlparse(self.path)
            paths_list: list[str] = state["paths"]  # type: ignore[assignment]
            paths_list.append(parsed_u.path + "?" + parsed_u.query)

            if state["fail_503"]:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"Service Unavailable")
                return

            body = {
                "code": "Ok",
                "tracepoints": [
                    {"matchings_index": 0, "waypoint_index": 0, "location": [lon0, lat0]},
                    {"matchings_index": 0, "waypoint_index": 1, "location": [lon2, lat2]},
                ],
                "matchings": [
                    {
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[lon0, lat0], [lon1, lat1], [lon2, lat2]],
                        },
                        "legs": [
                            {
                                "duration": 80.0,
                                "distance": 160.0,
                                "annotation": {
                                    "duration": [20.0, 60.0],
                                    "distance": [80.0, 80.0],
                                },
                            }
                        ],
                    }
                ],
            }
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, fmt: str, *args: object) -> None:
            _ = (fmt, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOsrmHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}/routed-foot"
        pos = [
            PositionRecord(1, 1000.0, "1970-01-01 00:16:40", lat0, lon0, 6.0),
            PositionRecord(2, 1080.0, "1970-01-01 00:18:00", lat2, lon2, 6.0),
        ]
        meas = [MeasureRecord(1, 1020.0, "1970-01-01 00:17:00", {"PM2.5": "11"}, {"PM2.5": 11.0})]

        # 1. Transient 503 must fall back cleanly to free-space AND must NOT poison persistent disk cache
        state["fail_503"] = True
        res_fail = MergeEngine.merge(
            meas,
            pos,
            ["PM2.5"],
            options=EngineOptions(interpolation_method="online_osrm_network", osrm_base_url=base_url),
        )
        assert res_fail.records[0].location_method == "turn_damped_pchip"
        cache_file = tmp_path / "osrm_cache" / "osrm_cache.json"
        assert not cache_file.exists() or json.loads(cache_file.read_text(encoding="utf-8")) == {}

        # 2. Healthy 200 response matches along street corner [lon1, lat1] via QgsNetworkAccessManager
        state["fail_503"] = False
        calls_before = int(state["calls"])  # type: ignore[arg-type]
        res_ok = MergeEngine.merge(
            meas,
            pos,
            ["PM2.5"],
            options=EngineOptions(interpolation_method="online_osrm_network", osrm_base_url=base_url),
        )
        assert res_ok.records[0].location_method == "hmm_osrm_network"
        # At t=1020s (20s into 80s total; leg durations [20s, 60s]), point is right at the corner (80m, 0m)!
        assert res_ok.records[0].latitude == pytest.approx(lat1, abs=1e-4)
        assert res_ok.records[0].longitude == pytest.approx(lon1, abs=1e-4)

        hdrs: dict[str, str] = state["headers"]  # type: ignore[assignment]
        ua_val = hdrs.get("User-Agent", "")
        assert "Python-urllib" not in ua_val
        assert "EnvironmentalDataInterpolator" in hdrs.get("X-QGIS-Plugin", "")
        paths_seen: list[str] = state["paths"]  # type: ignore[assignment]
        assert any("/routed-foot/match/v1/driving/" in p and "annotations=duration,distance" in p for p in paths_seen)

        # 3. Second run hits SHA-256 disk cache with ZERO new HTTP requests!
        calls_after_first = int(state["calls"])  # type: ignore[arg-type]
        assert calls_after_first > calls_before
        matcher2 = OsrmNetworkMatcher(base_url, proj)
        en_arr = proj.to_metric_many([lat0, lat2], [lon0, lon2])
        cached_legs = matcher2.match_runs([TransitRunInput(0, pos, en_arr, "walking")])[0]
        assert cached_legs[0] is not None
        assert int(state["calls"]) == calls_after_first  # type: ignore[arg-type]
    finally:
        server.shutdown()
        server.server_close()


def test_merge_engine_dual_invocation_callbacks_cancellation_and_untimestamped_kml() -> None:
    measures, fields, _ = load_measures_csv(SAMPLE_DIR / "user_measures_20260219_20260226_1.csv")
    kml_pos = load_positions_file(SAMPLE_DIR / "user_positions.kml")

    # 1-arg callback + instance invocation
    one_arg_pcts: list[int] = []
    res_inst = MergeEngine().merge(
        measures[:60],
        kml_pos[:80],
        fields,
        progress_callback=lambda pct: one_arg_pcts.append(pct),
    )
    assert len(res_inst.records) == 60
    assert one_arg_pcts and one_arg_pcts[-1] == 100
    assert any("untimestamped" in m for m in res_inst.diagnostics.messages)

    # 2-arg callback + classmethod invocation
    two_arg_events: list[tuple[str, int]] = []
    res_cls = MergeEngine.merge(
        measures[:60],
        kml_pos[:80],
        fields,
        progress_callback=lambda msg, pct: two_arg_events.append((msg, pct)),
    )
    assert len(res_cls.records) == 60
    assert two_arg_events[-1][1] == 100
    assert res_cls.records[10].latitude == pytest.approx(res_inst.records[10].latitude)

    # QgsFeedback cancellation returns gracefully
    fb = QgsFeedback()
    fb.cancel()
    res_canceled = MergeEngine.merge(measures[:60], kml_pos[:80], fields, feedback=fb)
    assert any("canceled" in m.lower() for m in res_canceled.diagnostics.messages)
    assert isinstance(QgsCoordinateReferenceSystem.fromEpsgId(4326).isValid(), bool)

    # Single-timestamp measurement + multi-vertex untimestamped KML must preserve distinct track vertices
    res_one = MergeEngine.merge(measures[:1], kml_pos[:25], fields)
    assert len(res_one.clean_positions) >= 20
    assert len(res_one.segments) >= 15


def test_disconnected_road_islands_under_max_snap_distance_and_coarse_gnss_street() -> None:
    proj = MetricProjector(45.0705, 7.6868)

    # Exact F-CHAL2-01 reproducer: Island A [(0,0),(510,0)] and Island B [(590,0),(800,0)] (80m gap < 120m)
    vl = QgsVectorLayer("LineString?crs=EPSG:4326", "islands", "memory")
    dp = vl.dataProvider()
    assert dp is not None
    for a_en, b_en in [((0.0, 0.0), (510.0, 0.0)), ((590.0, 0.0), (800.0, 0.0))]:
        lat_a, lon_a = proj.to_wgs84(*a_en)
        lat_b, lon_b = proj.to_wgs84(*b_en)
        feat = QgsFeature()
        feat.setGeometry(QgsGeometry.fromPolylineXY([QgsPointXY(lon_a, lat_a), QgsPointXY(lon_b, lat_b)]))
        dp.addFeatures([feat])
    vl.updateExtents()

    pos = [
        PositionRecord(1, 1515.0, "2026-02-20 10:00:00", *proj.to_wgs84(360.0, 1.0), 6.0),
        PositionRecord(2, 1615.0, "2026-02-20 10:01:40", *proj.to_wgs84(500.0, 1.0), 6.0),
        PositionRecord(3, 1685.0, "2026-02-20 10:02:50", *proj.to_wgs84(600.0, 1.0), 6.0),
        PositionRecord(4, 1825.0, "2026-02-20 10:05:10", *proj.to_wgs84(800.0, 1.0), 6.0),
    ]
    meas = [
        MeasureRecord(1, 1565.0, "2026-02-20 10:00:50", {"BC": "1"}, {"BC": 1.0}),
        MeasureRecord(2, 1650.0, "2026-02-20 10:02:15", {"BC": "2"}, {"BC": 2.0}),
        MeasureRecord(3, 1755.0, "2026-02-20 10:04:00", {"BC": "3"}, {"BC": 3.0}),
    ]
    res = MergeEngine.merge(meas, pos, ["BC"], options=EngineOptions(prefer_network=True), road_layer=vl)
    assert [r.location_method for r in res.records] == [
        "hmm_local_network",
        "turn_damped_pchip",
        "hmm_local_network",
    ]
    mid_e, _ = proj.to_metric(float(res.records[1].latitude), float(res.records[1].longitude))  # type: ignore[arg-type]
    assert mid_e == pytest.approx(550.0, abs=5.0)

    # Symmetric case starting right before the gap: (500,1) -> (600,1) -> (800,1)
    res_sym = MergeEngine.merge(meas[1:], pos[1:], ["BC"], options=EngineOptions(prefer_network=True), road_layer=vl)
    assert [r.location_method for r in res_sym.records] == ["turn_damped_pchip", "hmm_local_network"]

    # Coarse-accuracy GNSS (accuracy_m = 35m, 65m lateral offset) along connected Island A still snaps cleanly
    coarse_pos = [
        PositionRecord(1, 100.0, "2026-02-20 10:00:00", *proj.to_wgs84(50.0, 65.0), 35.0),
        PositionRecord(2, 200.0, "2026-02-20 10:01:40", *proj.to_wgs84(200.0, 65.0), 35.0),
        PositionRecord(3, 300.0, "2026-02-20 10:03:20", *proj.to_wgs84(350.0, 65.0), 35.0),
    ]
    coarse_meas = [
        MeasureRecord(1, 150.0, "2026-02-20 10:00:50", {"BC": "1"}, {"BC": 1.0}),
        MeasureRecord(2, 250.0, "2026-02-20 10:02:30", {"BC": "2"}, {"BC": 2.0}),
    ]
    res_coarse = MergeEngine.merge(
        coarse_meas,
        coarse_pos,
        ["BC"],
        options=EngineOptions(prefer_network=True, max_snap_distance_m=120.0),
        road_layer=vl,
    )
    assert [r.location_method for r in res_coarse.records] == ["hmm_local_network", "hmm_local_network"]


def test_osrm_corrupt_ok_payload_rejection_and_multi_anchor_route_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "osrm_adversarial_cache"
    monkeypatch.setenv("ENV_DATA_INTERPOLATOR_CACHE_DIR", str(cache_dir))
    proj = MetricProjector(45.0700, 7.6800)

    pts_wgs = [proj.to_wgs84(x_m, 0.0) for x_m in (0.0, 90.0, 180.0, 270.0)]
    pos4 = [
        PositionRecord(idx + 1, 1000.0 + 60.0 * idx, "1970-01-01 00:16:40", lat, lon, 6.0)
        for idx, (lat, lon) in enumerate(pts_wgs)
    ]
    meas3 = [
        MeasureRecord(idx + 1, 1030.0 + 60.0 * idx, "1970-01-01 00:17:10", {"BC": "5"}, {"BC": 5.0})
        for idx in range(3)
    ]

    corrupt_payloads = [
        {
            "code": "Ok",
            "tracepoints": [{"matchings_index": 0, "waypoint_index": 0}, {"matchings_index": 0, "waypoint_index": 1}],
            "matchings": [{"geometry": {"type": "LineString", "coordinates": [["not_float"], None]}, "legs": [{}]}],
        },
        {
            "code": "Ok",
            "routes": [{"geometry": {"type": "LineString", "coordinates": [[0.0, 0.0], [7.68, 45.07]]}, "legs": [{}]}],
        },
        {
            "code": "Ok",
            "routes": [{"geometry": {"type": "LineString", "coordinates": [[999.0, 999.0], [7.68, 45.07]]}}],
        },
        {
            "code": "Ok",
            "routes": [
                {
                    "geometry": {"type": "LineString", "coordinates": [[pts_wgs[0][1], pts_wgs[0][0]], [7.68]]},
                    "legs": [{"annotation": {"duration": ["bad"]}}],
                }
            ],
        },
    ]
    srv_state: dict[str, object] = {"mode": "corrupt", "corrupt_idx": 0}

    class _AdvOsrmHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed_u = urllib.parse.urlsplit(self.path)
            if srv_state["mode"] == "corrupt":
                c_idx = int(srv_state["corrupt_idx"]) % len(corrupt_payloads)  # type: ignore[arg-type]
                srv_state["corrupt_idx"] = c_idx + 1
                raw = json.dumps(corrupt_payloads[c_idx]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            # Multi-anchor /match/v1/ returns NoMatch; /route/v1/ succeeds per leg (F-CHAL2-03)
            if "/match/v1/" in parsed_u.path:
                raw = json.dumps({"code": "NoMatch"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            coord_part = parsed_u.path.rsplit("/", 1)[-1]
            pair_strs = coord_part.split(";")
            lon_a, lat_a = [float(x) for x in pair_strs[0].split(",")]
            lon_b, lat_b = [float(x) for x in pair_strs[1].split(",")]
            mid_lon = 0.5 * (lon_a + lon_b)
            mid_lat = 0.5 * (lat_a + lat_b) + 0.0002
            route_doc = {
                "code": "Ok",
                "routes": [
                    {
                        "duration": 60.0,
                        "distance": 95.0,
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[lon_a, lat_a], [mid_lon, mid_lat], [lon_b, lat_b]],
                        },
                        "legs": [
                            {
                                "duration": 60.0,
                                "distance": 95.0,
                                "annotation": {"duration": [30.0, 30.0], "distance": [47.5, 47.5]},
                            }
                        ],
                    }
                ],
            }
            raw = json.dumps(route_doc).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: object) -> None:
            _ = (fmt, args)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AdvOsrmHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url_root = f"http://127.0.0.1:{srv.server_address[1]}"

        # 1. Corrupt code=Ok payloads must NEVER crash MergeEngine and must NEVER enter osrm_cache.json
        res_bad = MergeEngine.merge(
            meas3[:1],
            pos4[:2],
            ["BC"],
            options=EngineOptions(interpolation_method="online_osrm_network", osrm_base_url=url_root),
        )
        assert res_bad.records[0].location_method == "turn_damped_pchip"
        cache_file = cache_dir / "osrm_cache.json"
        assert not cache_file.exists() or json.loads(cache_file.read_text(encoding="utf-8")) == {}

        # 2. Multi-anchor (4 fixes) run falls back from /match/v1/ NoMatch to /route/v1/ per leg!
        srv_state["mode"] = "route_fallback"
        res_fb = MergeEngine.merge(
            meas3,
            pos4,
            ["BC"],
            options=EngineOptions(interpolation_method="online_osrm_network", osrm_base_url=url_root),
        )
        assert [r.location_method for r in res_fb.records] == [
            "hmm_osrm_network",
            "hmm_osrm_network",
            "hmm_osrm_network",
        ]
        assert cache_file.exists()
        persisted = json.loads(cache_file.read_text(encoding="utf-8"))
        assert len(persisted) == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_osrm_partial_annotations_leg_counts_overflow_finiteness_and_poisoned_cache_scrub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = MetricProjector(45.0705, 7.6868)
    ll0 = LonLat(7.6868, 45.0705)
    ll1 = LonLat(7.6880, 45.0705)
    mv2 = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)

    # Direct ParameterizedRoute invariant checks
    with pytest.raises(ValueError):
        ParameterizedRoute(
            mv2,
            [ll0, ll1],
            np.array([50.0, 50.0]),
            np.array([40.0, 40.0]),
            1000.0,
            1080.0,
            "hmm_osrm_network",
            "walking",
            proj,
        )
    with pytest.raises(ValueError):
        ParameterizedRoute(
            mv2,
            [ll0],
            np.array([100.0]),
            np.array([80.0]),
            1000.0,
            1080.0,
            "hmm_osrm_network",
            "walking",
            proj,
        )
    with pytest.raises(ValueError):
        ParameterizedRoute(
            mv2,
            [ll0, ll1],
            np.array([float("inf")]),
            np.array([80.0]),
            1000.0,
            1080.0,
            "hmm_osrm_network",
            "walking",
            proj,
        )

    pts = [proj.to_wgs84(100.0 * i, 0.0) for i in range(6)]
    coords6 = [[pts[i][1], pts[i][0]] for i in range(6)]
    coords5 = coords6[:5]
    pos5 = [
        PositionRecord(i + 1, 1000.0 + 80.0 * i, "2026-02-20 10:00:00", pts[i][0], pts[i][1], 5.0)
        for i in range(5)
    ]
    meas4 = [
        MeasureRecord(i + 1, 1040.0 + 80.0 * i, "2026-02-20 10:00:40", {"BC": "1"}, {"BC": 1.0})
        for i in range(4)
    ]

    state = {"mode": "shifted_ann"}

    class _Chal2OsrmHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            m = state["mode"]
            if m == "shifted_ann":
                if "/match/v1/" not in self.path:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                raw = json.dumps(
                    {
                        "code": "Ok",
                        "tracepoints": [
                            {"matchings_index": 0, "waypoint_index": i, "location": coords5[i]}
                            for i in range(5)
                        ],
                        "matchings": [
                            {
                                "geometry": {"type": "LineString", "coordinates": coords5},
                                "legs": [
                                    {"duration": 80.0, "annotation": {"duration": [80.0], "distance": [100.0]}},
                                    {"duration": 80.0},
                                    {
                                        "duration": 80.0,
                                        "annotation": {"duration": [40.0, 40.0], "distance": [50.0, 50.0]},
                                    },
                                    {"duration": 80.0, "annotation": {"duration": [80.0], "distance": [100.0]}},
                                ],
                            }
                        ],
                    }
                ).encode("utf-8")
            elif m == "mismatched_legs":
                if "/match/v1/" not in self.path:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                raw = json.dumps(
                    {
                        "code": "Ok",
                        "tracepoints": [{"matchings_index": 0, "waypoint_index": i} for i in range(4)],
                        "matchings": [
                            {
                                "geometry": {"type": "LineString", "coordinates": coords5[:4]},
                                "legs": [{"duration": 80.0, "distance": 100.0}],
                            }
                        ],
                    }
                ).encode("utf-8")
            elif m == "overflow_weight":
                raw = (
                    '{"code":"Ok","routes":[{"geometry":{"type":"LineString","coordinates":'
                    f"[[{coords5[0][0]},{coords5[0][1]}],[{coords5[1][0]},{coords5[1][1]}]]"
                    '},"weight":1e500,"legs":[{"duration":10.0}]}]}'
                ).encode("utf-8")
            elif m == "partial_null_tp":
                if "/match/v1/" in self.path:
                    raw = json.dumps(
                        {
                            "code": "Ok",
                            "tracepoints": [
                                {"matchings_index": 0, "waypoint_index": 0, "location": coords6[0]},
                                {"matchings_index": 0, "waypoint_index": 1, "location": coords6[1]},
                                None,
                                {"matchings_index": 0, "waypoint_index": 2, "location": coords6[3]},
                                {"matchings_index": 0, "waypoint_index": 3, "location": coords6[4]},
                                {"matchings_index": 0, "waypoint_index": 4, "location": coords6[5]},
                            ],
                            "matchings": [
                                {
                                    "geometry": {
                                        "type": "LineString",
                                        "coordinates": [
                                            coords6[0],
                                            coords6[1],
                                            coords6[3],
                                            coords6[4],
                                            coords6[5],
                                        ],
                                    },
                                    "legs": [
                                        {"duration": 80.0, "annotation": {"duration": [80.0], "distance": [100.0]}},
                                        {"duration": 160.0, "annotation": {"duration": [160.0], "distance": [200.0]}},
                                        {"duration": 80.0, "annotation": {"duration": [80.0], "distance": [100.0]}},
                                        {"duration": 80.0, "annotation": {"duration": [80.0], "distance": [100.0]}},
                                    ],
                                }
                            ],
                        }
                    ).encode("utf-8")
                else:
                    coord_tail = urllib.parse.urlsplit(self.path).path.rsplit("/", 1)[-1]
                    p_strs = coord_tail.split(";")
                    la0, la1 = [float(x) for x in p_strs[0].split(",")]
                    lb0, lb1 = [float(x) for x in p_strs[1].split(",")]
                    raw = json.dumps(
                        {
                            "code": "Ok",
                            "routes": [
                                {
                                    "geometry": {"type": "LineString", "coordinates": [[la0, la1], [lb0, lb1]]},
                                    "legs": [{"duration": 80.0, "distance": 100.0}],
                                }
                            ],
                        }
                    ).encode("utf-8")
            else:
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: object) -> None:
            _ = (fmt, args)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Chal2OsrmHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"

    try:
        cdir = tmp_path / "chal2_cache"
        cfile = cdir / "osrm_cache.json"
        monkeypatch.setenv("ENV_DATA_INTERPOLATOR_CACHE_DIR", str(cdir))
        opts = EngineOptions(interpolation_method="online_osrm_network", osrm_base_url=base_url)

        # 1A: Partial leg annotations must NOT crash with IndexError and must NOT poison disk cache
        state["mode"] = "shifted_ann"
        res_1a = MergeEngine.merge(meas4, pos5, ["BC"], options=opts)
        assert [r.location_method for r in res_1a.records] == ["turn_damped_pchip"] * 4
        assert not cfile.exists() or json.loads(cfile.read_text(encoding="utf-8")) == {}

        # 1B: Mismatched legs count (1 leg for 4 tracepoints) must NOT fabricate hmm_osrm_network or cache
        state["mode"] = "mismatched_legs"
        res_1b = MergeEngine.merge(meas4[:3], pos5[:4], ["BC"], options=opts)
        assert [r.location_method for r in res_1b.records] == ["turn_damped_pchip"] * 3
        assert not cfile.exists() or json.loads(cfile.read_text(encoding="utf-8")) == {}

        # 1C: 1e500 auxiliary float overflow must NOT write Infinity into osrm_cache.json
        state["mode"] = "overflow_weight"
        res_1c = MergeEngine.merge(meas4[:1], pos5[:2], ["BC"], options=opts)
        assert [r.location_method for r in res_1c.records] == ["turn_damped_pchip"]
        assert not cfile.exists() or (
            "Infinity" not in cfile.read_text(encoding="utf-8")
            and json.loads(cfile.read_text(encoding="utf-8")) == {}
        )

        # 1D: Pre-poisoned osrm_cache.json must be scrubbed on disk even when server returns HTTP 503
        poison_dir = tmp_path / "cache_poison"
        poison_dir.mkdir(parents=True, exist_ok=True)
        pfile = poison_dir / "osrm_cache.json"
        pfile.write_text(
            json.dumps(
                {
                    "poison_entry": {
                        "code": "Ok",
                        "tracepoints": [
                            {"matchings_index": 0, "waypoint_index": 0},
                            {"matchings_index": 0, "waypoint_index": 1},
                        ],
                        "matchings": [
                            {
                                "geometry": {"type": "LineString", "coordinates": [["not_float"], None]},
                                "legs": [{}],
                            }
                        ],
                    }
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("ENV_DATA_INTERPOLATOR_CACHE_DIR", str(poison_dir))
        state["mode"] = "503"
        res_1d = MergeEngine.merge(meas4[:1], pos5[:2], ["BC"], options=opts)
        assert [r.location_method for r in res_1d.records] == ["turn_damped_pchip"]
        assert json.loads(pfile.read_text(encoding="utf-8")) == {}

        # 1E: Legitimate partial match (tracepoints[2] == None) still matches all legs cleanly
        valid_dir = tmp_path / "cache_partial_valid"
        monkeypatch.setenv("ENV_DATA_INTERPOLATOR_CACHE_DIR", str(valid_dir))
        state["mode"] = "partial_null_tp"
        pos6 = [
            PositionRecord(i + 1, 1000.0 + 80.0 * i, "2026-02-20 10:00:00", pts[i][0], pts[i][1], 5.0)
            for i in range(6)
        ]
        meas5 = [
            MeasureRecord(i + 1, 1040.0 + 80.0 * i, "2026-02-20 10:00:40", {"BC": "1"}, {"BC": 1.0})
            for i in range(5)
        ]
        res_1e = MergeEngine.merge(meas5, pos6, ["BC"], options=opts)
        assert [r.location_method for r in res_1e.records] == ["hmm_osrm_network"] * 5
    finally:
        srv.shutdown()
        srv.server_close()
