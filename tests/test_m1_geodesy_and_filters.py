# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 Unit & Integration Tests: Ellipsoidal Geodesy, Multipath Spike Gate & 5-Regime State Machine (F3, F4, F5)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys

import numpy as np
import pytest
from qgis.core import QgsApplication

from environmental_data_interpolator.core import (
    EngineOptions,
    LonLat,
    MeasureRecord,
    MergeEngine,
    PositionRecord,
    load_measures_csv,
    load_positions_file,
)
from environmental_data_interpolator.core.filters import (
    detect_stay_points,
    filter_multipath_outliers,
)
from environmental_data_interpolator.core.geodesy import (
    LocalMetricProjector,
    LocalTangentProjector,
    MetricProjector,
    detect_projected_epsg,
    ellipsoidal_distance_m,
    ellipsoidal_polyline_length_m,
    initial_azimuth_deg,
    polyline_length_m,
    project_geodesic,
    safe_azimuth_deg,
    split_antimeridian_linestring,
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


def test_wgs84_ellipsoidal_geodesy_and_safe_utm_polar_antimeridian() -> None:
    assert LocalTangentProjector is MetricProjector
    assert LocalMetricProjector is MetricProjector
    assert ellipsoidal_polyline_length_m is polyline_length_m

    # At 45.062 N (Turin), 0.1 deg longitude != 0.1 deg latitude (29.1% anisotropy)
    d_ew = ellipsoidal_distance_m(45.062, 7.600, 45.062, 7.700)
    d_ns = ellipsoidal_distance_m(45.062, 7.600, 45.162, 7.600)
    assert d_ew == pytest.approx(7878.8, abs=5.0)
    assert d_ns == pytest.approx(11113.5, abs=5.0)

    # Coincident bearing & IEEE-754 negative-zero wrap guard
    assert initial_azimuth_deg(45.062, 7.650, 45.062, 7.650) == 0.0
    assert safe_azimuth_deg(-1e-19, 1.0) == 0.0
    assert 0.0 <= safe_azimuth_deg(-1e-17, 1.0) < 360.0

    # Geodesic direct round-trip
    p_lat, p_lon = project_geodesic(45.062, 7.650, 1250.0, 63.5)
    assert ellipsoidal_distance_m(45.062, 7.650, p_lat, p_lon) == pytest.approx(1250.0, abs=1e-3)

    # Special UTM/UPS zones: Turin (32632), lon=180.0 (32660, NOT 32661!), Bergen Norway 32V (32632),
    # Svalbard 31X/33X/35X/37X, Arctic UPS 32661, Antarctic UPS 32761
    assert detect_projected_epsg([(45.062, 7.650)]) == 32632
    assert detect_projected_epsg([(10.0, 180.0)]) == 32660
    assert detect_projected_epsg([(60.39, 5.32)]) == 32632   # Norway 32V (5.32E would naively be 31)
    assert detect_projected_epsg([(78.22, 15.63)]) == 32633  # Svalbard Longyearbyen 33X
    assert detect_projected_epsg([(78.00, 25.00)]) == 32635  # Svalbard 35X
    assert detect_projected_epsg([(78.00, 36.00)]) == 32637  # Svalbard 37X
    assert detect_projected_epsg([(86.00, 15.00)]) == 32661  # North Polar UPS
    assert detect_projected_epsg([(-85.00, 15.00)]) == 32761  # South Polar UPS

    # Antimeridian continuity across +179.95 E -> -179.95 W
    anti_coords = [(0.0, 179.95), (0.0, -179.95)]
    proj = MetricProjector.from_coordinates(anti_coords)
    en = proj.to_metric_many([0.0, 0.0], [179.95, -179.95])
    d_metric = float(np.hypot(*(en[1] - en[0])))
    d_geo = ellipsoidal_distance_m(0.0, 179.95, 0.0, -179.95)
    assert d_metric == pytest.approx(d_geo, abs=0.05)

    lats_back, lons_back = proj.to_wgs84_many(en)
    assert lats_back[0] == pytest.approx(0.0, abs=1e-6)
    assert lons_back[0] == pytest.approx(179.95, abs=1e-6)
    assert lons_back[1] == pytest.approx(-179.95, abs=1e-6)


def test_turin_multipath_spike_filter_preserves_metro_corridor() -> None:
    positions = load_positions_file(SAMPLE_DIR / "user_positions_20260219_20260226_1.csv")
    proj = MetricProjector.from_positions(positions)
    en = proj.to_metric_many([p.latitude for p in positions], [p.longitude for p in positions])
    clean, outliers, keep = filter_multipath_outliers(positions, en, EngineOptions())

    assert len(positions) == 1666
    assert 200 <= len(outliers) <= 300
    assert len(clean) + len(outliers) == 1666
    assert all(o.is_outlier and o.outlier_reason.startswith("multipath_outlier:") for o in outliers)
    # Metro Line 1 high-speed departures (idx 722->723 at 45.2 m/s & idx 970->971 at 43.8 m/s) MUST survive!
    assert bool(keep[722]) is True
    assert bool(keep[723]) is True
    assert bool(keep[970]) is True
    assert bool(keep[971]) is True


def test_stay_point_m_estimator_and_five_regime_state_machine() -> None:
    measures, fields, _ = load_measures_csv(SAMPLE_DIR / "user_measures_20260219_20260226_1.csv")
    positions = load_positions_file(SAMPLE_DIR / "user_positions_20260219_20260226_1.csv")

    res = MergeEngine.merge(measures, positions, fields)
    rc = res.diagnostics.regime_counts
    assert rc.get("exact_match", 0) > 100
    assert rc.get("dwell_hold", 0) > 800
    assert rc.get("transit_interpolated", 0) > 400
    assert rc.get("boundary_hold", 0) > 0
    assert rc.get("unresolved_gap", 0) > 4500

    # Zero unresolved records may fabricate coordinates when allow_coarse_long_gap_hold=False
    for rec in res.records:
        assert rec.session_id >= 1
        assert 0.0 <= rec.azimuth_deg < 360.0
        if rec.regime == "unresolved_gap":
            assert rec.latitude is None
            assert rec.longitude is None
            assert rec.confidence_score == 0
            assert rec.uncertainty_radius_95_m is None
            assert rec.sigma_along_m is None
            assert rec.sigma_cross_m is None
            assert rec.location_method == "unresolved"
        else:
            assert rec.latitude is not None and rec.longitude is not None
            assert 1 <= rec.confidence_score <= 100
            assert rec.uncertainty_radius_95_m is not None and rec.uncertainty_radius_95_m > 0.0

    # Rapid transit (>40 m/s Metro Line 1) must be classified as rapid_transit, never crashing or dropping to unknown
    assert res.diagnostics.mode_counts.get("rapid_transit", 0) >= 2


def test_utc_midnight_continuity_and_coarse_long_gap_opt_in() -> None:
    # Continuous walk across 23:59:30 UTC -> 00:00:30 UTC must stay in session_id == 1 (F-05 fix)
    t_mid = 1771632000.0  # 2026-02-21 00:00:00 UTC
    pos = [
        PositionRecord(1, t_mid - 30.0, "2026-02-20 23:59:30", 45.0700, 7.6800, 5.0),
        PositionRecord(2, t_mid + 30.0, "2026-02-21 00:00:30", 45.0706, 7.6808, 5.0),
        PositionRecord(3, t_mid + 7200.0, "2026-02-21 02:00:00", 45.1200, 7.7200, 5.0),
    ]
    meas = [
        MeasureRecord(1, t_mid, "2026-02-21 00:00:00", {"PM2.5": "10"}, {"PM2.5": 10.0}),
        MeasureRecord(2, t_mid + 3600.0, "2026-02-21 01:00:00", {"PM2.5": "15"}, {"PM2.5": 15.0}),
    ]
    res_strict = MergeEngine.merge(meas, pos, ["PM2.5"], EngineOptions(allow_coarse_long_gap_hold=False))
    assert res_strict.records[0].regime == "transit_interpolated"
    assert res_strict.records[0].session_id == 1
    assert res_strict.records[1].regime == "unresolved_gap"
    assert res_strict.records[1].latitude is None

    res_coarse = MergeEngine.merge(meas, pos, ["PM2.5"], EngineOptions(allow_coarse_long_gap_hold=True))
    assert res_coarse.records[1].regime == "boundary_hold"
    assert res_coarse.records[1].location_method == "boundary_anchor_hold"
    assert res_coarse.records[1].latitude is not None
    assert res_coarse.records[1].notes == "coarse_long_gap_hold"
    assert res_coarse.records[1].confidence_score < 20


def test_single_anchor_and_all_outlier_guard() -> None:
    proj = MetricProjector(45.07, 7.68)
    # 3 anchors where middle jumps 5km and back in 10s
    pos = [
        PositionRecord(1, 100.0, "1970-01-01 00:01:40", 45.0700, 7.6800, 5.0),
        PositionRecord(2, 105.0, "1970-01-01 00:01:45", 45.1150, 7.6800, 40.0),
        PositionRecord(3, 110.0, "1970-01-01 00:01:50", 45.0701, 7.6801, 5.0),
    ]
    en = proj.to_metric_many([p.latitude for p in pos], [p.longitude for p in pos])
    clean, flagged, _ = filter_multipath_outliers(pos, en, EngineOptions())
    assert len(clean) == 2
    assert len(flagged) == 1
    assert flagged[0].source_row == 2

    clusters_arr, clusters_dict = detect_stay_points(clean[:1], en[:1], proj, EngineOptions())
    assert len(clusters_arr) == 1
    assert len(clusters_dict) == 0
    assert LonLat(7.68, 45.07).lon == pytest.approx(7.68)


def test_supersonic_multi_spike_cold_start_and_mach_star_burst_gate() -> None:
    proj = MetricProjector(45.0700, 7.6800)

    # 1. MetricProjector batch coordinate bounds guard (F-CHAL2 Caveat #2)
    with pytest.raises(ValueError):
        proj.forward_many([45.07, 999.0], [7.68, 7.69])
    with pytest.raises(ValueError):
        proj.inverse_many([0.0, float("nan")], [0.0, 10.0])

    # 2. L-shaped 2-spike cold-start (5,000 m/s then 1,250 m/s at 90 deg) before 1.4 m/s walk (F-CHAL1-06)
    l_pts_en = [
        (-10000.0, 10000.0, 1000.0),
        (0.0, 10000.0, 1002.0),
        (0.0, 0.0, 1010.0),
        (0.0, 14.0, 1020.0),
        (0.0, 28.0, 1030.0),
    ]
    l_pos = []
    for idx, (e_m, n_m, ts_val) in enumerate(l_pts_en, start=1):
        lat, lon = proj.to_wgs84(e_m, n_m)
        l_pos.append(PositionRecord(idx, ts_val, "1970-01-01 00:16:40", lat, lon, 12.0))
    l_en = proj.to_metric_many([p.latitude for p in l_pos], [p.longitude for p in l_pos])
    clean_l, flagged_l, keep_l = filter_multipath_outliers(l_pos, l_en, EngineOptions())
    assert [bool(x) for x in keep_l] == [False, False, True, True, True]
    assert len(clean_l) == 3
    assert len(flagged_l) == 2

    # 3. 100%-spike star-burst (12 points jumping 10-25 km every 5s, 335-5,000 m/s) -> clean_positions == []
    burst_pos = []
    for idx in range(12):
        angle = idx * 2.35
        radius_m = 12000.0 + 1000.0 * (idx % 4)
        e_m = radius_m * float(np.cos(angle))
        n_m = radius_m * float(np.sin(angle))
        lat, lon = proj.to_wgs84(e_m, n_m)
        burst_pos.append(PositionRecord(idx + 1, 2000.0 + 5.0 * idx, "1970-01-01 00:33:20", lat, lon, 25.0))
    burst_meas = [
        MeasureRecord(1, 2005.0, "1970-01-01 00:33:25", {"pm25": "12.0"}, {"pm25": 12.0}),
        MeasureRecord(2, 2030.0, "1970-01-01 00:33:50", {"pm25": "14.0"}, {"pm25": 14.0}),
    ]
    res_burst = MergeEngine.merge(burst_meas, burst_pos, ["pm25"])
    assert res_burst.clean_positions == []
    assert len(res_burst.flagged_outliers) == 12
    assert res_burst.segments == []
    for rec in res_burst.records:
        assert rec.regime == "unresolved_gap"
        assert rec.location_method == "unresolved"
        assert rec.latitude is None and rec.longitude is None
        assert rec.confidence_score == 0

    # 4. Exact Turin benchmark invariance (284 outliers, Metro Line 1 legs preserved)
    turin_pos = load_positions_file(SAMPLE_DIR / "user_positions_20260219_20260226_1.csv")
    t_proj = MetricProjector.from_positions(turin_pos)
    t_en = t_proj.to_metric_many([p.latitude for p in turin_pos], [p.longitude for p in turin_pos])
    t_clean, t_outliers, t_keep = filter_multipath_outliers(turin_pos, t_en, EngineOptions())
    assert len(t_outliers) == 284
    assert len(t_clean) == 1382
    assert bool(t_keep[722]) and bool(t_keep[723]) and bool(t_keep[970]) and bool(t_keep[971])


def test_mid_trajectory_multi_fix_supersonic_glitch_peeling_preserves_clean_segments() -> None:
    proj = MetricProjector(45.0700, 7.6800)
    opts = EngineOptions()

    # 1. [Walk1(60), WiFi(2), Walk2(48)] -> clean=108, flagged=2
    pos_w1, rid = [], 1
    for i in range(60):
        lat, lon = proj.to_wgs84(0.0, i * 14.0)
        pos_w1.append(PositionRecord(rid, 1000.0 + i * 10.0, "1970-01-01 00:16:40", lat, lon, 6.0))
        rid += 1
    for se, sn, st in [(3500.0, 5000.0, 1595.0), (3502.0, 5003.0, 1600.0)]:
        lat, lon = proj.to_wgs84(se, sn)
        pos_w1.append(PositionRecord(rid, st, "1970-01-01 00:26:35", lat, lon, 25.0))
        rid += 1
    for i in range(60, 108):
        lat, lon = proj.to_wgs84(0.0, i * 14.0)
        pos_w1.append(PositionRecord(rid, 1000.0 + i * 10.0, "1970-01-01 00:26:40", lat, lon, 6.0))
        rid += 1
    en_w1 = proj.to_metric_many([p.latitude for p in pos_w1], [p.longitude for p in pos_w1])
    clean_1, flagged_1, _ = filter_multipath_outliers(pos_w1, en_w1, opts)
    assert len(clean_1) == 108
    assert len(flagged_1) == 2
    assert [p.source_row for p in flagged_1] == [61, 62]

    # 2. [Walk1(20), CellA(2), Walk2(30), CellB(2), Walk3(25)] -> clean=75, flagged=4
    pos_w2, rid = [], 1
    for i in range(20):
        lat, lon = proj.to_wgs84(0.0, i * 14.0)
        pos_w2.append(PositionRecord(rid, 1000.0 + i * 10.0, "1970-01-01 00:16:40", lat, lon, 6.0))
        rid += 1
    for se, sn, st in [(4200.0, 5100.0, 1194.0), (4203.0, 5102.0, 1197.0)]:
        lat, lon = proj.to_wgs84(se, sn)
        pos_w2.append(PositionRecord(rid, st, "1970-01-01 00:19:54", lat, lon, 25.0))
        rid += 1
    for i in range(20, 50):
        lat, lon = proj.to_wgs84(0.0, i * 14.0)
        pos_w2.append(PositionRecord(rid, 1000.0 + i * 10.0, "1970-01-01 00:20:00", lat, lon, 6.0))
        rid += 1
    for se, sn, st in [(-3800.0, -4400.0, 1494.0), (-3802.0, -4398.0, 1497.0)]:
        lat, lon = proj.to_wgs84(se, sn)
        pos_w2.append(PositionRecord(rid, st, "1970-01-01 00:24:54", lat, lon, 25.0))
        rid += 1
    for i in range(50, 75):
        lat, lon = proj.to_wgs84(0.0, i * 14.0)
        pos_w2.append(PositionRecord(rid, 1000.0 + i * 10.0, "1970-01-01 00:25:00", lat, lon, 6.0))
        rid += 1
    en_w2 = proj.to_metric_many([p.latitude for p in pos_w2], [p.longitude for p in pos_w2])
    clean_2, flagged_2, _ = filter_multipath_outliers(pos_w2, en_w2, opts)
    assert len(clean_2) == 75
    assert len(flagged_2) == 4

    # 3. [Walk1(2), Cell(3), Walk2(2)] -> clean=4, flagged=3 via cross-jump mutual corroboration
    pts_w3 = [
        (0.0, 0.0, 1000.0, 6.0),
        (0.0, 14.0, 1010.0, 6.0),
        (3500.0, 5000.0, 1015.0, 25.0),
        (3502.0, 5002.0, 1020.0, 25.0),
        (3503.0, 5004.0, 1025.0, 25.0),
        (0.0, 42.0, 1030.0, 6.0),
        (0.0, 56.0, 1040.0, 6.0),
    ]
    pos_w3 = [
        PositionRecord(idx, ts_v, "1970-01-01 00:16:40", *proj.to_wgs84(e_m, n_m), acc)
        for idx, (e_m, n_m, ts_v, acc) in enumerate(pts_w3, start=1)
    ]
    en_w3 = proj.to_metric_many([p.latitude for p in pos_w3], [p.longitude for p in pos_w3])
    clean_3, flagged_3, _ = filter_multipath_outliers(pos_w3, en_w3, opts)
    assert len(clean_3) == 4
    assert len(flagged_3) == 3
    assert [p.source_row for p in flagged_3] == [3, 4, 5]

    # 4. 3-spike trailing burst and 3-point & 140-point (>128) 100%-spike Mach star-bursts
    trail_pts = [(0.0, i * 14.0, 1000.0 + i * 10.0) for i in range(10)] + [
        (6000.0, 0.0, 1094.0),
        (0.0, 8000.0, 1097.0),
        (-7000.0, -5000.0, 1100.0),
    ]
    pos_trail = [
        PositionRecord(idx, ts_v, "1970-01-01 00:16:40", *proj.to_wgs84(e_m, n_m), 8.0)
        for idx, (e_m, n_m, ts_v) in enumerate(trail_pts, start=1)
    ]
    en_trail = proj.to_metric_many([p.latitude for p in pos_trail], [p.longitude for p in pos_trail])
    clean_tr, flagged_tr, _ = filter_multipath_outliers(pos_trail, en_trail, opts)
    assert len(clean_tr) == 10
    assert len(flagged_tr) == 3

    for n_burst in (3, 140):
        b_pos = []
        for idx in range(n_burst):
            e_m = idx * 600.0
            n_m = float((idx % 2) * 8000.0)
            lat, lon = proj.to_wgs84(e_m, n_m)
            b_pos.append(PositionRecord(idx + 1, 3000.0 + 5.0 * idx, "1970-01-01 00:50:00", lat, lon, 25.0))
        b_en = proj.to_metric_many([p.latitude for p in b_pos], [p.longitude for p in b_pos])
        b_clean, b_flagged, _ = filter_multipath_outliers(b_pos, b_en, opts)
        assert b_clean == []
        assert len(b_flagged) == n_burst

    # Non-reversing 90-deg 140-point (>128) Mach staircase spanning 695s (>600s) -> clean == []
    stair_pos = []
    for idx in range(140):
        e_m = float((idx // 2) * 1500.0)
        n_m = float(((idx + 1) // 2) * 1500.0)
        lat, lon = proj.to_wgs84(e_m, n_m)
        stair_pos.append(PositionRecord(idx + 1, 4000.0 + 5.0 * idx, "1970-01-01 01:06:40", lat, lon, 25.0))
    stair_en = proj.to_metric_many([p.latitude for p in stair_pos], [p.longitude for p in stair_pos])
    stair_clean, stair_flagged, _ = filter_multipath_outliers(stair_pos, stair_en, opts)
    assert stair_clean == []
    assert len(stair_flagged) == 140


def test_corroboration_tie_breaking_and_long_multi_glitch_chains() -> None:
    proj = MetricProjector(48.2082, 16.3738)
    opts = EngineOptions()

    def _build_pos(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        return [
            PositionRecord(idx, ts_v, "2025-06-15 10:00:00", *proj.to_wgs84(e_m, n_m), acc)
            for idx, (e_m, n_m, ts_v, acc) in enumerate(spec, start=1)
        ]

    # 1. F-CHAL1-IT3-01a: [Walk1(3, acc=6m), Cell(6, acc=40m), Walk2(3, acc=6m)] + MergeEngine check
    pos_tie = _build_pos(
        [(0.0, i * 14.0, 2000.0 + i * 10.0, 6.0) for i in range(3)]
        + [(4500.0 + k, 5200.0 + k, 2025.0 + k * 5.0, 40.0) for k in range(6)]
        + [(0.0, (i + 6) * 14.0, 2060.0 + i * 10.0, 6.0) for i in range(3)]
    )
    en_tie = proj.to_metric_many([p.latitude for p in pos_tie], [p.longitude for p in pos_tie])
    clean_tie, flagged_tie, _ = filter_multipath_outliers(pos_tie, en_tie, opts)
    assert [p.source_row for p in clean_tie] == [1, 2, 3, 10, 11, 12]
    assert [p.source_row for p in flagged_tie] == [4, 5, 6, 7, 8, 9]

    meas_mid = [MeasureRecord(1, 2040.0, "2025-06-15 10:34:00", {"PM25": "11.0"}, {"PM25": 11.0})]
    res_tie = MergeEngine.merge(meas_mid, pos_tie, ["PM25"], opts)
    exp_lat, exp_lon = proj.to_wgs84(0.0, 56.0)
    assert res_tie.records[0].latitude is not None and res_tie.records[0].longitude is not None
    err_m = ellipsoidal_distance_m(res_tie.records[0].latitude, res_tie.records[0].longitude, exp_lat, exp_lon)
    assert err_m < 5.0

    # 2. F-CHAL1-IT3-01b: [Cell(4, acc=50m, dur=30.99s), Walk(4, acc=5m, dur=30.0s)] & [TowerA1(3), Walk(6), TowerA2(3)]
    pos_acc_tie = _build_pos(
        [(4500.0 + 0.5 * k, 5200.0, 3000.0 + k * 10.33, 50.0) for k in range(4)]
        + [(0.0, i * 14.0, 3040.0 + i * 10.0, 5.0) for i in range(4)]
    )
    en_acc_tie = proj.to_metric_many([p.latitude for p in pos_acc_tie], [p.longitude for p in pos_acc_tie])
    clean_acc_tie, _, _ = filter_multipath_outliers(pos_acc_tie, en_acc_tie, opts)
    assert [p.source_row for p in clean_acc_tie] == [5, 6, 7, 8]

    pos_rev = _build_pos(
        [(4500.0 + k, 5200.0, 4000.0 + k * 5.0, 40.0) for k in range(3)]
        + [(0.0, i * 14.0, 4020.0 + i * 20.0, 6.0) for i in range(6)]
        + [(4500.0 + k, 5202.0, 4125.0 + k * 5.0, 40.0) for k in range(3)]
    )
    en_rev = proj.to_metric_many([p.latitude for p in pos_rev], [p.longitude for p in pos_rev])
    clean_rev, _, _ = filter_multipath_outliers(pos_rev, en_rev, opts)
    assert [p.source_row for p in clean_rev] == [4, 5, 6, 7, 8, 9]

    # 3. F-CHAL1-IT3-02: >1800s multi-glitch chain + 400-pt & 2200-pt pure Mach bursts
    pos_chain = _build_pos(
        [(480000.0 + k, 0.0, 5000.0 + k * 5.0, 50.0) for k in range(4)]
        + [(0.0, 0.0, 5600.0, 5.0), (0.0, 600.0, 6200.0, 5.0), (0.0, 1200.0, 6800.0, 5.0)]
        + [(28000.0, 28000.0, 6850.0, 35.0), (28002.0, 28002.0, 6855.0, 35.0)]
        + [(0.0, 1500.0, 7100.0, 5.0), (0.0, 1800.0, 7400.0, 5.0)]
    )
    en_chain = proj.to_metric_many([p.latitude for p in pos_chain], [p.longitude for p in pos_chain])
    clean_chain, flagged_chain, _ = filter_multipath_outliers(pos_chain, en_chain, opts)
    assert [p.source_row for p in clean_chain] == [5, 6, 7, 10, 11]
    assert [p.source_row for p in flagged_chain] == [1, 2, 3, 4, 8, 9]
    res_chain = MergeEngine.merge(
        [MeasureRecord(1, 5900.0, "2025-06-15 11:38:20", {"PM25": "9.0"}, {"PM25": 9.0})],
        pos_chain,
        ["PM25"],
        opts,
    )
    assert res_chain.records[0].regime == "transit_interpolated"
    assert res_chain.records[0].latitude is not None

    for n_mach in (400, 2200):
        pos_mach = _build_pos(
            [((i // 2) * 1600.0, ((i + 1) // 2) * 1600.0, 8000.0 + 5.0 * i, 25.0) for i in range(n_mach)]
        )
        en_mach = proj.to_metric_many([p.latitude for p in pos_mach], [p.longitude for p in pos_mach])
        clean_m, flagged_m, _ = filter_multipath_outliers(pos_mach, en_mach, opts)
        assert clean_m == []
        assert len(flagged_m) == n_mach


def test_mach_burst_endpoint_dilution_and_singleton_clean_anchor_preservation() -> None:
    proj = MetricProjector(59.3293, 18.0686)
    opts = EngineOptions()

    def _build_pos(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        return [
            PositionRecord(idx, ts_v, "2025-07-01 08:00:00", *proj.to_wgs84(e_m, n_m), acc)
            for idx, (e_m, n_m, ts_v, acc) in enumerate(spec, start=1)
        ]

    # 1. F-CHAL1-IT3-03: Cold-start & trailing 300-pt Mach staircases + MergeEngine unresolved_gap verification
    pos_cold = _build_pos(
        [(5200.0 + (i // 2) * 1500.0, 5200.0 + ((i + 1) // 2) * 1500.0, 10000.0 + i * 5.0, 25.0) for i in range(300)]
        + [(0.0, j * 14.0, 11500.0 + j * 10.0, 5.0) for j in range(20)]
    )
    res_cold = MergeEngine.merge(
        [
            MeasureRecord(1, 10750.0, "2025-07-01 08:12:30", {"PM10": "18.0"}, {"PM10": 18.0}),
            MeasureRecord(2, 11550.0, "2025-07-01 08:25:50", {"PM10": "12.0"}, {"PM10": 12.0}),
        ],
        pos_cold,
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_cold.clean_positions] == list(range(301, 321))
    assert res_cold.records[0].regime == "unresolved_gap"
    assert res_cold.records[0].latitude is None and res_cold.records[0].longitude is None
    assert res_cold.records[1].regime == "exact_match"

    pos_trail = _build_pos(
        [(0.0, j * 14.0, 20000.0 + j * 10.0, 5.0) for j in range(20)]
        + [(5200.0 + (i // 2) * 1500.0, 5200.0 + ((i + 1) // 2) * 1500.0, 20200.0 + i * 5.0, 25.0) for i in range(300)]
    )
    en_trail = proj.to_metric_many([p.latitude for p in pos_trail], [p.longitude for p in pos_trail])
    clean_trail, flagged_trail, _ = filter_multipath_outliers(pos_trail, en_trail, opts)
    assert [p.source_row for p in clean_trail] == list(range(1, 21))
    assert len(flagged_trail) == 300

    # 2. F-CHAL1-IT3-04: Walk0, WalkEnd, WalkMid adjacent to 2-fix locks, and 700s indoor gap + [CleanFix, SpikeFix]
    pos_w0 = _build_pos(
        [(0.0, 0.0, 30000.0, 5.0)]
        + [(3800.0, 4900.0, 30005.0, 35.0), (3802.0, 4902.0, 30010.0, 35.0)]
        + [(0.0, (j + 2) * 14.0, 30020.0 + j * 10.0, 5.0) for j in range(40)]
    )
    _, f_w0, _ = filter_multipath_outliers(
        pos_w0, proj.to_metric_many([p.latitude for p in pos_w0], [p.longitude for p in pos_w0]), opts
    )
    assert [p.source_row for p in f_w0] == [2, 3]

    pos_we = _build_pos(
        [(0.0, j * 14.0, 31000.0 + j * 10.0, 5.0) for j in range(40)]
        + [(3800.0, 4900.0, 31394.0, 35.0), (3802.0, 4902.0, 31398.0, 35.0)]
        + [(0.0, 41 * 14.0, 31410.0, 5.0)]
    )
    _, f_we, _ = filter_multipath_outliers(
        pos_we, proj.to_metric_many([p.latitude for p in pos_we], [p.longitude for p in pos_we]), opts
    )
    assert [p.source_row for p in f_we] == [41, 42]

    pos_wm = _build_pos(
        [(0.0, j * 14.0, 32000.0 + j * 10.0, 5.0) for j in range(30)]
        + [(3800.0, 4900.0, 32295.0, 35.0), (3802.0, 4902.0, 32300.0, 35.0)]
        + [(0.0, 31 * 14.0, 32310.0, 5.0)]
        + [(-3800.0, -4900.0, 32315.0, 35.0), (-3802.0, -4902.0, 32320.0, 35.0)]
        + [(0.0, (33 + j) * 14.0, 32330.0 + j * 10.0, 5.0) for j in range(30)]
    )
    c_wm, f_wm, _ = filter_multipath_outliers(
        pos_wm, proj.to_metric_many([p.latitude for p in pos_wm], [p.longitude for p in pos_wm]), opts
    )
    assert len(c_wm) == 61
    assert [p.source_row for p in f_wm] == [31, 32, 34, 35]

    pos_gap = _build_pos(
        [(0.0, j * 14.0, 34000.0 + j * 10.0, 5.0) for j in range(10)]
        + [(0.0, 1106.0, 34790.0, 5.0), (5100.0, 6200.0, 34795.0, 50.0)]
    )
    c_gap, f_gap, _ = filter_multipath_outliers(
        pos_gap, proj.to_metric_many([p.latitude for p in pos_gap], [p.longitude for p in pos_gap]), opts
    )
    assert len(c_gap) == 11
    assert [p.source_row for p in f_gap] == [12]


def test_intercity_flight_glitches_bounded_star_bursts_and_metro_entry_invariants() -> None:
    proj = MetricProjector(40.4168, -3.7038)
    opts = EngineOptions()

    def _build_pos(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        return [
            PositionRecord(idx, ts_v, "2024-09-12 09:00:00", *proj.to_wgs84(e_m, n_m), acc)
            for idx, (e_m, n_m, ts_v, acc) in enumerate(spec, start=1)
        ]

    # 1. Multi-hour inter-city flight (7,200s, ~1,030km, ~143 m/s > 90 m/s) with 5 mid-flight glitches (dt=1200s)
    city_a = [(40.4168 + i * 0.00013, -3.7038, 1000.0 + i * 10.0, 5.0) for i in range(25)]
    city_b = [(46.2044 + i * 0.00013, 6.1432, 8440.0 + i * 10.0, 5.0) for i in range(25)]
    mid_flight = [
        (40.4168 + (k / 6.0) * 5.7876, -3.7038 + (k / 6.0) * 9.8470, 1240.0 + k * 1200.0, 35.0)
        for k in range(1, 6)
    ]
    pos_flight = [
        PositionRecord(idx, ts_v, "2024-09-12 09:00:00", lat_v, lon_v, acc_v)
        for idx, (lat_v, lon_v, ts_v, acc_v) in enumerate(city_a + mid_flight + city_b, start=1)
    ]
    meas_flight = [
        MeasureRecord(1, 1110.0, "2024-09-12 09:18:30", {"PM25": "11.0"}, {"PM25": 11.0}),
        MeasureRecord(2, 4840.0, "2024-09-12 10:20:40", {"PM25": "7.0"}, {"PM25": 7.0}),
        MeasureRecord(3, 8550.0, "2024-09-12 11:22:30", {"PM25": "14.0"}, {"PM25": 14.0}),
    ]
    res_flight = MergeEngine.merge(meas_flight, pos_flight, ["PM25"], opts)
    assert len(res_flight.clean_positions) == 50
    assert sum(1 for p in res_flight.clean_positions if p.source_row <= 25) == 25
    assert sum(1 for p in res_flight.clean_positions if p.source_row >= 31) == 25
    assert [r.regime for r in res_flight.records] == ["exact_match", "unresolved_gap", "exact_match"]
    assert res_flight.records[1].latitude is None and res_flight.records[1].longitude is None

    # Asymmetric 1-glitch mid-flight check
    pos_asym_flight = _build_pos(
        [(0.0, i * 14.0, 1000.0 + i * 10.0, 5.0) for i in range(25)]
        + [(0.0, 470000.0, 2900.0, 40.0)]
        + [(0.0, 575000.0 + i * 14.0, 4600.0 + i * 10.0, 5.0) for i in range(25)]
    )
    c_af, f_af, _ = filter_multipath_outliers(
        pos_asym_flight,
        proj.to_metric_many([p.latitude for p in pos_asym_flight], [p.longitude for p in pos_asym_flight]),
        opts,
    )
    assert len(c_af) == 50
    assert [p.source_row for p in f_af] == [26]

    # 2. Bounded-radius 300-pt Mach star-bursts (cold-start, trailing, pure) & 600-pt spiral storm
    star_spec = [
        (
            (8500.0 + (i % 5) * 1400.0) * math.cos(i * 2.39996),
            (8500.0 + (i % 5) * 1400.0) * math.sin(i * 2.39996),
            2000.0 + i * 5.0,
            25.0,
        )
        for i in range(300)
    ]
    pos_star_cold = _build_pos(star_spec + [(0.0, j * 14.0, 3500.0 + j * 10.0, 5.0) for j in range(20)])
    res_star_cold = MergeEngine.merge(
        [MeasureRecord(1, 2750.0, "2024-09-12 09:45:50", {"PM10": "9.0"}, {"PM10": 9.0})],
        pos_star_cold,
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_star_cold.clean_positions] == list(range(301, 321))
    assert res_star_cold.records[0].regime == "unresolved_gap"
    assert res_star_cold.records[0].latitude is None

    pos_star_trail = _build_pos(
        [(0.0, j * 14.0, 1000.0 + j * 10.0, 5.0) for j in range(20)]
        + [
            (
                (8500.0 + (i % 5) * 1400.0) * math.cos(i * 2.39996),
                (8500.0 + (i % 5) * 1400.0) * math.sin(i * 2.39996),
                1200.0 + i * 5.0,
                25.0,
            )
            for i in range(300)
        ]
    )
    res_star_trail = MergeEngine.merge(
        [MeasureRecord(1, 1950.0, "2024-09-12 09:32:30", {"PM10": "9.0"}, {"PM10": 9.0})],
        pos_star_trail,
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_star_trail.clean_positions] == list(range(1, 21))
    assert res_star_trail.records[0].regime == "unresolved_gap"

    pos_star_pure = pos_star_cold[:300]
    c_spure, f_spure, _ = filter_multipath_outliers(
        pos_star_pure,
        proj.to_metric_many([p.latitude for p in pos_star_pure], [p.longitude for p in pos_star_pure]),
        opts,
    )
    assert c_spure == [] and len(f_spure) == 300

    pos_spiral = _build_pos(
        [
            (
                (14000.0 + 190.0 * i) * math.cos(i * 2.39996),
                (14000.0 + 190.0 * i) * math.sin(i * 2.39996),
                1000.0 + i * 2.0,
                25.0,
            )
            for i in range(600)
        ]
        + [(0.0, j * 14.0, 2210.0 + j * 10.0, 5.0) for j in range(25)]
    )
    c_spir, _, _ = filter_multipath_outliers(
        pos_spiral,
        proj.to_metric_many([p.latitude for p in pos_spiral], [p.longitude for p in pos_spiral]),
        opts,
    )
    assert [p.source_row for p in c_spir] == list(range(601, 626))

    # 3. Single-fix Metro station entry/exit spikes, 2-fix tunnel lock, Spike70mps, & equal-8m tower lock
    pos_metro_in = _build_pos(
        [(0.0, 0.0, 1000.0, 5.0), (2600.0, 2200.0, 1015.0, 45.0)]
        + [(0.0, 4500.0 + j * 14.0, 1300.0 + j * 10.0, 5.0) for j in range(20)]
    )
    c_mi, f_mi, _ = filter_multipath_outliers(
        pos_metro_in,
        proj.to_metric_many([p.latitude for p in pos_metro_in], [p.longitude for p in pos_metro_in]),
        opts,
    )
    assert len(c_mi) == 21 and [p.source_row for p in f_mi] == [2]

    pos_metro_out = _build_pos(
        [(0.0, j * 14.0, 1000.0 + j * 10.0, 5.0) for j in range(20)]
        + [(2600.0, 2500.0, 1475.0, 45.0), (0.0, 4766.0, 1490.0, 5.0)]
    )
    _, f_mo, _ = filter_multipath_outliers(
        pos_metro_out,
        proj.to_metric_many([p.latitude for p in pos_metro_out], [p.longitude for p in pos_metro_out]),
        opts,
    )
    assert [p.source_row for p in f_mo] == [21]

    pos_metro_lock = _build_pos(
        [(0.0, 0.0, 1000.0, 5.0), (14500.0, 2200.0, 1140.0, 45.0), (14502.0, 2202.0, 1145.0, 45.0)]
        + [(0.0, 4500.0 + j * 14.0, 1300.0 + j * 10.0, 5.0) for j in range(20)]
    )
    c_ml, f_ml, _ = filter_multipath_outliers(
        pos_metro_lock,
        proj.to_metric_many([p.latitude for p in pos_metro_lock], [p.longitude for p in pos_metro_lock]),
        opts,
    )
    assert len(c_ml) == 21 and [p.source_row for p in f_ml] == [2, 3]

    pos_sub_super_start = _build_pos(
        [(-700.0, 0.0, 990.0, 35.0)]
        + [(0.0, j * 14.0, 1000.0 + j * 10.0, 5.0) for j in range(20)]
        + [(4600.0, 4600.0, 1195.0, 40.0), (4602.0, 4602.0, 1200.0, 40.0)]
        + [(0.0, (21 + j) * 14.0, 1210.0 + j * 10.0, 5.0) for j in range(20)]
    )
    _, f_s70, _ = filter_multipath_outliers(
        pos_sub_super_start,
        proj.to_metric_many([p.latitude for p in pos_sub_super_start], [p.longitude for p in pos_sub_super_start]),
        opts,
    )
    assert [p.source_row for p in f_s70] == [1, 22, 23]

    pos_eq_tower = _build_pos(
        [(4600.0 + k, 5100.0, 1000.0 + k * 5.0, 8.0) for k in range(3)]
        + [(0.0, j * 14.0, 1020.0 + j * 10.0, 8.0) for j in range(6)]
        + [(4600.0 + k, 5102.0, 1080.0 + k * 5.0, 8.0) for k in range(3)]
    )
    c_eqt, _, _ = filter_multipath_outliers(
        pos_eq_tower,
        proj.to_metric_many([p.latitude for p in pos_eq_tower], [p.longitude for p in pos_eq_tower]),
        opts,
    )
    assert [p.source_row for p in c_eqt] == [4, 5, 6, 7, 8, 9]

    pos_eq_walk = _build_pos(
        [(0.0, j * 14.0, 1000.0 + j * 10.0, 8.0) for j in range(3)]
        + [(4600.0 + k, 5100.0, 1025.0 + k * 5.0, 8.0) for k in range(6)]
        + [(0.0, (j + 6) * 14.0, 1060.0 + j * 10.0, 8.0) for j in range(3)]
    )
    c_eqw, _, _ = filter_multipath_outliers(
        pos_eq_walk,
        proj.to_metric_many([p.latitude for p in pos_eq_walk], [p.longitude for p in pos_eq_walk]),
        opts,
    )
    assert [p.source_row for p in c_eqw] == [1, 2, 3, 10, 11, 12]


def test_clustered_inflight_relocations_multifix_locks_and_cycling_star_bursts() -> None:
    proj = MetricProjector(52.2297, 21.0122)
    opts = EngineOptions()

    def _build_pos(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        return [
            PositionRecord(idx, ts_v, "2025-11-04 08:00:00", *proj.to_wgs84(e_m, n_m), acc)
            for idx, (e_m, n_m, ts_v, acc) in enumerate(spec, start=1)
        ]

    # 1. 55-min supersonic flight with 1 fix clustered near City 1 & 2h flight with 2-fix mid-flight Wi-Fi lock
    pos_near_c1 = _build_pos(
        [(0.0, i * 14.0, 1000.0 + i * 10.0, 5.0) for i in range(25)]
        + [(0.0, 16000.0, 2850.0, 35.0)]
        + [(0.0, 560000.0 + i * 14.0, 4540.0 + i * 10.0, 5.0) for i in range(25)]
    )
    res_nc1 = MergeEngine.merge(
        [MeasureRecord(1, 4620.0, "2025-11-04 09:17:00", {"PM25": "13.0"}, {"PM25": 13.0})],
        pos_near_c1,
        ["PM25"],
        opts,
    )
    assert len(res_nc1.clean_positions) == 50
    assert res_nc1.records[0].regime == "exact_match"

    # 3-city multi-flight campaign with clustered mid-flight fixes preserves all 3 cities
    ca = [(47.3769 + i * 0.00012, 8.5417, 1000.0 + i * 10.0, 5.0) for i in range(20)]
    mf_ab = [(47.3769 + 0.014 * k * 5.14, 8.5417 + 0.014 * k * 4.86, 1190.0 + k * 1200.0, 35.0) for k in range(1, 6)]
    cb = [(52.5200 + i * 0.00012, 13.4050, 8390.0 + i * 10.0, 5.0) for i in range(16)]
    mf_bc = [
        (52.5200 + (0.93 + 0.016 * k) * 6.81, 13.4050 + (0.93 + 0.016 * k) * 4.66, 8540.0 + k * 840.0, 35.0)
        for k in range(1, 4)
    ]
    cc = [(59.3293 + i * 0.00012, 18.0686, 11900.0 + i * 10.0, 5.0) for i in range(22)]
    pos_3city = [
        PositionRecord(idx, ts_v, "2025-11-04 08:00:00", la, lo, acc_v)
        for idx, (la, lo, ts_v, acc_v) in enumerate(ca + mf_ab + cb + mf_bc + cc, start=1)
    ]
    res_3city = MergeEngine.merge(
        [
            MeasureRecord(1, 4800.0, "2025-11-04 09:20:00", {"PM10": "8.0"}, {"PM10": 8.0}),
            MeasureRecord(2, 8450.0, "2025-11-04 10:20:50", {"PM10": "16.0"}, {"PM10": 16.0}),
        ],
        pos_3city,
        ["PM10"],
        opts,
    )
    assert len(res_3city.clean_positions) == 58
    assert [r.regime for r in res_3city.records] == ["unresolved_gap", "exact_match"]

    # 2h flight with 2-fix mid-flight Wi-Fi lock + sparse glitches leaks 0 Wi-Fi fixes
    pos_wifi_fl = [
        PositionRecord(idx, ts_v, "2025-11-04 08:00:00", la, lo, acc_v)
        for idx, (la, lo, ts_v, acc_v) in enumerate(
            [(47.3769 + i * 0.00012, 8.5417, 1000.0 + i * 10.0, 5.0) for i in range(25)]
            + [
                (48.10, 9.80, 2800.0, 35.0),
                (49.55, 10.90, 4500.0, 35.0),
                (49.5501, 10.9001, 4510.0, 35.0),
                (51.10, 12.10, 6200.0, 35.0),
            ]
            + [(52.5200 + i * 0.00012, 13.4050, 7900.0 + i * 10.0, 5.0) for i in range(25)],
            start=1,
        )
    ]
    proj_wf = MetricProjector.from_positions(pos_wifi_fl)
    c_wf, _, _ = filter_multipath_outliers(
        pos_wifi_fl,
        proj_wf.to_metric_many([p.latitude for p in pos_wifi_fl], [p.longitude for p in pos_wifi_fl]),
        opts,
    )
    assert len(c_wf) == 50
    assert sum(1 for p in c_wf if 26 <= p.source_row <= 29) == 0

    # 2. 2,200-pt pure bounded star-burst -> [] & 300-pt star-burst + Cycling(4.5 m/s) -> 0 leaked endpoints
    pos_pure_2k = _build_pos(
        [
            (
                (8200.0 + (i % 5) * 1450.0) * math.cos(i * 2.39996),
                (8200.0 + (i % 5) * 1450.0) * math.sin(i * 2.39996),
                1000.0 + i * 5.0,
                25.0,
            )
            for i in range(2200)
        ]
    )
    c_p2k, _, _ = filter_multipath_outliers(
        pos_pure_2k,
        proj.to_metric_many([p.latitude for p in pos_pure_2k], [p.longitude for p in pos_pure_2k]),
        opts,
    )
    assert c_p2k == []

    pos_sb_cyc = _build_pos(
        [
            (
                (8200.0 + (i % 5) * 1450.0) * math.cos(i * 2.39996),
                (8200.0 + (i % 5) * 1450.0) * math.sin(i * 2.39996),
                1000.0 + i * 5.0,
                25.0,
            )
            for i in range(300)
        ]
        + [(0.0, j * 45.0, 2500.0 + j * 10.0, 5.0) for j in range(20)]
    )
    res_sbc = MergeEngine.merge(
        [MeasureRecord(1, 1750.0, "2025-11-04 08:29:10", {"PM10": "11.0"}, {"PM10": 11.0})],
        pos_sb_cyc,
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_sbc.clean_positions] == list(range(301, 321))
    assert res_sbc.records[0].regime == "unresolved_gap"

    # 3. 650s Metro entry & exit with 2-3 fix early/late-tunnel locks AND asymmetric 2-fix urban cell locks
    pos_m650 = _build_pos(
        [(0.0, 0.0, 1000.0, 5.0)]
        + [(21500.0 + 2.0 * k, 2300.0 + 2.0 * k, 1150.0 + 5.0 * k, 45.0) for k in range(3)]
        + [(0.0, 9750.0 + j * 14.0, 1650.0 + j * 10.0, 5.0) for j in range(20)]
    )
    c_m650, f_m650, _ = filter_multipath_outliers(
        pos_m650,
        proj.to_metric_many([p.latitude for p in pos_m650], [p.longitude for p in pos_m650]),
        opts,
    )
    assert len(c_m650) == 21
    assert [p.source_row for p in f_m650] == [2, 3, 4]

    for n_post in (7, 12):
        pos_asym_lock = _build_pos(
            [(0.0, k * 30.0, 1000.0 + k * 20.0, 5.0) for k in range(10)]
            + [(13800.0, 2150.0, 1320.0, 40.0), (13802.0, 2151.0, 1325.0, 40.0)]
            + [(0.0, 4500.0 + k * 30.0, 1490.0 + k * 20.0, 5.0) for k in range(n_post)]
        )
        c_al, f_al, _ = filter_multipath_outliers(
            pos_asym_lock,
            proj.to_metric_many([p.latitude for p in pos_asym_lock], [p.longitude for p in pos_asym_lock]),
            opts,
        )
        assert len(c_al) == 10 + n_post
        assert [p.source_row for p in f_al] == [11, 12]


def test_post_pause_low_cadence_flights_multifix_burst_caps_and_medium_locks() -> None:
    proj = MetricProjector(48.1351, 11.5820)
    opts = EngineOptions()

    def _build_pos(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        return [
            PositionRecord(idx, ts_v, "2025-11-18 09:00:00", *proj.to_wgs84(e_m, n_m), acc)
            for idx, (e_m, n_m, ts_v, acc) in enumerate(spec, start=1)
        ]

    # 1. Post-pause (360s) & airport-transit (480s) 3-fix local walks before/after supersonic flights
    pos_post_pause = _build_pos(
        [(0.0, i * 14.0, 1000.0 + i * 10.0, 5.0) for i in range(10)]
        + [(18.0, 148.0 + k * 14.0, 1450.0 + k * 10.0, 5.0) for k in range(3)]
        + [(0.0, 710000.0 + i * 14.0, 8670.0 + i * 10.0, 5.0) for i in range(25)]
    )
    res_pp = MergeEngine.merge(
        [MeasureRecord(1, 1460.0, "2025-11-18 09:24:20", {"PM25": "14.0"}, {"PM25": 14.0})],
        pos_post_pause,
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_pp.clean_positions if 11 <= p.source_row <= 13] == [11, 12, 13]
    assert res_pp.records[0].regime == "exact_match"

    # Post-flight 3-fix gate walk before 360s baggage pause + mid-flight 6-fix Wi-Fi lock
    pos_gate_arrival = _build_pos(
        [(0.0, i * 14.0, 1000.0 + i * 10.0, 5.0) for i in range(20)]
        + [(24000.0 + 2.0 * w, 330000.0 + w, 4200.0 + 10.0 * w, 35.0) for w in range(6)]
        + [(0.0, 695000.0 + k * 14.0, 7400.0 + k * 10.0, 5.0) for k in range(3)]
        + [(16.0, 695050.0 + i * 14.0, 7780.0 + i * 10.0, 5.0) for i in range(22)]
    )
    c_ga, _, _ = filter_multipath_outliers(
        pos_gate_arrival,
        proj.to_metric_many([p.latitude for p in pos_gate_arrival], [p.longitude for p in pos_gate_arrival]),
        opts,
    )
    assert [p.source_row for p in c_ga] == list(range(1, 21)) + list(range(27, 52))

    # 2. Low-cadence (360s, ~1.1 m/s) pre-flight & intermediate-city ground walks across 3-city flight
    pos_low_cad_3c = [
        PositionRecord(idx, ts_v, "2025-11-18 09:00:00", la, lo, acc_v)
        for idx, (la, lo, ts_v, acc_v) in enumerate(
            [(48.1351 + i * 0.00012, 11.5820, 1000.0 + i * 10.0, 5.0) for i in range(12)]
            + [(48.1365 + (k + 1) * 0.0035, 11.5820, 1110.0 + (k + 1) * 360.0, 5.0) for k in range(6)]
            + [(52.3676 + i * 0.0033, 4.9041, 8700.0 + i * 360.0, 5.0) for i in range(10)]
            + [(55.6761 + i * 0.00012, 12.5683, 17700.0 + i * 10.0, 5.0) for i in range(20)],
            start=1,
        )
    ]
    res_lc3 = MergeEngine.merge(
        [
            MeasureRecord(1, 2190.0, "2025-11-18 09:36:30", {"PM10": "11.0"}, {"PM10": 11.0}),
            MeasureRecord(2, 9780.0, "2025-11-18 11:43:00", {"PM10": "15.0"}, {"PM10": 15.0}),
        ],
        pos_low_cad_3c,
        ["PM10"],
        opts,
    )
    assert len(res_lc3.clean_positions) == 48
    assert [r.regime for r in res_lc3.records] == ["exact_match", "exact_match"]

    # 3. 300-pt Mach star-bursts with 2..4-fix stationary caps (cold-start, trailing, and pure)
    for cap_n in (2, 4):
        cap_head = [(8100.0 + 2.5 * c, 2.0 * c, 1000.0 + 5.0 * c, 25.0) for c in range(cap_n)]
        burst_core = [
            (
                (8100.0 + (i % 5) * 1450.0) * math.cos(i * 2.39996),
                (8100.0 + (i % 5) * 1450.0) * math.sin(i * 2.39996),
                1000.0 + i * 5.0,
                25.0,
            )
            for i in range(cap_n, 300)
        ]
        pos_cap_cold = _build_pos(cap_head + burst_core + [(0.0, j * 45.0, 2500.0 + j * 10.0, 5.0) for j in range(20)])
        res_cc = MergeEngine.merge(
            [MeasureRecord(1, 1750.0, "2025-11-18 09:29:10", {"PM10": "9.0"}, {"PM10": 9.0})],
            pos_cap_cold,
            ["PM10"],
            opts,
        )
        assert [p.source_row for p in res_cc.clean_positions] == list(range(301, 321))
        assert res_cc.records[0].regime == "unresolved_gap"

        cap_tail = [(-8300.0 + 2.5 * c, -900.0 + 2.0 * c, 1000.0 + (300 - cap_n + c) * 5.0, 25.0) for c in range(cap_n)]
        pos_cap_pure = _build_pos(cap_head + burst_core[: 300 - 2 * cap_n] + cap_tail)
        c_cp, _, _ = filter_multipath_outliers(
            pos_cap_pure,
            proj.to_metric_many([p.latitude for p in pos_cap_pure], [p.longitude for p in pos_cap_pure]),
            opts,
        )
        assert c_cp == []

    # 4. Forward & reverse 6..15-fix asymmetric cellular/tunnel locks (14 km off-corridor)
    for lock_len in (6, 10, 15):
        t_end_lk = 1420.0 + 5.0 * (lock_len - 1)
        pos_lk_fwd = _build_pos(
            [(0.0, k * 30.0, 1000.0 + k * 20.0, 5.0) for k in range(15)]
            + [(14100.0 + 1.5 * k, 2200.0 + k, 1420.0 + 5.0 * k, 45.0) for k in range(lock_len)]
            + [(0.0, 4800.0 + k * 30.0, t_end_lk + 170.0 + k * 20.0, 5.0) for k in range(12)]
        )
        c_lf, _, _ = filter_multipath_outliers(
            pos_lk_fwd,
            proj.to_metric_many([p.latitude for p in pos_lk_fwd], [p.longitude for p in pos_lk_fwd]),
            opts,
        )
        assert len(c_lf) == 27
        assert sum(1 for p in c_lf if 16 <= p.source_row <= 15 + lock_len) == 0

        pos_lk_rev = _build_pos(
            [(0.0, k * 30.0, 1000.0 + k * 20.0, 5.0) for k in range(12)]
            + [(14100.0 + 1.5 * k, 2200.0 + k, 1520.0 + 5.0 * k, 45.0) for k in range(lock_len)]
            + [(0.0, 5200.0 + k * 30.0, 1520.0 + 5.0 * (lock_len - 1) + 135.0 + k * 20.0, 5.0) for k in range(15)]
        )
        c_lr, _, _ = filter_multipath_outliers(
            pos_lk_rev,
            proj.to_metric_many([p.latitude for p in pos_lk_rev], [p.longitude for p in pos_lk_rev]),
            opts,
        )
        assert len(c_lr) == 27
        assert sum(1 for p in c_lr if 13 <= p.source_row <= 12 + lock_len) == 0


def test_stay_point_galleria_preservation_outage_burst_peeling_and_intermediate_dwells() -> None:
    _ensure_qgis()
    proj = MetricProjector(45.4642, 9.1900)
    opts = EngineOptions()

    def _build_pos(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        return [
            PositionRecord(idx, ts_v, "2025-11-21 09:00:00", *proj.to_wgs84(e_m, n_m), acc)
            for idx, (e_m, n_m, ts_v, acc) in enumerate(spec, start=1)
        ]

    # 1. Established >=180s Stay-Point hub & 1-fix Galleria entry/exit across >=15 indoor spikes
    cafe_sp = [(0.0, (k % 2) * 2.0, 1000.0 + k * 60.0, 4.0) for k in range(5)]
    galleria_spikes = [
        ((-1) ** s_i * 1650.0, 920.0 + (s_i % 3) * 340.0, 1245.0 + s_i * 5.0, 35.0)
        for s_i in range(16)
    ]
    walk_after = [(0.0, 96.0 + j * 14.0, 1330.0 + j * 10.0, 5.0) for j in range(18)]
    res_sp = MergeEngine.merge(
        [
            MeasureRecord(1, 1135.0, "2025-11-21 09:18:55", {"PM25": "19.0"}, {"PM25": 19.0}),
            MeasureRecord(2, 1285.0, "2025-11-21 09:21:25", {"PM25": "16.0"}, {"PM25": 16.0}),
        ],
        _build_pos(cafe_sp + galleria_spikes + walk_after),
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_sp.clean_positions if p.source_row <= 5] == [1, 2, 3, 4, 5]
    assert res_sp.diagnostics.dwell_clusters_found == 1
    assert [r.regime for r in res_sp.records] == ["dwell_hold", "transit_interpolated"]

    pos_entry = _build_pos(
        [(0.0, 0.0, 1000.0, 5.0)]
        + [((-1) ** s_i * 1600.0, 880.0 + (s_i % 2) * 310.0, 1005.0 + 5.0 * s_i, 35.0) for s_i in range(16)]
        + [(0.0, 102.0 + j * 14.0, 1085.0 + j * 10.0, 5.0) for j in range(18)]
    )
    c_ent, _, _ = filter_multipath_outliers(
        pos_entry,
        proj.to_metric_many([p.latitude for p in pos_entry], [p.longitude for p in pos_entry]),
        opts,
    )
    assert [p.source_row for p in c_ent] == [1] + list(range(18, 36))

    # 2. Cold-start, trailing, mid-run, and 3-fix-inner-cap Mach bursts across 600..720s GNSS outages
    burst_60 = [
        (
            (8300.0 + (i % 5) * 1400.0) * math.cos(i * 2.39996),
            (8300.0 + (i % 5) * 1400.0) * math.sin(i * 2.39996),
            1000.0 + i * 5.0,
            25.0,
        )
        for i in range(60)
    ]
    walk_post = [(0.0, j * 14.0, 2010.0 + j * 10.0, 5.0) for j in range(18)]
    res_cold_out = MergeEngine.merge(
        [MeasureRecord(1, 1620.0, "2025-11-21 09:27:00", {"PM10": "10.0"}, {"PM10": 10.0})],
        _build_pos(burst_60 + walk_post),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_cold_out.clean_positions] == list(range(61, 79))
    assert res_cold_out.records[0].regime == "unresolved_gap"

    walk_pre = [(0.0, j * 14.0, 1000.0 + j * 10.0, 5.0) for j in range(18)]
    burst_mid = [
        (
            (8300.0 + (i % 5) * 1400.0) * math.cos(i * 2.39996),
            (8300.0 + (i % 5) * 1400.0) * math.sin(i * 2.39996),
            1800.0 + i * 5.0,
            25.0,
        )
        for i in range(60)
    ]
    walk_end = [(0.0, 480.0 + j * 14.0, 2710.0 + j * 10.0, 5.0) for j in range(18)]
    c_mid_out, _, _ = filter_multipath_outliers(
        _build_pos(walk_pre + burst_mid + walk_end),
        proj.to_metric_many(
            [p.latitude for p in _build_pos(walk_pre + burst_mid + walk_end)],
            [p.longitude for p in _build_pos(walk_pre + burst_mid + walk_end)],
        ),
        opts,
    )
    assert [p.source_row for p in c_mid_out] == list(range(1, 19)) + list(range(79, 97))

    inner_cap3 = [(10800.0 + 2.0 * c, 2900.0 + c, 1285.0 + 5.0 * c, 25.0) for c in range(3)]
    res_cap3_out = MergeEngine.merge(
        [MeasureRecord(1, 1620.0, "2025-11-21 09:27:00", {"PM10": "10.0"}, {"PM10": 10.0})],
        _build_pos(burst_60[:57] + inner_cap3 + walk_post),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_cap3_out.clean_positions] == list(range(61, 79))
    assert res_cap3_out.records[0].regime == "unresolved_gap"

    # 3. 3..4-fix >=180s intermediate-city Stay-Point dwell & low-cadence walk on 3-city flight
    city_a = [(45.4642 + i * 0.00012, 9.1900, 1000.0 + i * 10.0, 5.0) for i in range(18)]
    city_b_dwell = [(50.8503 + (i % 2) * 0.00003, 4.3517, 6600.0 + i * 120.0, 5.0) for i in range(4)]
    city_c = [(55.9533 + i * 0.00012, -3.1883, 15000.0 + i * 10.0, 5.0) for i in range(18)]
    pts_3c_dw = [
        PositionRecord(idx, ts_v, "2025-11-21 09:00:00", la, lo, acc_v)
        for idx, (la, lo, ts_v, acc_v) in enumerate(city_a + city_b_dwell + city_c, start=1)
    ]
    res_3c_dw = MergeEngine.merge(
        [MeasureRecord(1, 6780.0, "2025-11-21 10:53:00", {"PM25": "13.0"}, {"PM25": 13.0})],
        pts_3c_dw,
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_3c_dw.clean_positions if 19 <= p.source_row <= 22] == [19, 20, 21, 22]
    assert res_3c_dw.records[0].regime == "dwell_hold"

    pts_3c_walk = [
        PositionRecord(idx, ts_v, "2025-11-21 09:00:00", la, lo, acc_v)
        for idx, (la, lo, ts_v, acc_v) in enumerate(
            city_a
            + [(48.10, 6.75, 5400.0, 35.0)]
            + [(50.8503 + i * 0.0034, 4.3517, 6600.0 + i * 360.0, 5.0) for i in range(4)]
            + city_c,
            start=1,
        )
    ]
    pr_3cw = MetricProjector.from_positions(pts_3c_walk)
    c_3cw, _, _ = filter_multipath_outliers(
        pts_3c_walk,
        pr_3cw.to_metric_many([p.latitude for p in pts_3c_walk], [p.longitude for p in pts_3c_walk]),
        opts,
    )
    assert [p.source_row for p in c_3cw if 20 <= p.source_row <= 23] == [20, 21, 22, 23]
    assert all(p.source_row != 19 for p in c_3cw)

    # 4. Antimeridian split_antimeridian_linestring snaps <=1e-7 deg inverse-projection roundoff in-place
    parts_east = split_antimeridian_linestring(
        [LonLat(179.994, -16.82), LonLat(179.99999999998772, -16.82), LonLat(-179.994, -16.82)]
    )
    assert [len(p) for p in parts_east] == [2, 2]
    assert parts_east[0][1] == LonLat(180.0, -16.82)
    assert parts_east[1][0] == LonLat(-180.0, -16.82)
    assert parts_east[0][0].lon == pytest.approx(179.994)
    assert parts_east[1][1].lon == pytest.approx(-179.994)

    parts_west = split_antimeridian_linestring(
        [LonLat(-179.994, -16.82), LonLat(-179.99999999998772, -16.82), LonLat(179.994, -16.82)]
    )
    assert [len(p) for p in parts_west] == [2, 2]
    assert parts_west[0][1] == LonLat(-180.0, -16.82)
    assert parts_west[1][0] == LonLat(180.0, -16.82)
    assert parts_west[0][0].lon == pytest.approx(-179.994)
    assert parts_west[1][1].lon == pytest.approx(179.994)


def test_short_dropout_and_high_rate_gpx_burst_caps_without_phantom_segments() -> None:
    _ensure_qgis()
    proj = MetricProjector(43.7696, 11.2558)
    opts = EngineOptions()
    ang = math.sqrt(5.0)

    def _build_pos(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        return [
            PositionRecord(idx, ts_v, "2025-11-24 10:00:00", *proj.to_wgs84(e_m, n_m), acc)
            for idx, (e_m, n_m, ts_v, acc) in enumerate(spec, start=1)
        ]

    burst_56 = [
        (
            (8400.0 + (i % 5) * 1350.0) * math.cos(i * ang),
            (8400.0 + (i % 5) * 1350.0) * math.sin(i * ang),
            1000.0 + i * 5.0,
            25.0,
        )
        for i in range(56)
    ]

    # 1. Normal 10s step, 50s short dropout (leading & trailing), and 90s sub-800m coarse cap
    res_10s = MergeEngine.merge(
        [MeasureRecord(1, 1290.0, "2025-11-24 10:21:30", {"PM10": "12.0"}, {"PM10": 12.0})],
        _build_pos(
            burst_56
            + [(860.0, 0.0, 1280.0, 25.0), (862.0, 1.5, 1285.0, 25.0)]
            + [(0.0, j * 14.0, 1295.0 + j * 10.0, 5.0) for j in range(18)]
        ),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_10s.clean_positions] == list(range(59, 77))
    assert all(seg.movement_mode == "walking" for seg in res_10s.segments)

    res_50s = MergeEngine.merge(
        [MeasureRecord(1, 1310.0, "2025-11-24 10:21:50", {"PM10": "12.0"}, {"PM10": 12.0})],
        _build_pos(
            burst_56
            + [(3600.0, 250.0, 1280.0, 25.0), (3602.0, 251.0, 1285.0, 25.0)]
            + [(0.0, j * 14.0, 1335.0 + j * 10.0, 5.0) for j in range(18)]
        ),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_50s.clean_positions] == list(range(59, 77))
    assert res_50s.records[0].regime == "boundary_hold"
    assert max(seg.length_m for seg in res_50s.segments) < 20.0

    walk_lead = [(0.0, j * 14.0, 1000.0 + j * 10.0, 5.0) for j in range(18)]
    cap_trail = [(3600.0, 240.0, 1220.0, 25.0), (3602.0, 241.0, 1225.0, 25.0)]
    burst_trail = [
        (
            (8400.0 + (i % 5) * 1350.0) * math.cos(i * ang),
            (8400.0 + (i % 5) * 1350.0) * math.sin(i * ang),
            1230.0 + i * 5.0,
            25.0,
        )
        for i in range(56)
    ]
    res_tr50 = MergeEngine.merge(
        [MeasureRecord(1, 1195.0, "2025-11-24 10:19:55", {"PM10": "12.0"}, {"PM10": 12.0})],
        _build_pos(walk_lead + cap_trail + burst_trail),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_tr50.clean_positions] == list(range(1, 19))
    assert res_tr50.records[0].regime == "boundary_hold"

    res_90s = MergeEngine.merge(
        [MeasureRecord(1, 1330.0, "2025-11-24 10:22:10", {"PM10": "12.0"}, {"PM10": 12.0})],
        _build_pos(
            burst_56
            + [(640.0, 0.0, 1280.0, 35.0), (642.0, 1.0, 1285.0, 35.0)]
            + [(0.0, j * 14.0, 1375.0 + j * 10.0, 5.0) for j in range(18)]
        ),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_90s.clean_positions] == list(range(59, 77))
    assert all(seg.movement_mode == "walking" for seg in res_90s.segments)

    # 2. 0.5-1 Hz GPX/Meteotracker high-rate bursts (capped, pure, and 1 Hz arcade crossing)
    burst_1hz = [(2300.0, 0.0, 2000.0, 25.0)] + [
        (
            (8400.0 + (i % 5) * 1350.0) * math.cos(i * ang),
            (8400.0 + (i % 5) * 1350.0) * math.sin(i * ang),
            2000.0 + i * 1.0,
            25.0,
        )
        for i in range(1, 42)
    ]
    res_1hz = MergeEngine.merge(
        [MeasureRecord(1, 2020.0, "2025-11-24 10:33:40", {"PM25": "9.0"}, {"PM25": 9.0})],
        _build_pos(burst_1hz + [(0.0, j * 4.5, 2042.0 + j * 1.0, 5.0) for j in range(25)]),
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_1hz.clean_positions] == list(range(43, 68))
    assert res_1hz.segments[0].movement_mode == "cycling"

    cap_half_hz = [(2600.0, 0.0, 3000.0, 25.0), (2602.0, 1.0, 3002.0, 25.0)]
    burst_half_hz = [
        (
            (8400.0 + (i % 5) * 1350.0) * math.cos(i * ang),
            (8400.0 + (i % 5) * 1350.0) * math.sin(i * ang),
            3004.0 + i * 2.0,
            25.0,
        )
        for i in range(24)
    ]
    res_half_hz = MergeEngine.merge(
        [MeasureRecord(1, 3025.0, "2025-11-24 10:50:25", {"PM25": "9.0"}, {"PM25": 9.0})],
        _build_pos(cap_half_hz + burst_half_hz + [(0.0, j * 7.0, 3052.0 + j * 5.0, 5.0) for j in range(18)]),
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_half_hz.clean_positions] == list(range(27, 45))
    assert max(seg.length_m for seg in res_half_hz.segments) < 10.0

    pure_short_burst = _build_pos(
        [
            (
                (950.0 + (i % 4) * 280.0) * math.cos(i * ang),
                (950.0 + (i % 4) * 280.0) * math.sin(i * ang),
                4000.0 + i * 2.0,
                25.0,
            )
            for i in range(12)
        ]
    )
    c_psb, _, _ = filter_multipath_outliers(
        pure_short_burst,
        proj.to_metric_many([p.latitude for p in pure_short_burst], [p.longitude for p in pure_short_burst]),
        opts,
    )
    assert c_psb == []

    # 1 Hz pedestrian covered-arcade crossing (30 spikes over 31s, 40m walk) stays 100% intact
    arcade_1hz = _build_pos(
        [(0.0, 0.0, 5000.0, 5.0), (0.0, 2.0, 5002.0, 5.0)]
        + [((-1) ** i * 1700.0, 850.0 + (i % 3) * 290.0, 5003.0 + i * 1.0, 35.0) for i in range(30)]
        + [(0.0, 42.0 + j * 1.3, 5033.0 + j * 1.0, 5.0) for j in range(25)]
    )
    c_arc, _, _ = filter_multipath_outliers(
        arcade_1hz,
        proj.to_metric_many([p.latitude for p in arcade_1hz], [p.longitude for p in arcade_1hz]),
        opts,
    )
    assert [p.source_row for p in c_arc] == [1, 2] + list(range(33, 58))


def test_short_directional_walk_and_stay_point_ranking_against_stationary_caps() -> None:
    _ensure_qgis()
    proj = MetricProjector(44.4949, 11.3426)
    opts = EngineOptions()
    ang = math.sqrt(7.0)

    def _build_pos(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        return [
            PositionRecord(idx, ts_v, "2025-11-25 11:00:00", *proj.to_wgs84(e_m, n_m), acc)
            for idx, (e_m, n_m, ts_v, acc) in enumerate(spec, start=1)
        ]

    # 1. 5-fix <180s teleport/burst caps (0, 10, and 55 spikes, equal 8.0m KML accuracy) vs 3..4-fix >=180s Stay-Points
    lock5_direct = [(13500.0 + 2.0 * c, 450.0 + c, 1000.0 + 5.0 * c, 8.0) for c in range(5)]
    sp4_direct = [(0.0, (k % 2) * 2.0, 1030.0 + k * 80.0, 8.0) for k in range(4)]
    res_sp4 = MergeEngine.merge(
        [MeasureRecord(1, 1140.0, "2025-11-25 11:19:00", {"PM25": "14.0"}, {"PM25": 14.0})],
        _build_pos(lock5_direct + sp4_direct),
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_sp4.clean_positions] == [6, 7, 8, 9]
    assert res_sp4.diagnostics.dwell_clusters_found == 1
    assert res_sp4.records[0].regime == "dwell_hold"

    lock5_mid10 = [(3400.0 + 2.0 * c, 210.0 + c, 1000.0 + 5.0 * c, 8.0) for c in range(5)]
    spikes_10 = [
        (
            (8600.0 + (i % 4) * 1400.0) * math.cos(i * ang),
            (8600.0 + (i % 4) * 1400.0) * math.sin(i * ang),
            1025.0 + i * 5.0,
            25.0,
        )
        for i in range(10)
    ]
    sp3_after = [(0.0, (k % 2) * 2.0, 1075.0 + k * 120.0, 8.0) for k in range(3)]
    res_sp3_m10 = MergeEngine.merge(
        [MeasureRecord(1, 1135.0, "2025-11-25 11:18:55", {"PM25": "14.0"}, {"PM25": 14.0})],
        _build_pos(lock5_mid10 + spikes_10 + sp3_after),
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_sp3_m10.clean_positions] == [16, 17, 18]
    assert res_sp3_m10.diagnostics.dwell_clusters_found == 1
    assert res_sp3_m10.records[0].regime == "dwell_hold"

    burst_55 = [
        (
            (8600.0 + (i % 5) * 1400.0) * math.cos(i * ang),
            (8600.0 + (i % 5) * 1400.0) * math.sin(i * ang),
            1000.0 + i * 5.0,
            25.0,
        )
        for i in range(55)
    ]
    cap5_kml = [(3100.0 + 2.0 * c, 190.0 + c, 1275.0 + 5.0 * c, 8.0) for c in range(5)]
    sp3_drop = [(0.0, (k % 2) * 2.0, 1340.0 + k * 120.0, 8.0) for k in range(3)]
    res_sp3_drop = MergeEngine.merge(
        [MeasureRecord(1, 1400.0, "2025-11-25 11:23:20", {"PM25": "14.0"}, {"PM25": 14.0})],
        _build_pos(burst_55 + cap5_kml + sp3_drop),
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_sp3_drop.clean_positions] == [61, 62, 63]
    assert res_sp3_drop.records[0].regime == "dwell_hold"

    # 2. 4-fix stationary Mach burst caps vs 3-fix 38-40m clean directional walks (outage & contiguous)
    cap4_out = [(8800.0 + 2.0 * c, 1800.0 + c, 1275.0 + 5.0 * c, 25.0) for c in range(4)]
    walk3_post = [(0.0, j * 19.5, 1990.0 + j * 15.0, 5.0) for j in range(3)]
    res_w3_lead = MergeEngine.merge(
        [MeasureRecord(1, 1997.5, "2025-11-25 11:33:17", {"PM10": "11.0"}, {"PM10": 11.0})],
        _build_pos(burst_55 + cap4_out + walk3_post),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_w3_lead.clean_positions] == [60, 61, 62]
    assert res_w3_lead.records[0].regime == "transit_interpolated"

    walk3_pre = [(0.0, j * 19.5, 1000.0 + j * 15.0, 5.0) for j in range(3)]
    cap4_tr = [(8800.0 + 2.0 * c, 1800.0 + c, 1720.0 + 5.0 * c, 25.0) for c in range(4)]
    burst_tr = [
        (
            (8600.0 + (i % 5) * 1400.0) * math.cos(i * ang),
            (8600.0 + (i % 5) * 1400.0) * math.sin(i * ang),
            1740.0 + i * 5.0,
            25.0,
        )
        for i in range(55)
    ]
    res_w3_trail = MergeEngine.merge(
        [MeasureRecord(1, 1007.5, "2025-11-25 11:16:47", {"PM10": "11.0"}, {"PM10": 11.0})],
        _build_pos(walk3_pre + cap4_tr + burst_tr),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_w3_trail.clean_positions] == [1, 2, 3]
    assert res_w3_trail.records[0].regime == "transit_interpolated"

    cap4_contig = [(920.0 + 2.0 * c, 0.0, 1000.0 + 5.0 * c, 25.0) for c in range(4)]
    burst_contig = [
        (
            (8600.0 + (i % 5) * 1400.0) * math.cos(i * ang),
            (8600.0 + (i % 5) * 1400.0) * math.sin(i * ang),
            1020.0 + i * 5.0,
            25.0,
        )
        for i in range(58)
    ]
    walk3_contig = [(0.0, j * 20.0, 1310.0 + j * 15.0, 5.0) for j in range(3)]
    res_w3_contig = MergeEngine.merge(
        [MeasureRecord(1, 1317.5, "2025-11-25 11:21:57", {"PM10": "11.0"}, {"PM10": 11.0})],
        _build_pos(cap4_contig + burst_contig + walk3_contig),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_w3_contig.clean_positions] == [63, 64, 65]
    assert res_w3_contig.records[0].regime == "transit_interpolated"


def test_snr_component_ranking_coarse_coalitions_jittery_kml_and_midflight_locks() -> None:
    _ensure_qgis()
    proj = MetricProjector(45.0700, 7.6800)
    opts = EngineOptions()

    def _bp(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        en_in = np.array([(e_m, n_m) for e_m, n_m, _, _ in spec], dtype=np.float64)
        lats, lons = proj.to_wgs84_many(en_in)
        return [
            PositionRecord(idx, ts_v, "2025-11-26 10:00:00", float(lats[idx - 1]), float(lons[idx - 1]), acc)
            for idx, (_, _, ts_v, acc) in enumerate(spec, start=1)
        ]

    def _cf(spec: list[tuple[float, float, float, float]]) -> list[int]:
        pos = _bp(spec)
        en = proj.to_metric_many([p.latitude for p in pos], [p.longitude for p in pos])
        clean, _, _ = filter_multipath_outliers(pos, en, opts)
        return [p.source_row for p in clean]

    # 1. F-CHAL1-IT9-01a: 5 clean stationary GPS fixes (acc=4m) vs 2 coarse cell glitches (50m jitter, acc=50m)
    gps5 = [(0.0, (k % 2) * 2.0, 1000.0 + k * 10.0, 4.0) for k in range(5)]
    cell2 = [(14000.0, 0.0, 1050.0, 50.0), (14050.0, 0.0, 1060.0, 50.0)]
    res_1a = MergeEngine.merge(
        [MeasureRecord(1, 1020.0, "2025-11-26 10:17:00", {"PM25": "15.0"}, {"PM25": 15.0})],
        _bp(gps5 + cell2),
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_1a.clean_positions] == [1, 2, 3, 4, 5]
    assert res_1a.records[0].regime == "exact_match"

    # 2. F-CHAL1-IT9-01b: 5-fix 240s Stay-Point & 5-fix 70m walk vs 6..10-fix <180s coarse cell lock (acc=45m)
    sp5 = [(0.0, (k % 2) * 2.0, 1000.0 + k * 60.0, 5.0) for k in range(5)]
    cell6 = [(14000.0 + 2.0 * c, 500.0 + c, 1250.0 + 5.0 * c, 45.0) for c in range(6)]
    res_1b = MergeEngine.merge(
        [MeasureRecord(1, 1130.0, "2025-11-26 10:18:50", {"PM25": "15.0"}, {"PM25": 15.0})],
        _bp(sp5 + cell6),
        ["PM25"],
        opts,
    )
    assert [p.source_row for p in res_1b.clean_positions] == [1, 2, 3, 4, 5]
    assert res_1b.diagnostics.dwell_clusters_found == 1
    assert _cf([(0.0, k * 17.5, 1192.0 + k * 12.0, 5.0) for k in range(5)] + cell6) == [1, 2, 3, 4, 5]

    # 3. T10-04: Coarse (30-60m) circle, linear drift, & repeated-tower sandwich vs 2..5 clean stationary GPS fixes
    assert _cf(
        [(0.0, 0.0, 1000.0, 4.0), (0.0, 12.0, 1010.0, 4.0)]
        + [(14000.0, 0.0, 1020.0, 50.0), (14060.0, 0.0, 1030.0, 50.0)]
    ) == [1, 2]
    assert _cf(
        gps5 + [(14000.0, 0.0, 1060.0, 50.0), (14037.5, 0.0, 1070.0, 50.0), (14075.0, 0.0, 1080.0, 50.0)]
    ) == [1, 2, 3, 4, 5]
    circ6_30 = [
        (14000.0 + 55.0 * math.cos(k * 1.0), 500.0 + 55.0 * math.sin(k * 1.0), 1100.0 + k * 5.0, 30.0)
        for k in range(6)
    ]
    assert _cf([(0.0, (k % 2) * 3.0, 1000.0 + k * 10.0, 5.0) for k in range(3)] + circ6_30) == [1, 2, 3]
    circ8_60 = [
        (14000.0 + 105.0 * math.cos(k * 1.0), 500.0 + 105.0 * math.sin(k * 1.0), 1100.0 + k * 5.0, 60.0)
        for k in range(8)
    ]
    assert _cf([(0.0, (k % 2) * 2.0, 1000.0 + k * 10.0, 4.0) for k in range(4)] + circ8_60) == [1, 2, 3, 4]
    tower_a1 = [(14000.0 + 2.0 * c, 500.0, 900.0 + c * 5.0, 40.0) for c in range(4)]
    tower_a2 = [(14002.0 + 2.0 * c, 503.0, 1100.0 + c * 5.0, 40.0) for c in range(4)]
    assert _cf(tower_a1 + [(0.0, (k % 2) * 3.0, 1000.0 + k * 10.0, 5.0) for k in range(3)] + tower_a2) == [5, 6, 7]

    # 4. T10-05 & Explorer 1: Equal-8m oscillating KML lock (seg_dist > 45m, diag <= 30m) vs Stay-Point/walk/loop
    osc10 = [(14000.0 + (c % 2) * 7.0, 500.0, 900.0 + c * 5.0, 8.0) for c in range(10)]
    assert _cf(osc10 + [(0.0, (k % 2) * 2.0, 1000.0 + k * 90.0, 8.0) for k in range(3)]) == [11, 12, 13]
    assert _cf(osc10 + [(0.0, k * 20.0, 1000.0 + k * 15.0, 8.0) for k in range(3)]) == [11, 12, 13]
    plaza_loop = [
        (0.0, 0.0, 1000.0, 8.0),
        (25.0, 0.0, 1015.0, 8.0),
        (50.0, 0.0, 1030.0, 8.0),
        (50.0, 25.0, 1045.0, 8.0),
        (50.0, 50.0, 1060.0, 8.0),
        (25.0, 50.0, 1075.0, 8.0),
        (0.0, 50.0, 1090.0, 8.0),
        (0.0, 2.0, 1105.0, 8.0),
    ]
    assert _cf(osc10 + plaza_loop) == list(range(11, 19))
    # Cross-gap chain_est & 7-fix stationary GPS clusters across 5 indoor spikes at 3.5 m/s jogging speed
    assert _cf(
        [(0.0, 0.0, 1000.0, 8.0), (0.0, 15.0, 1010.0, 8.0)]
        + [(14000.0 + c * 1.5, 500.0, 1015.0 + c * 5.0, 8.0) for c in range(8)]
        + [(0.0, 75.0, 1060.0, 8.0), (0.0, 90.0, 1070.0, 8.0)]
    ) == [1, 2, 11, 12]
    jog1 = [(0.0, (k % 2) * 2.0, 1000.0 + k * 5.0, 5.0) for k in range(7)]
    ind5 = [((-1) ** s * 1800.0, 900.0 + (s % 2) * 300.0, 1035.0 + s * 5.0, 35.0) for s in range(5)]
    jog2 = [(0.0, 210.0 + (k % 2) * 2.0, 1090.0 + k * 5.0, 5.0) for k in range(7)]
    assert _cf(jog1 + ind5 + jog2) == list(range(1, 8)) + list(range(13, 20))

    # 5. T10-06: Mid-flight jittering coarse Wi-Fi lock (path_dist > 45m) & 2.22m-jitter KML lock (path_dist > 15m)
    city_a = [(0.0, i * 14.0, 1000.0 + i * 10.0, 5.0) for i in range(18)]
    wifi_jit8 = [(24000.0 + (k % 2) * 18.0, 320000.0 + k * 6.0, 4500.0 + k * 10.0, 35.0) for k in range(8)]
    city_b = [(0.0, 650000.0 + i * 14.0, 8000.0 + i * 10.0, 5.0) for i in range(16)]
    kml_jit8 = [(18000.0 + (k % 2) * 2.22, 980000.0, 11500.0 + k * 5.0, 8.0) for k in range(8)]
    city_c = [(0.0, 1320000.0 + i * 14.0, 15200.0 + i * 10.0, 5.0) for i in range(18)]
    assert _cf(city_a + wifi_jit8 + city_b + kml_jit8 + city_c) == (
        list(range(1, 19)) + list(range(27, 43)) + list(range(51, 69))
    )


def test_sub15_spike_burst_caps_long_dropout_excursions_pure_remnants_and_high_speed_rail() -> None:
    _ensure_qgis()
    proj = MetricProjector(45.0700, 7.6800)
    opts = EngineOptions()

    def _bp(spec: list[tuple[float, float, float, float]]) -> list[PositionRecord]:
        en_in = np.array([(e_m, n_m) for e_m, n_m, _, _ in spec], dtype=np.float64)
        lats, lons = proj.to_wgs84_many(en_in)
        return [
            PositionRecord(idx, ts_v, "2025-11-26 12:00:00", float(lats[idx - 1]), float(lons[idx - 1]), acc)
            for idx, (_, _, ts_v, acc) in enumerate(spec, start=1)
        ]

    def _cf(spec: list[tuple[float, float, float, float]]) -> list[int]:
        pos = _bp(spec)
        en = proj.to_metric_many([p.latitude for p in pos], [p.longitude for p in pos])
        clean, _, _ = filter_multipath_outliers(pos, en, opts)
        return [p.source_row for p in clean]

    # 1. F-CHAL1-IT9-02a & <15-spike (2..12-spike) multi-cadence / multi-dropout burst caps
    b_1hz_12 = [
        (
            (8500.0 + (i % 4) * 1400.0) * math.cos((i + 1) * 2.39996),
            (8500.0 + (i % 4) * 1400.0) * math.sin((i + 1) * 2.39996),
            1000.0 + i * 1.0,
            25.0,
        )
        for i in range(12)
    ]
    res_2a = MergeEngine.merge(
        [MeasureRecord(1, 1030.0, "2025-11-26 12:17:10", {"PM10": "10.0"}, {"PM10": 10.0})],
        _bp(
            b_1hz_12
            + [(2500.0, 0.0, 1012.0, 25.0), (2502.0, 1.0, 1013.0, 25.0)]
            + [(0.0, j * 1.4, 1048.0 + j * 1.0, 4.0) for j in range(30)]
        ),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_2a.clean_positions] == list(range(15, 45))
    assert all(seg.movement_mode == "walking" for seg in res_2a.segments)

    for dt_cad in (1.0, 2.0, 5.0):
        for n_sp in (2, 6, 12):
            for cap_acc in (8.0, 25.0):
                for drop_s in (0.0, 35.0, 115.0):
                    sp_seq = [
                        (
                            (8500.0 + ((i + 1) % 5) * 1400.0) * math.cos((i + 1) * 2.39996),
                            (8500.0 + ((i + 1) % 5) * 1400.0) * math.sin((i + 1) * 2.39996),
                            1000.0 + i * dt_cad,
                            25.0,
                        )
                        for i in range(n_sp)
                    ]
                    t_cap = 1000.0 + n_sp * dt_cad
                    cap3 = [(2500.0 + 2.0 * c, 1.0 * c, t_cap + c * dt_cad, cap_acc) for c in range(3)]
                    t_w0 = cap3[-1][2] + (dt_cad if drop_s == 0.0 else drop_s)
                    walk18 = [(0.0, j * 1.4 * dt_cad, t_w0 + j * dt_cad, 5.0) for j in range(18)]
                    assert _cf(sp_seq + cap3 + walk18) == list(range(n_sp + 4, n_sp + 22))

    # 2. F-CHAL1-IT9-02b: 3..10-fix burst caps at 3.6 km & 250 km across 1,750s dropout & 365-pt (>1,800s) burst
    cap3_3k = [(3600.0 + 2.0 * c, 100.0 + c, 1000.0 + c * 5.0, 25.0) for c in range(3)]
    b40 = [
        (
            (8300.0 + ((i + 1) % 5) * 1400.0) * math.cos((i + 1) * 2.39996),
            (8300.0 + ((i + 1) % 5) * 1400.0) * math.sin((i + 1) * 2.39996),
            1015.0 + i * 5.0,
            25.0,
        )
        for i in range(40)
    ]
    res_2b_drop = MergeEngine.merge(
        [MeasureRecord(1, 1005.0, "2025-11-26 12:16:45", {"PM10": "10.0"}, {"PM10": 10.0})],
        _bp(cap3_3k + b40 + [(0.0, j * 7.0, 2960.0 + j * 5.0, 5.0) for j in range(20)]),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_2b_drop.clean_positions] == list(range(44, 64))
    assert res_2b_drop.records[0].regime == "unresolved_gap"

    cap5_250k = [(250000.0 + 2.0 * c, 100.0 + c, 1000.0 + c * 5.0, 8.0) for c in range(5)]
    b365 = [
        (
            (8300.0 + ((i + 1) % 5) * 1400.0) * math.cos((i + 1) * 2.39996),
            (8300.0 + ((i + 1) % 5) * 1400.0) * math.sin((i + 1) * 2.39996),
            1025.0 + i * 5.0,
            25.0,
        )
        for i in range(365)
    ]
    res_2b_250k = MergeEngine.merge(
        [MeasureRecord(1, 1010.0, "2025-11-26 12:16:50", {"PM10": "10.0"}, {"PM10": 10.0})],
        _bp(cap5_250k + b365 + [(0.0, j * 7.0, 2850.0 + j * 5.0, 5.0) for j in range(20)]),
        ["PM10"],
        opts,
    )
    assert [p.source_row for p in res_2b_250k.clean_positions] == list(range(371, 391))
    assert res_2b_250k.records[0].regime == "unresolved_gap"

    # 3. T10-01 & T10-02: Mid-run 300..1,750s dropout bursts & excursions preserve both outer walks
    for drop_s in (300.0, 1750.0):
        for n_sp in (1, 10):
            w_a = [(0.0, j * 14.0, 1000.0 + j * 10.0, 5.0) for j in range(20)]
            t_c = w_a[-1][2] + drop_s
            c_in = [(3500.0 + 2.0 * c, 140.0 + c, t_c + c * 5.0, 8.0) for c in range(3)]
            t_sp = c_in[-1][2] + 5.0
            sp_mid = [
                (
                    (9000.0 + ((i + 1) % 5) * 1400.0) * math.cos((i + 1) * 2.39996),
                    (9000.0 + ((i + 1) % 5) * 1400.0) * math.sin((i + 1) * 2.39996),
                    t_sp + i * 5.0,
                    25.0,
                )
                for i in range(n_sp)
            ]
            t_cout = sp_mid[-1][2] + 5.0
            c_out = [(-3500.0 + 2.0 * c, 180.0 + c, t_cout + c * 5.0, 8.0) for c in range(3)]
            w_b = [(0.0, 400.0 + j * 14.0, c_out[-1][2] + drop_s + j * 10.0, 5.0) for j in range(20)]
            mid_total = 6 + n_sp
            assert _cf(w_a + c_in + sp_mid + c_out + w_b) == (
                list(range(1, 21)) + list(range(21 + mid_total, 41 + mid_total))
            )

    # 4. T10-03: Pure 30..60-pt bursts with 1 or 2 stationary caps -> [] (preserving 2-fix GPS vs 12-fix cell lock)
    pure_2cap_30 = (
        [(4500.0 + 2.0 * c, 100.0 + c, 1000.0 + c * 5.0, 8.0) for c in range(5)]
        + [
            (
                (8800.0 + ((i + 1) % 5) * 1400.0) * math.cos((i + 1) * 2.39996),
                (8800.0 + ((i + 1) % 5) * 1400.0) * math.sin((i + 1) * 2.39996),
                1025.0 + i * 5.0,
                25.0,
            )
            for i in range(20)
        ]
        + [(-4500.0 + 2.0 * c, -200.0 + c, 1125.0 + c * 5.0, 8.0) for c in range(5)]
    )
    assert _cf(pure_2cap_30) == []
    pure_1cap_60 = [(4500.0 + 2.0 * c, 100.0 + c, 1000.0 + c * 5.0, 8.0) for c in range(6)] + [
        (
            (8800.0 + ((i + 1) % 5) * 1400.0) * math.cos((i + 1) * 2.39996),
            (8800.0 + ((i + 1) % 5) * 1400.0) * math.sin((i + 1) * 2.39996),
            1030.0 + i * 5.0,
            25.0,
        )
        for i in range(54)
    ]
    assert _cf(pure_1cap_60) == []
    assert _cf(
        [(0.0, 0.0, 1000.0, 5.0), (0.0, 14.0, 1010.0, 5.0)]
        + [(14000.0 + 2.0 * c, 500.0 + c, 1020.0 + c * 5.0, 40.0) for c in range(12)]
    ) == [1, 2]

    # 5. Regional & High-Speed Rail (45-80 m/s) + 1 isolated multipath spike continuity
    for v_rail in (45.0, 65.0, 80.0):
        d_hop = v_rail * 240.0
        rail_stop_cold = (
            [(-25000.0, -15000.0, 990.0, 35.0)]
            + [(0.0, 1.5 * c, 1000.0 + c * 5.0, 6.0) for c in range(3)]
            + [(0.0, d_hop + j * 14.0, 1250.0 + j * 10.0, 5.0) for j in range(20)]
        )
        assert _cf(rail_stop_cold) == list(range(2, 25))
        cruise10 = [(0.0, k * v_rail * 15.0, 1000.0 + k * 15.0, 6.0) for k in range(10)]
        assert _cf([(-20000.0, 5000.0, 990.0, 35.0)] + cruise10) == list(range(2, 12))
        assert _cf(cruise10[:5] + [(22000.0, 18000.0, 1067.0, 35.0)] + cruise10[5:]) == (
            list(range(1, 6)) + list(range(7, 12))
        )
