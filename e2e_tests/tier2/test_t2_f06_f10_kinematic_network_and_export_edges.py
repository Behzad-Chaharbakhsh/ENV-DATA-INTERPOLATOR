"""Tier 2 Kinematic, Network, Uncertainty, CV & Export Edge Tests for F6..F10 (25 standalone tests)."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import pytest

from e2e_tests.conftest import (
    ensure_qgis_app,
    invoke_cross_validator,
    invoke_merge,
    resolve_cartography_api,
    resolve_core_io,
    resolve_engine_options_cls,
)
from e2e_tests.helpers.local_osrm_server import LocalOsrmServer
from e2e_tests.helpers.synthetic_urban import (
    GroundTruthPoint,
    build_collinear_walk,
    build_curved_arterial,
    build_disconnected_road_layer,
    build_empty_road_layer,
    build_oneway_loop_layer,
    build_orthogonal_corner_turn,
    build_urban_grid_layer,
    enu_to_wgs84,
    epoch_to_utc_str,
    geodesic_distance_m,
    inject_ping_pong_spikes,
    wgs84_to_enu,
    write_generic_alias_csv,
    write_plume_measures_csv,
    write_plume_positions_csv,
)

pytestmark = pytest.mark.tier2


# ===========================================================================
# Feature F6 — Free-Space Kinematic Interpolation Edge Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f06_180deg_hairpin_uturn_zero_overshoot_past_apex(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_orthogonal_corner_turn(
        leg_seconds=60, speed_mps=2.0, turn_deg=180.0, fix_step_s=20, measure_step_s=5
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(
            interpolation_method="turn_damped_pchip",
            enable_spike_filter=False,
            prefer_network=False,
        ),
    )
    eastings = [wgs84_to_enu(r.longitude, r.latitude)[0] for r in result.records]
    assert max(eastings) <= 120.30, f"Hairpin U-turn overshot apex 120 m: max E={max(eastings)}"


@pytest.mark.tier2
def test_t2_f06_uneven_3s_burst_then_600s_gap_no_runge_ringing(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    fixes = []
    for s in (0, 3, 6, 9, 609):
        e_m = 1.5 * s
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, e_m, 0.0, 1.5, 90.0))

    m_epochs = [t0 + s for s in range(39, 609, 30)]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(interpolation_method="turn_damped_pchip", prefer_network=False),
    )
    prev_e = 13.5
    for rec in result.records:
        e_m, n_m = wgs84_to_enu(rec.longitude, rec.latitude)
        assert prev_e < e_m <= 913.5
        assert abs(n_m) <= 0.30
        prev_e = e_m


@pytest.mark.tier2
def test_t2_f06_minimal_two_anchor_transit_segment(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 2.0, 90.0),
        GroundTruthPoint(
            t0 + 100.0, epoch_to_utc_str(t0 + 100.0), *enu_to_wgs84(200.0, 0.0), 200.0, 0.0, 2.0, 90.0
        ),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + 25.0, t0 + 50.0, t0 + 75.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    for method in ("turn_damped_pchip", "kalman_rts"):
        res = invoke_merge(
            measures,
            positions,
            fields,
            options=EngineOptions(interpolation_method=method, prefer_network=False),
        )
        eastings = [wgs84_to_enu(r.longitude, r.latitude)[0] for r in res.records]
        for got_e, exp_e in zip(eastings, (50.0, 100.0, 150.0)):
            assert abs(got_e - exp_e) <= 1.5


@pytest.mark.tier2
def test_t2_f06_collinear_constant_velocity_exact_reproduction(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(
        duration_s=200, speed_mps=2.5, azimuth_deg=35.0, fix_step_s=40, measure_step_s=10
    )
    interior_epochs = [ts for ts in camp.measure_epochs if int(round(ts - camp.measure_epochs[0])) % 40 != 0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", interior_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(interpolation_method="turn_damped_pchip", prefer_network=False),
    )
    for rec in result.records:
        gt = camp.truth_1hz[int(round(rec.timestamp))]
        assert geodesic_distance_m(rec.longitude, rec.latitude, gt.lon, gt.lat) <= 0.15


@pytest.mark.tier2
def test_t2_f06_stationary_to_fast_vehicle_departure_monotonicity(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    fixes = []
    for s in (0, 40, 80, 120, 160, 200):
        lon, lat = enu_to_wgs84(0.0, 0.0)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, 0.0, 0.0, 0.0, 0.0))
    for s, e_m in ((230, 450.0), (260, 900.0)):
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, e_m, 0.0, 15.0, 90.0))

    m_epochs = [t0 + s for s in range(200, 265, 5)]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(interpolation_method="turn_damped_pchip", prefer_network=False),
    )
    eastings = [wgs84_to_enu(r.longitude, r.latitude)[0] for r in result.records]
    assert min(eastings) >= -0.25
    assert all(eastings[i] <= eastings[i + 1] + 0.05 for i in range(len(eastings) - 1))


# ===========================================================================
# Feature F7 — Road Network & OSRM Edge Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f07_empty_road_layer_zero_feature_null_island_trap_guard(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    empty_layer = build_empty_road_layer()

    camp = build_collinear_walk(duration_s=120, fix_step_s=60, measure_step_s=20)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(interpolation_method="offline_hmm_network", prefer_network=True),
        road_layer=empty_layer,
    )
    for rec in result.records:
        assert rec.latitude is not None and rec.longitude is not None
        assert 45.05 <= rec.latitude <= 45.09
        assert 7.64 <= rec.longitude <= 7.68


@pytest.mark.tier2
def test_t2_f07_oneway_street_enforced_for_driving_ignored_for_walking(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    loop_origin_lon, loop_origin_lat = 7.657000, 45.066250
    oneway_loop = build_oneway_loop_layer(origin_lon=loop_origin_lon, origin_lat=loop_origin_lat)

    t0 = 1771518000.0
    lon_start, lat_start = enu_to_wgs84(142.0, 0.0, loop_origin_lon, loop_origin_lat)
    lon_end, lat_end = enu_to_wgs84(16.0, 0.0, loop_origin_lon, loop_origin_lat)
    opts = EngineOptions(interpolation_method="offline_hmm_network", prefer_network=True)

    # Run A: Pedestrian (~1.33 m/s) walks counter-flow along South sidewalk
    walk_rows = [
        {
            "timestamp": str(int(t0)),
            "latitude": f"{lat_start:.8f}",
            "longitude": f"{lon_start:.8f}",
            "speed_mps": "1.3",
        },
        {
            "timestamp": str(int(t0 + 95)),
            "latitude": f"{lat_end:.8f}",
            "longitude": f"{lon_end:.8f}",
            "speed_mps": "1.3",
        },
    ]
    pw_csv = write_generic_alias_csv(
        tmp_path / "pw.csv", walk_rows, ["timestamp", "latitude", "longitude", "speed_mps"]
    )
    mw_csv = write_plume_measures_csv(tmp_path / "mw.csv", [t0 + 47.5])
    mw, fw, _ = load_measures_csv(mw_csv)
    res_walk = invoke_merge(mw, load_positions_file(pw_csv), fw, options=opts, road_layer=oneway_loop)
    _, n_walk = wgs84_to_enu(
        res_walk.records[0].longitude, res_walk.records[0].latitude, loop_origin_lon, loop_origin_lat
    )
    assert abs(n_walk) <= 5.0

    # Run B: Driving (~12.0 m/s) obeys oneway='FT' and takes northern N=+100m loop
    drive_rows = [
        {
            "timestamp": str(int(t0)),
            "latitude": f"{lat_start:.8f}",
            "longitude": f"{lon_start:.8f}",
            "speed_mps": "12.0",
        },
        {
            "timestamp": str(int(t0 + 32)),
            "latitude": f"{lat_end:.8f}",
            "longitude": f"{lon_end:.8f}",
            "speed_mps": "12.0",
        },
    ]
    pd_csv = write_generic_alias_csv(
        tmp_path / "pd.csv", drive_rows, ["timestamp", "latitude", "longitude", "speed_mps"]
    )
    md_csv = write_plume_measures_csv(tmp_path / "md.csv", [t0 + 16.0])
    md, fd, _ = load_measures_csv(md_csv)
    res_drive = invoke_merge(md, load_positions_file(pd_csv), fd, options=opts, road_layer=oneway_loop)
    _, n_drive = wgs84_to_enu(
        res_drive.records[0].longitude,
        res_drive.records[0].latitude,
        loop_origin_lon,
        loop_origin_lat,
    )
    assert n_drive >= 60.0


@pytest.mark.tier2
def test_t2_f07_disconnected_road_components_graceful_fallback(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    disc_layer = build_disconnected_road_layer()

    t0 = 1771518000.0
    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(50.0, 0.0), 50.0, 0.0, 2.5, 90.0),
        GroundTruthPoint(
            t0 + 100.0, epoch_to_utc_str(t0 + 100.0), *enu_to_wgs84(300.0, 0.0), 300.0, 0.0, 2.5, 90.0
        ),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + 50.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(interpolation_method="offline_hmm_network", prefer_network=True),
        road_layer=disc_layer,
    )
    mid = result.records[0]
    assert mid.location_method in {"turn_damped_pchip", "kalman_rts"}
    e_m, _ = wgs84_to_enu(mid.longitude, mid.latitude)
    assert abs(e_m - 175.0) <= 6.0


@pytest.mark.tier2
def test_t2_f07_off_road_park_trajectory_beyond_max_snap_distance(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    grid = build_urban_grid_layer(n_blocks_x=2, n_blocks_y=2, block_size_m=100.0)

    t0 = 1771518000.0
    fixes = [
        GroundTruthPoint(
            t0, epoch_to_utc_str(t0), *enu_to_wgs84(20.0, -250.0), 20.0, -250.0, 1.5, 90.0
        ),
        GroundTruthPoint(
            t0 + 80.0,
            epoch_to_utc_str(t0 + 80.0),
            *enu_to_wgs84(140.0, -250.0),
            140.0,
            -250.0,
            1.5,
            90.0,
        ),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + 40.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(
            interpolation_method="offline_hmm_network",
            prefer_network=True,
            max_snap_distance_m=80.0,
        ),
        road_layer=grid,
    )
    _, n_m = wgs84_to_enu(result.records[0].longitude, result.records[0].latitude)
    assert abs(n_m - (-250.0)) <= 3.0


@pytest.mark.tier2
def test_t2_f07_osrm_http_503_outage_fallback_and_user_agent_etiquette(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=120, speed_mps=1.5, fix_step_s=30, measure_step_s=15)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    with LocalOsrmServer() as srv:
        srv.set_failure_mode(status_code=503, remaining_failures=999)
        result = invoke_merge(
            measures,
            positions,
            fields,
            options=EngineOptions(
                interpolation_method="online_osrm_network",
                prefer_network=True,
                osrm_base_url=srv.base_url,
            ),
        )
        assert len(srv.requests) >= 1
        ua = srv.requests[0].user_agent.lower()
        assert len(ua) > 0 and "python-urllib" not in ua
        assert ("qgis" in ua) or ("interpolator" in ua)

    assert result.diagnostics.unresolved_count == 0
    for rec in result.records:
        gt = camp.truth_1hz[int(round(rec.timestamp))]
        assert geodesic_distance_m(rec.longitude, rec.latitude, gt.lon, gt.lat) <= 1.2


# ===========================================================================
# Feature F8 — Uncertainty & Conformal Calibration Edge Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f08_unresolved_gap_null_uncertainties_and_zero_confidence(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 1.5, 90.0),
        GroundTruthPoint(
            t0 + 10000.0,
            epoch_to_utc_str(t0 + 10000.0),
            *enu_to_wgs84(5000.0, 0.0),
            5000.0,
            0.0,
            1.5,
            90.0,
        ),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + 2500.0, t0 + 5000.0, t0 + 7500.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(allow_coarse_long_gap_hold=False)
    )
    for rec in result.records:
        assert rec.regime == "unresolved_gap"
        assert rec.uncertainty_radius_95_m is None
        assert rec.sigma_along_m is None
        assert rec.sigma_cross_m is None
        assert rec.confidence_score == 0


@pytest.mark.tier2
def test_t2_f08_exact_match_positive_anchor_accuracy_floor(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000
    p_csv = write_generic_alias_csv(
        tmp_path / "p.csv",
        [
            {
                "timestamp": str(t0),
                "latitude": "45.066250",
                "longitude": "7.657120",
                "accuracy_m": "6.0",
            }
        ],
        ["timestamp", "latitude", "longitude", "accuracy_m"],
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [float(t0)])
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    rec = result.records[0]
    assert rec.regime == "exact_match"
    assert rec.uncertainty_radius_95_m is not None and rec.uncertainty_radius_95_m >= 3.0
    assert rec.sigma_along_m is not None and rec.sigma_along_m > 0.0
    assert rec.sigma_cross_m is not None and rec.sigma_cross_m > 0.0


@pytest.mark.tier2
def test_t2_f08_small_sample_fewer_than_5_anchors_conformal_fallback(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=120, fix_step_s=60, measure_step_s=30)
    assert len(camp.sparse_fixes) == 3
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(conformal_calibrate=True)
    )
    for rec in result.records:
        assert rec.uncertainty_radius_95_m is not None
        assert math.isfinite(rec.uncertainty_radius_95_m) and rec.uncertainty_radius_95_m > 0.0


@pytest.mark.tier2
def test_t2_f08_uncalibrated_mode_conformal_false_deterministic_bounds(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=570, fix_step_s=30, measure_step_s=15)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(conformal_calibrate=False)
    )
    q_map = result.diagnostics.conformal_q95_by_mode
    assert q_map == {} or all(math.isfinite(v) for v in q_map.values())
    for rec in result.records:
        assert rec.uncertainty_radius_95_m > 0.0 and math.isfinite(rec.uncertainty_radius_95_m)
        assert 1 <= rec.confidence_score <= 100


@pytest.mark.tier2
def test_t2_f08_azimuth_normalization_west_northwest_and_stationary(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    t0 = 1771518000.0
    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 2.0, 270.0),
        GroundTruthPoint(
            t0 + 100.0, epoch_to_utc_str(t0 + 100.0), *enu_to_wgs84(-200.0, 0.0), -200.0, 0.0, 2.0, 270.0
        ),
        GroundTruthPoint(
            t0 + 200.0,
            epoch_to_utc_str(t0 + 200.0),
            *enu_to_wgs84(-341.42, 141.42),
            -341.42,
            141.42,
            2.0,
            315.0,
        ),
        GroundTruthPoint(
            t0 + 440.0,
            epoch_to_utc_str(t0 + 440.0),
            *enu_to_wgs84(-341.42, 141.42),
            -341.42,
            141.42,
            0.0,
            0.0,
        ),
    ]
    m_epochs = [t0 + 50.0, t0 + 150.0, t0 + 320.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(interpolation_method="turn_damped_pchip", prefer_network=False),
    )
    for rec in result.records:
        assert math.isfinite(rec.azimuth_deg) and (0.0 <= rec.azimuth_deg < 360.0)
    assert result.records[0].azimuth_deg == pytest.approx(270.0, abs=2.5)
    assert result.records[1].azimuth_deg == pytest.approx(315.0, abs=5.0)


# ===========================================================================
# Feature F9 — Spatial Cross-Validation Edge Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f09_fewer_than_three_positions_graceful_report(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(duration_s=60, fix_step_s=30, measure_step_s=30)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    positions = load_positions_file(p_csv)

    for subset in ([], positions[:1], positions[:2]):
        try:
            rep = invoke_cross_validator(subset)
            assert isinstance(rep.to_dict(), dict)
            assert json.dumps(rep.to_dict())
        except ValueError:
            pass


@pytest.mark.tier2
def test_t2_f09_stationary_only_positions_no_nan_improvement(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000.0
    fixes = []
    for i in range(15):
        ts = t0 + i * 30.0
        de = 0.8 * math.cos(i)
        dn = 0.8 * math.sin(i)
        lon, lat = enu_to_wgs84(de, dn)
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat, de, dn, 0.0, 0.0))

    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    positions = load_positions_file(p_csv)
    rep = invoke_cross_validator(positions)
    assert rep.best_median_error_m <= 5.0
    assert math.isfinite(rep.best_rmse_m)
    assert all(math.isfinite(m.improvement_vs_legacy_pct) for m in rep.metrics)


@pytest.mark.tier2
def test_t2_f09_outlier_contaminated_positions_cleaned_before_holdout(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=480, speed_mps=1.5, fix_step_s=20, measure_step_s=20)
    spiky = inject_ping_pong_spikes(
        camp.sparse_fixes, [(5, 0.0, 250.0), (12, 0.0, -250.0), (19, 0.0, 260.0)]
    )
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    positions = load_positions_file(p_csv)

    rep = invoke_cross_validator(
        positions, options=EngineOptions(enable_spike_filter=True), holdout_modes=["loocv"]
    )
    assert rep.best_median_error_m < 3.0
    assert rep.best_rmse_m < 10.0


@pytest.mark.tier2
def test_t2_f09_single_method_and_single_holdout_subset_filtering(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    camp = build_curved_arterial(duration_s=580, fix_step_s=20, measure_step_s=20)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    positions = load_positions_file(p_csv)

    rep = invoke_cross_validator(
        positions, methods=["kalman_rts"], holdout_modes=["block_60s"]
    )
    assert [m.method for m in rep.metrics if not m.method.startswith("legacy")] == ["kalman_rts"]
    assert all(m.holdout_mode == "block_60s" for m in rep.metrics)
    assert rep.best_method == "kalman_rts"


@pytest.mark.tier2
def test_t2_f09_qgsfeedback_cancellation_aborts_cleanly(tmp_path: Path) -> None:
    ensure_qgis_app()
    from qgis.core import QgsFeedback

    _, load_positions_file, _, _ = resolve_core_io()
    camp = build_curved_arterial(duration_s=790, fix_step_s=10, measure_step_s=10)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    positions = load_positions_file(p_csv)

    fb = QgsFeedback()
    fb.cancel()
    t_start = time.monotonic()
    rep = invoke_cross_validator(positions, feedback=fb)
    elapsed = time.monotonic() - t_start
    assert elapsed < 3.0
    assert rep is None or hasattr(rep, "metrics")


# ===========================================================================
# Feature F10 — Multi-Format Export Corner Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f10_csv_export_without_date_utc_column_zero_dictwriter_crash(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, write_merged_csv, _ = resolve_core_io()
    t0 = 1771518000
    rows = [
        {"timestamp": str(t0 + i * 30), "date": epoch_to_utc_str(t0 + i * 30), "pm25": f"{10.5 + i}"}
        for i in range(5)
    ]
    m_csv = write_generic_alias_csv(
        tmp_path / "no_date_utc.csv", rows, ["timestamp", "date", "pm25"]
    )
    camp = build_collinear_walk(t0=float(t0), duration_s=120, fix_step_s=60, measure_step_s=30)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(measures, load_positions_file(p_csv), fields)
    out_csv = tmp_path / "out.csv"
    n_written = write_merged_csv(out_csv, result)
    assert n_written == 5
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        parsed = list(csv.DictReader(fh))
    assert len(parsed) == 5
    assert parsed[0]["pm25"] == "10.5"


@pytest.mark.tier2
def test_t2_f10_row_106_float_after_105_integers_no_longlong_truncation(
    tmp_path: Path, qgis_project
) -> None:
    load_measures_csv, load_positions_file, _, write_merged_geojson = resolve_core_io()
    build_trajectory_layers, _ = resolve_cartography_api()

    t0 = 1771518000
    rows = []
    for i in range(110):
        val = "2.75" if i == 105 else str(i + 1)
        rows.append({"timestamp": str(t0 + i * 5), "sensor_val": val})
    m_csv = write_generic_alias_csv(
        tmp_path / "late_float.csv", rows, ["timestamp", "sensor_val"]
    )
    camp = build_collinear_walk(t0=float(t0), duration_s=550, fix_step_s=110, measure_step_s=5)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(measures, load_positions_file(p_csv), fields)
    assert result.field_types["sensor_val"] == "double"

    pts_geojson = tmp_path / "pts.geojson"
    write_merged_geojson(pts_geojson, result, layer_kind="points")
    fc = json.loads(pts_geojson.read_text(encoding="utf-8"))
    assert fc["features"][105]["properties"]["sensor_val"] == pytest.approx(2.75, abs=1e-6)

    bundle = build_trajectory_layers(result, qgis_project)
    feats = list(bundle.points_layer.getFeatures())
    assert float(feats[105]["sensor_val"]) == pytest.approx(2.75, abs=1e-6)


@pytest.mark.tier2
def test_t2_f10_unresolved_gap_export_in_csv_and_rfc7946_geojson(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, write_merged_csv, write_merged_geojson = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 1.5, 90.0),
        GroundTruthPoint(t0 + 60.0, epoch_to_utc_str(t0 + 60.0), *enu_to_wgs84(90.0, 0.0), 90.0, 0.0, 1.5, 90.0),
        GroundTruthPoint(
            t0 + 9000.0, epoch_to_utc_str(t0 + 9000.0), *enu_to_wgs84(5000.0, 0.0), 5000.0, 0.0, 1.5, 90.0
        ),
        GroundTruthPoint(
            t0 + 9060.0, epoch_to_utc_str(t0 + 9060.0), *enu_to_wgs84(5090.0, 0.0), 5090.0, 0.0, 1.5, 90.0
        ),
    ]
    m_epochs = [t0, t0 + 30.0, t0 + 3000.0, t0 + 4500.0, t0 + 6000.0, t0 + 9000.0, t0 + 9030.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(
        measures,
        load_positions_file(p_csv),
        fields,
        options=EngineOptions(allow_coarse_long_gap_hold=False),
    )

    out_csv = tmp_path / "merged.csv"
    assert write_merged_csv(out_csv, result) == 7
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 7
    assert rows[2]["latitude"] == "" and rows[2]["longitude"] == ""

    out_geojson = tmp_path / "pts.geojson"
    write_merged_geojson(out_geojson, result, layer_kind="points")
    fc = json.loads(out_geojson.read_text(encoding="utf-8"))
    for feat in fc["features"]:
        geom = feat["geometry"]
        if geom is not None:
            lon, lat = geom["coordinates"][:2]
            assert lon is not None and lat is not None
            assert not (lon == 0.0 and lat == 0.0)


@pytest.mark.tier2
def test_t2_f10_unicode_commas_and_quotes_lossless_export(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, write_merged_csv, write_merged_geojson = resolve_core_io()
    t0 = 1771518000
    tricky_note = 'Via Po, "Portici" — Torino Nord'
    m_csv = write_generic_alias_csv(
        tmp_path / "unicode.csv",
        [{"timestamp": str(t0), "PM2.5 (µg/m³)": "18.4", "station_note": tricky_note}],
        ["timestamp", "PM2.5 (µg/m³)", "station_note"],
    )
    p_csv = write_plume_positions_csv(
        tmp_path / "p.csv",
        [GroundTruthPoint(float(t0), epoch_to_utc_str(t0), 7.657120, 45.066250, 0.0, 0.0, 0.0, 0.0)],
    )
    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(measures, load_positions_file(p_csv), fields)

    out_csv = tmp_path / "u_out.csv"
    write_merged_csv(out_csv, result)
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        row0 = list(csv.DictReader(fh))[0]
    assert row0["station_note"] == tricky_note
    assert "PM2.5 (µg/m³)" in row0

    out_gj = tmp_path / "u_out.geojson"
    write_merged_geojson(out_gj, result, layer_kind="points")
    props = json.loads(out_gj.read_text(encoding="utf-8"))["features"][0]["properties"]
    assert props["station_note"] == tricky_note
    assert props["PM2.5 (µg/m³)"] == pytest.approx(18.4, abs=1e-6)


@pytest.mark.tier2
def test_t2_f10_all_unresolved_empty_spatial_export_graceful(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, write_merged_csv, write_merged_geojson = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    t0 = 1771518000.0
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + i * 60.0 for i in range(5)])
    measures, fields, _ = load_measures_csv(m_csv)
    try:
        result = invoke_merge(measures, [], fields)
    except ValueError:
        far_p = write_plume_positions_csv(
            tmp_path / "far_p.csv",
            [
                GroundTruthPoint(
                    t0 + 18000.0,
                    epoch_to_utc_str(t0 + 18000.0),
                    7.657120,
                    45.066250,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ),
            ],
        )
        result = invoke_merge(
            measures,
            load_positions_file(far_p),
            fields,
            options=EngineOptions(allow_coarse_long_gap_hold=False),
        )

    assert result.diagnostics.resolved_count == 0
    assert len(result.segments) == 0
    out_csv = tmp_path / "unres.csv"
    assert write_merged_csv(out_csv, result) == 5

    for kind in ("points", "routes", "uncertainty"):
        gj_path = tmp_path / f"empty_{kind}.geojson"
        write_merged_geojson(gj_path, result, layer_kind=kind)
        fc = json.loads(gj_path.read_text(encoding="utf-8"))
        assert fc["type"] == "FeatureCollection"
        assert isinstance(fc["features"], list)
