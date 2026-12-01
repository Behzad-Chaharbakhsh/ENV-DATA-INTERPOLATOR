"""Tier 1 Happy-Path Opaque-Box E2E Tests for Features F1..F5 (25 standalone tests)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from e2e_tests.conftest import (
    ensure_qgis_app,
    invoke_merge,
    resolve_cartography_api,
    resolve_core_io,
    resolve_engine_options_cls,
)
from e2e_tests.helpers.synthetic_urban import (
    GroundTruthPoint,
    build_collinear_walk,
    enu_to_wgs84,
    epoch_to_utc_str,
    geodesic_distance_m,
    geodesic_project,
    inject_ping_pong_spikes,
    wgs84_to_enu,
    write_generic_alias_csv,
    write_gpx_track,
    write_kml_gx_track,
    write_kml_linestring,
    write_kml_points,
    write_meteotracker_csv,
    write_plume_measures_csv,
    write_plume_positions_csv,
)

pytestmark = pytest.mark.tier1


# ===========================================================================
# Feature F1 — Schema-Adaptive CSV Ingestion & Sanitization (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f01_plume_flow2_csv_ingestion(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(duration_s=1140, fix_step_s=285, measure_step_s=60)
    m_csv = write_plume_measures_csv(tmp_path / "measures.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "positions.csv", camp.sparse_fixes)

    measures, fields, diag = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    assert len(measures) == 20
    assert "NO2 (ppb)" in fields
    assert "pm 2.5 (ug/m3)" in fields
    assert measures[0].numeric_values["pm 2.5 (ug/m3)"] == pytest.approx(13.20, abs=1e-4)
    assert all(
        measures[i].timestamp < measures[i + 1].timestamp for i in range(len(measures) - 1)
    )
    assert isinstance(diag, dict)
    assert len(positions) == 5
    assert positions[0].latitude == pytest.approx(camp.origin_lat, abs=1e-7)
    assert positions[0].longitude == pytest.approx(camp.origin_lon, abs=1e-7)


@pytest.mark.tier1
def test_t1_f01_meteotracker_combined_schema_ingestion(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518300.0
    rows = []
    for i in range(10):
        ts = t0 + i * 15.0
        lon, lat = geodesic_project(7.657120, 45.066250, 4.2 * i * 15.0, 90.0)
        rows.append(
            {
                "date": epoch_to_utc_str(ts, iso_t=True),
                "lat": f"{lat:.7f}",
                "lon": f"{lon:.7f}",
                "pm2.5": f"{11.5 + i * 0.4:.2f}",
                "pm10": f"{19.0 + i * 0.6:.2f}",
                "temp_c": "14.2",
                "speed_mps": "4.2",
                "altitude_m": "248.5",
            }
        )
    mt_csv = write_meteotracker_csv(tmp_path / "meteotracker.csv", rows)

    measures, fields, _ = load_measures_csv(mt_csv)
    positions = load_positions_file(mt_csv)
    assert len(measures) == 10
    assert abs(measures[0].timestamp - t0) < 1e-2
    assert len(positions) == 10
    assert positions[0].speed_mps == pytest.approx(4.2, abs=1e-2)
    assert positions[0].altitude_m == pytest.approx(248.5, abs=1e-2)

    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.resolved_count == 10


@pytest.mark.tier1
def test_t1_f01_generic_column_aliases_and_quality_fields(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518300
    # Unsorted measure rows using epoch / utc aliases
    m_rows = [
        {"epoch": str(t0 + 40), "utc": epoch_to_utc_str(t0 + 40), "co2_ppm": "432.5"},
        {"epoch": str(t0), "utc": epoch_to_utc_str(t0), "co2_ppm": "418.0"},
        {"epoch": str(t0 + 20), "utc": epoch_to_utc_str(t0 + 20), "co2_ppm": "425.1"},
    ]
    m_csv = write_generic_alias_csv(
        tmp_path / "generic_m.csv", m_rows, ["epoch", "utc", "co2_ppm"]
    )

    p_rows = []
    for i in range(6):
        ts = t0 + i * 10
        lon, lat = geodesic_project(7.657120, 45.066250, 1.8 * i * 10.0, 90.0)
        p_rows.append(
            {
                "time": str(ts),
                "lng": f"{lon:.7f}",
                "lat": f"{lat:.7f}",
                "hdop": "0.9",
                "accuracy": "4.5",
                "speed": "1.8",
                "altitude": "251.0",
            }
        )
    p_csv = write_generic_alias_csv(
        tmp_path / "generic_p.csv",
        p_rows,
        ["time", "lng", "lat", "hdop", "accuracy", "speed", "altitude"],
    )

    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    assert [m.timestamp for m in measures] == [float(t0), float(t0 + 20), float(t0 + 40)]
    assert "co2_ppm" in fields
    assert len(positions) == 6
    assert positions[0].longitude == pytest.approx(7.657120, abs=1e-6)
    assert positions[0].accuracy_m == pytest.approx(4.5, abs=1.0)
    assert positions[0].speed_mps == pytest.approx(1.8, abs=1e-3)
    assert positions[0].altitude_m == pytest.approx(251.0, abs=1e-3)


@pytest.mark.tier1
def test_t1_f01_millisecond_and_fractional_epoch_parsing(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    m_csv = write_generic_alias_csv(
        tmp_path / "ms_measures.csv",
        [
            {"timestamp": "1771518300250", "pm25": "12.4"},
            {"timestamp": "1771518310750", "pm25": "13.1"},
        ],
        ["timestamp", "pm25"],
    )
    p_csv = write_generic_alias_csv(
        tmp_path / "frac_positions.csv",
        [
            {"timestamp": "1771518300.25", "latitude": "45.066250", "longitude": "7.657120"},
            {"timestamp": "1771518330.75", "latitude": "45.066250", "longitude": "7.657600"},
        ],
        ["timestamp", "latitude", "longitude"],
    )

    measures, _, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)
    assert measures[0].timestamp == pytest.approx(1771518300.25, abs=1e-3)
    assert measures[1].timestamp == pytest.approx(1771518310.75, abs=1e-3)
    assert positions[0].timestamp == pytest.approx(1771518300.25, abs=1e-3)
    assert positions[1].timestamp == pytest.approx(1771518330.75, abs=1e-3)


@pytest.mark.tier1
def test_t1_f01_cotimestamped_gnss_inverse_variance_fusion(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518300
    lon_a, lat_a = 7.657120, 45.066250
    lon_b, lat_b = geodesic_project(lon_a, lat_a, 100.0, 90.0)
    lon_next, lat_next = geodesic_project(lon_a, lat_a, 60.0, 90.0)

    p_csv = write_generic_alias_csv(
        tmp_path / "cotime_pos.csv",
        [
            {
                "timestamp": str(t0),
                "latitude": f"{lat_a:.8f}",
                "longitude": f"{lon_a:.8f}",
                "accuracy_m": "5.0",
            },
            {
                "timestamp": str(t0),
                "latitude": f"{lat_b:.8f}",
                "longitude": f"{lon_b:.8f}",
                "accuracy_m": "15.0",
            },
            {
                "timestamp": str(t0 + 60),
                "latitude": f"{lat_next:.8f}",
                "longitude": f"{lon_next:.8f}",
                "accuracy_m": "5.0",
            },
        ],
        ["timestamp", "latitude", "longitude", "accuracy_m"],
    )
    m_csv = write_plume_measures_csv(tmp_path / "cotime_m.csv", [float(t0)])
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)
    result = invoke_merge(measures, positions, fields)

    rec = result.records[0]
    assert rec.latitude is not None and rec.longitude is not None
    # w_A = 1/25 = 0.04, w_B = 1/225 = 0.004444 -> fused Easting = 10.0 m (NOT 50 m or 100 m)
    dist_from_a = geodesic_distance_m(lon_a, lat_a, rec.longitude, rec.latitude)
    assert dist_from_a == pytest.approx(10.0, abs=2.0)


# ===========================================================================
# Feature F2 — KML & GPX Trajectory Parsing & Reference Layer (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f02_kml_point_placemarks_with_timestamps(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(duration_s=150, speed_mps=1.5, fix_step_s=30, measure_step_s=10)
    kml_path = write_kml_points(tmp_path / "pts.kml", camp.sparse_fixes)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)

    positions = load_positions_file(kml_path)
    assert len(positions) == 6
    assert abs(positions[0].timestamp - camp.sparse_fixes[0].timestamp) <= 0.5
    assert positions[0].altitude_m == pytest.approx(245.0, abs=0.5)

    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(measures, positions, fields)
    for rec in result.records:
        gt = camp.truth_1hz[int(round(rec.timestamp))]
        err_m = geodesic_distance_m(gt.lon, gt.lat, rec.longitude, rec.latitude)
        assert err_m <= 0.6


@pytest.mark.tier1
def test_t1_f02_kml_linestring_timespan_trajectory(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(
        t0=1771518300.0, duration_s=120, speed_mps=1.0, fix_step_s=30, measure_step_s=30
    )
    kml_path = write_kml_linestring(tmp_path / "line.kml", camp.sparse_fixes)
    positions = load_positions_file(kml_path)

    assert len(positions) == 5
    assert positions[0].timestamp == pytest.approx(1771518300.0, abs=0.5)
    assert positions[-1].timestamp == pytest.approx(1771518420.0, abs=0.5)
    for pos, gt in zip(positions, camp.sparse_fixes):
        assert abs(pos.timestamp - gt.timestamp) <= 1.0
        assert geodesic_distance_m(pos.longitude, pos.latitude, gt.lon, gt.lat) <= 0.2


@pytest.mark.tier1
def test_t1_f02_kml_gx_track_ingestion(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(
        t0=1771518300.0, duration_s=120, speed_mps=1.5, fix_step_s=30, measure_step_s=30
    )
    gx_path = write_kml_gx_track(tmp_path / "gx_track.kml", camp.sparse_fixes)
    positions = load_positions_file(gx_path)

    assert len(positions) == 5
    assert positions[0].timestamp == pytest.approx(1771518300.0, abs=0.5)
    assert positions[-1].timestamp == pytest.approx(1771518420.0, abs=0.5)
    assert geodesic_distance_m(
        positions[2].longitude,
        positions[2].latitude,
        camp.sparse_fixes[2].lon,
        camp.sparse_fixes[2].lat,
    ) <= 0.25
    assert positions[2].altitude_m == pytest.approx(245.0, abs=0.5)


@pytest.mark.tier1
def test_t1_f02_gpx_trkpt_trajectory_ingestion(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(
        t0=1771518300.0, duration_s=210, speed_mps=1.5, fix_step_s=30, measure_step_s=30
    )
    fixes_ele = [f._replace(altitude_m=245.5) for f in camp.sparse_fixes]
    gpx_path = write_gpx_track(tmp_path / "track.gpx", fixes_ele, as_waypoints=False)

    positions = load_positions_file(gpx_path)
    assert len(positions) == 8
    for pos, gt in zip(positions, fixes_ele):
        assert abs(pos.timestamp - gt.timestamp) <= 0.1
        assert geodesic_distance_m(pos.longitude, pos.latitude, gt.lon, gt.lat) <= 0.1
        assert pos.altitude_m == pytest.approx(245.5, abs=0.2)


@pytest.mark.tier1
def test_t1_f02_reference_kml_overlay_in_layer_bundle(tmp_path: Path, qgis_project) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    build_trajectory_layers, _ = resolve_cartography_api()

    camp = build_collinear_walk(duration_s=150, fix_step_s=30, measure_step_s=15)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    ref_kml = write_kml_points(tmp_path / "ref.kml", camp.sparse_fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)
    result = invoke_merge(measures, positions, fields)

    bundle = build_trajectory_layers(result, qgis_project, kml_path=ref_kml)
    assert bundle.kml_layer is not None
    assert bundle.kml_layer.isValid() is True
    assert bundle.kml_layer.featureCount() == 6
    grp = qgis_project.layerTreeRoot().findGroup(bundle.group_name)
    assert grp is not None
    assert grp.findLayer(bundle.kml_layer.id()) is not None


# ===========================================================================
# Feature F3 — Exact WGS84 Ellipsoidal Geodesy & Safe Metric Projection (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f03_wgs84_ellipsoidal_distance_beats_spherical_haversine(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000.0
    lat = 45.062500
    lon1, lon2 = 7.577642, 7.692750
    wgs84_dist = geodesic_distance_m(lon1, lat, lon2, lat)  # ~9068.8 m vs 9043.5 m sphere

    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), lon1, lat, 0.0, 0.0, 15.0, 90.0),
        GroundTruthPoint(
            t0 + 600.0, epoch_to_utc_str(t0 + 600.0), lon2, lat, wgs84_dist, 0.0, 15.0, 90.0
        ),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0, t0 + 300.0, t0 + 600.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    seg_len = sum(s.length_m for s in result.segments)
    assert abs(seg_len - wgs84_dist) <= 3.0
    if result.records[1].anchor_distance_m is not None:
        # Anchor distance (either chord span or distance to nearest anchor) uses WGS84 meters
        val = result.records[1].anchor_distance_m
        assert (abs(val - wgs84_dist) <= 3.0) or (abs(val - 0.5 * wgs84_dist) <= 2.0)


@pytest.mark.tier1
def test_t1_f03_zero_degree_anisotropy_at_45n_diagonal_walk(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    camp = build_collinear_walk(
        duration_s=100, speed_mps=2.0, azimuth_deg=45.0, fix_step_s=100, measure_step_s=50
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(interpolation_method="turn_damped_pchip", prefer_network=False),
    )
    mid = result.records[1]
    exp_lon, exp_lat = geodesic_project(camp.origin_lon, camp.origin_lat, 100.0, 45.0)
    assert geodesic_distance_m(mid.longitude, mid.latitude, exp_lon, exp_lat) <= 0.30
    assert mid.azimuth_deg == pytest.approx(45.0, abs=1.0)


@pytest.mark.tier1
def test_t1_f03_northern_hemisphere_utm_detection_turin(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(origin_lon=7.657120, origin_lat=45.066250)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.detected_projected_epsg == 32632


@pytest.mark.tier1
def test_t1_f03_southern_hemisphere_utm_detection_melbourne(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(
        duration_s=180,
        speed_mps=1.5,
        azimuth_deg=90.0,
        fix_step_s=60,
        measure_step_s=30,
        origin_lon=144.9631,
        origin_lat=-37.8136,
        utm_epsg=32755,
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.detected_projected_epsg == 32755
    for rec in result.records:
        gt = camp.truth_1hz[int(round(rec.timestamp))]
        assert geodesic_distance_m(rec.longitude, rec.latitude, gt.lon, gt.lat) <= 0.30


@pytest.mark.tier1
def test_t1_f03_cardinal_azimuth_clockwise_from_north(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000.0
    # 4 sequential straight legs: North (0°), East (90°), South (180°), West (270°)
    pts_enu = [
        (0.0, 0.0, 0.0),
        (120.0, 0.0, 240.0),
        (240.0, 240.0, 240.0),
        (360.0, 240.0, 0.0),
        (480.0, 0.0, 0.0),
    ]
    fixes: list[GroundTruthPoint] = []
    for dt_s, e_m, n_m in pts_enu:
        lon, lat = enu_to_wgs84(e_m, n_m)
        fixes.append(
            GroundTruthPoint(t0 + dt_s, epoch_to_utc_str(t0 + dt_s), lon, lat, e_m, n_m, 2.0, 0.0)
        )
    mid_epochs = [t0 + 60.0, t0 + 180.0, t0 + 300.0, t0 + 420.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", mid_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    EngineOptions = resolve_engine_options_cls()
    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(interpolation_method="turn_damped_pchip", prefer_network=False),
    )
    assert all(0.0 <= r.azimuth_deg < 360.0 for r in result.records)
    az_n = result.records[0].azimuth_deg
    assert az_n <= 2.5 or az_n >= 357.5
    assert result.records[1].azimuth_deg == pytest.approx(90.0, abs=2.5)
    assert result.records[2].azimuth_deg == pytest.approx(180.0, abs=2.5)
    assert result.records[3].azimuth_deg == pytest.approx(270.0, abs=2.5)


# ===========================================================================
# Feature F4 — GNSS Multipath & Cell Ping-Pong Outlier Gate (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f04_single_urban_canyon_ping_pong_spike_filtered(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=240, speed_mps=1.5, fix_step_s=30, measure_step_s=30)
    spiky = inject_ping_pong_spikes(camp.sparse_fixes, [(4, 0.0, 180.0)])
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(enable_spike_filter=True)
    )
    assert result.diagnostics.multipath_outliers_flagged == 1
    assert len(result.flagged_outliers) == 1
    assert result.flagged_outliers[0].is_outlier is True

    rec_at_spike = [r for r in result.records if abs(r.timestamp - (camp.measure_epochs[4])) < 1.0][0]
    gt = camp.truth_1hz[int(round(rec_at_spike.timestamp))]
    assert geodesic_distance_m(rec_at_spike.longitude, rec_at_spike.latitude, gt.lon, gt.lat) <= 1.5


@pytest.mark.tier1
def test_t1_f04_consecutive_multipoint_ping_pong_burst_iterative_clean(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=135, speed_mps=1.4, fix_step_s=15, measure_step_s=15)
    spiky = inject_ping_pong_spikes(camp.sparse_fixes, [(4, 0.0, 420.0), (5, 0.0, -200.0)])
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(enable_spike_filter=True)
    )
    assert result.diagnostics.multipath_outliers_flagged == 2
    assert result.diagnostics.clean_positions_used == 8
    for idx in (4, 5):
        rec = result.records[idx]
        gt = camp.truth_1hz[int(round(rec.timestamp))]
        assert geodesic_distance_m(rec.longitude, rec.latitude, gt.lon, gt.lat) <= 2.0


@pytest.mark.tier1
def test_t1_f04_super_kinematic_reversal_spike_rejected(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=80, speed_mps=10.0, fix_step_s=10, measure_step_s=10)
    spiky = inject_ping_pong_spikes(camp.sparse_fixes, [(4, -750.0, 0.0)])
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(enable_spike_filter=True)
    )
    assert result.diagnostics.multipath_outliers_flagged == 1
    assert len(result.flagged_outliers[0].outlier_reason) > 0
    assert result.records[4].speed_mps == pytest.approx(10.0, abs=2.0)


@pytest.mark.tier1
def test_t1_f04_outlier_audit_preservation_in_merge_result(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=330, speed_mps=1.5, fix_step_s=30, measure_step_s=30)
    spiky = inject_ping_pong_spikes(
        camp.sparse_fixes, [(2, 0.0, 200.0), (6, 0.0, -210.0), (9, 0.0, 195.0)]
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(enable_spike_filter=True)
    )
    assert result.diagnostics.total_positions_raw == 12
    assert result.diagnostics.multipath_outliers_flagged == 3
    assert result.diagnostics.clean_positions_used == 9
    assert len(result.flagged_outliers) == 3
    assert len(result.clean_positions) == 9
    clean_rows = {p.source_row for p in result.clean_positions}
    outlier_rows = {p.source_row for p in result.flagged_outliers}
    assert clean_rows.isdisjoint(outlier_rows)


@pytest.mark.tier1
def test_t1_f04_disable_spike_filter_option_retains_all_fixes(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=330, speed_mps=1.5, fix_step_s=30, measure_step_s=30)
    spiky = inject_ping_pong_spikes(
        camp.sparse_fixes, [(2, 0.0, 200.0), (6, 0.0, -210.0), (9, 0.0, 195.0)]
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(enable_spike_filter=False)
    )
    assert result.diagnostics.multipath_outliers_flagged == 0
    assert len(result.flagged_outliers) == 0
    assert len(result.clean_positions) == 12
    rec2 = result.records[2]
    assert geodesic_distance_m(rec2.longitude, rec2.latitude, spiky[2].lon, spiky[2].lat) <= 5.0


# ===========================================================================
# Feature F5 — Stay-Point Clustering & 5-Regime Space-Time Prism (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f05_exact_match_regime_within_5s_threshold(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    camp = build_collinear_walk(t0=t0, duration_s=120, speed_mps=2.0, fix_step_s=60, measure_step_s=30)
    m_epochs = [t0, t0 + 4.0, t0 + 30.0, t0 + 60.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(exact_match_seconds=5.0)
    )
    assert result.records[0].regime == "exact_match"
    assert result.records[0].location_method == "exact_match"
    assert result.records[1].regime == "exact_match"
    assert result.records[2].regime == "transit_interpolated"
    assert result.records[3].regime == "exact_match"


@pytest.mark.tier1
def test_t1_f05_dwell_hold_m_estimator_robust_centroid(tmp_path: Path) -> None:
    ensure_qgis_app()
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    fixes: list[GroundTruthPoint] = []
    offsets = [
        (0.5, -0.5),
        (-0.8, 0.4),
        (1.1, 0.2),
        (-0.3, -0.9),
        (22.0, 0.0),  # single mild 22 m drift fix within 30 m radius
        (0.4, 0.6),
        (-0.6, -0.2),
        (0.2, 0.8),
        (-0.4, 0.1),
        (0.1, -0.3),
    ]
    for i, (de, dn) in enumerate(offsets):
        ts = t0 + i * 30.0
        lon, lat = enu_to_wgs84(de, dn)
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat, de, dn, 0.0, 0.0))

    m_epochs = [t0 + 15.0 + i * 30.0 for i in range(8)]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(dwell_radius_m=30.0, dwell_min_seconds=180.0, enable_spike_filter=False),
    )
    assert result.diagnostics.dwell_clusters_found >= 1
    for rec in result.records:
        assert rec.regime == "dwell_hold"
        assert rec.location_method == "dwell_cluster"
        assert rec.movement_mode == "stationary"
        assert rec.dwell_cluster_id is not None
        e_hat, n_hat = wgs84_to_enu(rec.longitude, rec.latitude)
        assert math.hypot(e_hat, n_hat) <= 2.1


@pytest.mark.tier1
def test_t1_f05_transit_interpolated_never_short_circuited_under_240s(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000.0
    camp = build_collinear_walk(t0=t0, duration_s=180, speed_mps=2.0, fix_step_s=60, measure_step_s=15)
    interior_epochs = [t0 + s for s in (15, 30, 45, 75, 90, 105)]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", interior_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.interpolated_count == 6
    prev_lon = -999.0
    for rec in result.records:
        assert rec.regime == "transit_interpolated"
        assert rec.longitude > prev_lon
        prev_lon = rec.longitude
        gt = camp.truth_1hz[int(round(rec.timestamp))]
        assert geodesic_distance_m(rec.longitude, rec.latitude, gt.lon, gt.lat) <= 0.35


@pytest.mark.tier1
def test_t1_f05_boundary_hold_regime_within_buffer_of_long_gap(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    fixes = []
    for s in (0, 150, 300):
        lon, lat = enu_to_wgs84(1.5 * s, 0.0)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, 1.5 * s, 0.0, 1.5, 90.0))
    for s in (7500, 7650):
        e_m = 4450.0 + 1.5 * (s - 7500)
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, e_m, 0.0, 1.5, 90.0))

    m_epochs = [t0 + 300.0, t0 + 345.0, t0 + 7440.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(max_interpolation_gap_seconds=1800.0, boundary_hold_seconds=90.0),
    )
    r_exact, r_after, r_before = result.records
    assert r_exact.regime == "exact_match"
    for rb, anchor in ((r_after, fixes[2]), (r_before, fixes[3])):
        assert rb.regime == "boundary_hold"
        assert rb.location_method == "boundary_anchor_hold"
        assert rb.latitude is not None and rb.longitude is not None
        assert geodesic_distance_m(rb.longitude, rb.latitude, anchor.lon, anchor.lat) <= 5.0
        assert rb.uncertainty_radius_95_m > r_exact.uncertainty_radius_95_m


@pytest.mark.tier1
def test_t1_f05_unresolved_gap_returns_none_coords_and_zero_confidence(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    fixes = []
    for s in (0, 150, 300):
        lon, lat = enu_to_wgs84(1.5 * s, 0.0)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, 1.5 * s, 0.0, 1.5, 90.0))
    for s in (7500, 7650):
        e_m = 4450.0 + 1.5 * (s - 7500)
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, e_m, 0.0, 1.5, 90.0))

    interior_gap_epochs = [t0 + s for s in (1500, 2500, 3900, 5000, 6200)]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", interior_gap_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(
            max_interpolation_gap_seconds=1800.0,
            boundary_hold_seconds=90.0,
            allow_coarse_long_gap_hold=False,
        ),
    )
    assert result.diagnostics.unresolved_count == 5
    for rec in result.records:
        assert rec.regime == "unresolved_gap"
        assert rec.location_method == "unresolved"
        assert rec.latitude is None
        assert rec.longitude is None
        assert rec.uncertainty_radius_95_m is None
        assert rec.confidence_score == 0
        assert rec.numeric_values["NO2 (ppb)"] is not None
