"""Tier 2 Boundary, Corner-Case & Corruption E2E Tests for Features F1..F5 (25 standalone tests)."""

from __future__ import annotations

import importlib.abc
import math
import sys
from pathlib import Path

import pytest

from e2e_tests.conftest import (
    invoke_merge,
    resolve_cartography_api,
    resolve_core_io,
    resolve_engine_options_cls,
)
from e2e_tests.helpers.synthetic_urban import (
    GroundTruthPoint,
    PLUME_FIELDNAMES,
    build_collinear_walk,
    build_relocation_gap,
    enu_to_wgs84,
    epoch_to_utc_str,
    geodesic_distance_m,
    geodesic_project,
    inject_ping_pong_spikes,
    write_generic_alias_csv,
    write_gpx_track,
    write_kml_gx_track,
    write_kml_points,
    write_plume_measures_csv,
    write_plume_positions_csv,
)

pytestmark = pytest.mark.tier2


# ===========================================================================
# Feature F1 — CSV Ingestion Boundaries & Corruptions (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f01_rejects_nan_inf_and_out_of_bounds_coordinates(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000
    rows = [
        {"timestamp": str(t0), "latitude": "45.066250", "longitude": "7.657120"},
        {"timestamp": str(t0 + 10), "latitude": "NaN", "longitude": "7.657200"},
        {"timestamp": str(t0 + 20), "latitude": "45.066300", "longitude": "inf"},
        {"timestamp": str(t0 + 30), "latitude": "-inf", "longitude": "7.657400"},
        {"timestamp": str(t0 + 40), "latitude": "45.066500", "longitude": "7.657600"},
        {"timestamp": str(t0 + 50), "latitude": "91.0001", "longitude": "7.657800"},
        {"timestamp": str(t0 + 60), "latitude": "45.066700", "longitude": "-180.5"},
        {"timestamp": str(t0 + 70), "latitude": "45.066900", "longitude": "7.658000"},
    ]
    bad_csv = write_generic_alias_csv(
        tmp_path / "bad_coords.csv", rows, ["timestamp", "latitude", "longitude"]
    )
    positions = load_positions_file(bad_csv)
    assert len(positions) == 3
    for p in positions:
        assert math.isfinite(p.latitude) and math.isfinite(p.longitude)
        assert -90.0 <= p.latitude <= 90.0 and -180.0 <= p.longitude <= 180.0


@pytest.mark.tier2
def test_t2_f01_rejects_null_island_zero_zero_coordinates(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(duration_s=120, fix_step_s=30, measure_step_s=30)
    rows = [
        {"timestamp": str(int(camp.sparse_fixes[0].timestamp) - 20), "latitude": "0.0", "longitude": "0.0"},
        {"timestamp": str(int(camp.sparse_fixes[0].timestamp) - 10), "latitude": "0", "longitude": "0.000000"},
    ]
    for f in camp.sparse_fixes:
        rows.append(
            {
                "timestamp": str(int(f.timestamp)),
                "latitude": f"{f.lat:.8f}",
                "longitude": f"{f.lon:.8f}",
            }
        )
    p_csv = write_generic_alias_csv(
        tmp_path / "null_island.csv", rows, ["timestamp", "latitude", "longitude"]
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)

    positions = load_positions_file(p_csv)
    assert len(positions) == 5
    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(measures, positions, fields)
    assert all(r.latitude > 44.0 and r.longitude > 7.0 for r in result.records)


@pytest.mark.tier2
def test_t2_f01_row5001_pagination_duplicate_deduplicated(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(duration_s=1190, fix_step_s=170, measure_step_s=10)
    assert len(camp.measure_epochs) == 120
    m_csv = write_plume_measures_csv(
        tmp_path / "dup_m.csv", camp.measure_epochs, inject_row5001_dup=True
    )
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    measures_dedup, fields, diag_dedup = load_measures_csv(m_csv, deduplicate=True)
    measures_raw, _, _ = load_measures_csv(m_csv, deduplicate=False)
    assert len(measures_dedup) == 120
    assert len(measures_raw) == 121
    assert diag_dedup.get("duplicates_removed", 1) == 1

    result = invoke_merge(measures_dedup, load_positions_file(p_csv), fields)
    assert len(result.records) == 120


@pytest.mark.tier2
def test_t2_f01_plume_sentinel_aqi_zero_masked_only_when_raw_pm_missing(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000
    rows = [
        {
            "timestamp": str(t0),
            "date (UTC)": epoch_to_utc_str(t0),
            "NO2 (ppb)": "12.0",
            "VOC (ppb)": "110.0",
            "pm 10 (ug/m3)": "",
            "pm 2.5 (ug/m3)": "",
            "pm 1 (ug/m3)": "",
            "NO2 (Plume AQI)": "12",
            "VOC (Plume AQI)": "11",
            "pm 10 (Plume AQI)": "0",
            "pm 2.5 (Plume AQI)": "0",
            "pm 1 (Plume AQI)": "0",
        },
        {
            "timestamp": str(t0 + 60),
            "date (UTC)": epoch_to_utc_str(t0 + 60),
            "NO2 (ppb)": "0",
            "VOC (ppb)": "105.0",
            "pm 10 (ug/m3)": "4.2",
            "pm 2.5 (ug/m3)": "2.1",
            "pm 1 (ug/m3)": "1.1",
            "NO2 (Plume AQI)": "0",
            "VOC (Plume AQI)": "10",
            "pm 10 (Plume AQI)": "4",
            "pm 2.5 (Plume AQI)": "3",
            "pm 1 (Plume AQI)": "2",
        },
    ]
    m_csv = write_generic_alias_csv(tmp_path / "sentinel.csv", rows, PLUME_FIELDNAMES)
    camp = build_collinear_walk(t0=float(t0), duration_s=60, fix_step_s=60, measure_step_s=60)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    measures, fields, _ = load_measures_csv(m_csv, mask_sentinel_zeros=True)
    result = invoke_merge(measures, load_positions_file(p_csv), fields)

    row_a, row_b = result.records[0], result.records[1]
    assert row_a.numeric_values["pm 10 (Plume AQI)"] is None
    assert row_a.values["pm 10 (Plume AQI)"] == ""
    assert row_a.numeric_values["pm 2.5 (Plume AQI)"] is None
    assert result.diagnostics.sentinel_zeros_masked >= 2
    assert row_b.numeric_values["NO2 (Plume AQI)"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.tier2
def test_t2_f01_empty_and_single_row_csv_graceful_handling(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()

    empty_m = write_plume_measures_csv(tmp_path / "empty_m.csv", [])
    empty_p = write_plume_positions_csv(tmp_path / "empty_p.csv", [])
    f0: list[str] = ["NO2 (ppb)", "pm 2.5 (ug/m3)", "pm 10 (ug/m3)"]
    try:
        m0, f0, _ = load_measures_csv(empty_m)
        assert m0 == []
    except ValueError:
        pass
    try:
        p0 = load_positions_file(empty_p)
        assert p0 == []
    except ValueError:
        pass
    try:
        res0 = invoke_merge([], [], f0)
        assert len(res0.records) == 0
    except ValueError:
        pass

    t0 = 1771518000.0
    one_fix = [GroundTruthPoint(t0, epoch_to_utc_str(t0), 7.657120, 45.066250, 0.0, 0.0, 0.0, 0.0)]
    one_m = write_plume_measures_csv(tmp_path / "one_m.csv", [t0])
    one_p = write_plume_positions_csv(tmp_path / "one_p.csv", one_fix)
    m1, f1, _ = load_measures_csv(one_m)
    p1 = load_positions_file(one_p)
    res1 = invoke_merge(m1, p1, f1)
    assert len(res1.records) == 1
    assert res1.records[0].regime == "exact_match"


# ===========================================================================
# Feature F2 — KML & GPX Corner Cases & Security (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f02_malformed_and_empty_kml_clean_handling(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()

    empty_kml = write_kml_points(tmp_path / "empty.kml", [])
    try:
        assert load_positions_file(empty_kml) == []
    except ValueError:
        pass

    corrupt_kml = tmp_path / "corrupt.kml"
    corrupt_kml.write_text("<kml><Document><Placemark><Point>", encoding="utf-8")
    try:
        res = load_positions_file(corrupt_kml)
        assert res == []
    except (ValueError, OSError, RuntimeError):
        pass


@pytest.mark.tier2
def test_t2_f02_kml_points_without_timestamps_like_turin_sample(
    tmp_path: Path, qgis_project
) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    build_trajectory_layers, _ = resolve_cartography_api()

    camp = build_collinear_walk(duration_s=270, fix_step_s=30, measure_step_s=30)
    untimed_kml = write_kml_points(
        tmp_path / "untimed.kml", camp.sparse_fixes, include_timestamps=False
    )
    try:
        parsed_untimed = load_positions_file(untimed_kml)
        assert isinstance(parsed_untimed, list)
    except ValueError:
        pass

    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    m_list, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(m_list, load_positions_file(p_csv), fields)
    bundle = build_trajectory_layers(result, qgis_project, kml_path=untimed_kml)
    assert bundle.kml_layer is not None and bundle.kml_layer.isValid()
    assert bundle.kml_layer.featureCount() == 10


@pytest.mark.tier2
def test_t2_f02_kml_3d_coordinates_with_multiline_whitespace(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    kml_3d = tmp_path / "multiline_3d.kml"
    kml_3d.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        "    <Placemark>\n"
        "      <TimeStamp><when>2026-02-19T16:25:00Z</when></TimeStamp>\n"
        "      <Point><coordinates>\n"
        "\t  7.657120,45.066250,253.8  \n"
        "      </coordinates></Point>\n"
        "    </Placemark>\n"
        "  </Document>\n"
        "</kml>\n",
        encoding="utf-8",
    )
    positions = load_positions_file(kml_3d)
    assert len(positions) == 1
    assert positions[0].longitude == pytest.approx(7.657120, abs=1e-6)
    assert positions[0].latitude == pytest.approx(45.066250, abs=1e-6)
    assert positions[0].altitude_m == pytest.approx(253.8, abs=0.2)


@pytest.mark.tier2
def test_t2_f02_ogr_backed_kml_parser_has_zero_xml_etree_imports(tmp_path: Path) -> None:
    _, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(duration_s=120, fix_step_s=30, measure_step_s=30)
    pt_kml = write_kml_points(tmp_path / "pt.kml", camp.sparse_fixes)
    gx_kml = write_kml_gx_track(tmp_path / "gx.kml", camp.sparse_fixes)
    gpx_f = write_gpx_track(tmp_path / "trk.gpx", camp.sparse_fixes)

    class _BlockUnsafeXmlFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname.startswith(("xml.etree", "xml.dom.minidom")):
                raise ImportError(f"Bandit B405/B314 blocked unsafe XML module: {fullname}")
            return None

    saved_mods = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k.startswith(("xml.etree", "xml.dom.minidom"))
    }
    finder = _BlockUnsafeXmlFinder()
    sys.meta_path.insert(0, finder)
    try:
        assert len(load_positions_file(pt_kml)) == 5
        assert len(load_positions_file(gx_kml)) == 5
        assert len(load_positions_file(gpx_f)) == 5
    finally:
        sys.meta_path.remove(finder)
        sys.modules.update(saved_mods)


@pytest.mark.tier2
def test_t2_f02_kml_only_primary_position_merge_without_csv(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(duration_s=120, speed_mps=1.5, fix_step_s=30, measure_step_s=10)
    m_csv = write_plume_measures_csv(tmp_path / "only_measures.csv", camp.measure_epochs)
    kml_pos = write_kml_points(tmp_path / "primary_positions.kml", camp.sparse_fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(kml_pos)
    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.unresolved_count == 0
    assert len(result.records) == 13
    for rec in result.records:
        gt = camp.truth_1hz[int(round(rec.timestamp))]
        assert geodesic_distance_m(rec.longitude, rec.latitude, gt.lon, gt.lat) <= 0.6


# ===========================================================================
# Feature F3 — Geodesic & CRS Projection Extremes (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f03_antimeridian_179_95_eastward_wrap_crossing(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000.0
    lat = -16.80
    lon1, lon2 = 179.95, -179.95
    dist_m = geodesic_distance_m(lon1, lat, lon2, lat)  # ~10661 m Eastward across ±180°

    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), lon1, lat, 0.0, 0.0, 17.7, 90.0),
        GroundTruthPoint(
            t0 + 600.0, epoch_to_utc_str(t0 + 600.0), lon2, lat, dist_m, 0.0, 17.7, 90.0
        ),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0, t0 + 300.0, t0 + 600.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    mid = result.records[1]
    assert mid.longitude is not None and mid.latitude is not None
    assert abs(abs(mid.longitude) - 180.0) <= 0.03, (
        f"Antimeridian wrap failure: midpoint lon={mid.longitude} jumped toward Prime Meridian!"
    )
    assert abs(mid.latitude - lat) <= 0.01


@pytest.mark.tier2
def test_t2_f03_exact_lon_180_utm_zone_61_crash_guard(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000.0
    lon1, lat1 = 179.9990, 45.0000
    lon2, lat2 = 180.0000, 45.0000
    d_true = geodesic_distance_m(lon1, lat1, lon2, lat2)

    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), lon1, lat1, 0.0, 0.0, 1.5, 90.0),
        GroundTruthPoint(t0 + 60.0, epoch_to_utc_str(t0 + 60.0), lon2, lat2, d_true, 0.0, 1.5, 90.0),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + 30.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.detected_projected_epsg in {32660, 32601, None}
    exp_lon, exp_lat = geodesic_project(lon1, lat1, 0.5 * d_true, 90.0)
    mid = result.records[0]
    assert geodesic_distance_m(mid.longitude, mid.latitude, exp_lon, exp_lat) <= 0.6


@pytest.mark.tier2
def test_t2_f03_norway_utm_zone_32v_exception_bergen(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(
        duration_s=120,
        speed_mps=1.5,
        azimuth_deg=90.0,
        fix_step_s=60,
        measure_step_s=30,
        origin_lon=5.3221,
        origin_lat=60.3913,
        utm_epsg=32632,
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.detected_projected_epsg == 32632
    mid = result.records[1]
    gt = camp.truth_1hz[int(round(mid.timestamp))]
    assert geodesic_distance_m(mid.longitude, mid.latitude, gt.lon, gt.lat) <= 0.30


@pytest.mark.tier2
def test_t2_f03_svalbard_utm_zone_33x_exception_longyearbyen(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    camp = build_collinear_walk(
        duration_s=120,
        speed_mps=1.5,
        azimuth_deg=90.0,
        fix_step_s=60,
        measure_step_s=30,
        origin_lon=15.6267,
        origin_lat=78.2232,
        utm_epsg=32633,
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.detected_projected_epsg == 32633
    mid = result.records[1]
    gt = camp.truth_1hz[int(round(mid.timestamp))]
    assert geodesic_distance_m(mid.longitude, mid.latitude, gt.lon, gt.lat) <= 0.30


@pytest.mark.tier2
def test_t2_f03_high_arctic_polar_86n_enu_or_ups_fallback(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000.0
    lon0, lat0 = 15.0, 86.0
    lon_mid, lat_mid = geodesic_project(lon0, lat0, 100.0, 0.0)
    lon_end, lat_end = geodesic_project(lon0, lat0, 200.0, 0.0)

    fixes = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), lon0, lat0, 0.0, 0.0, 2.0, 0.0),
        GroundTruthPoint(t0 + 100.0, epoch_to_utc_str(t0 + 100.0), lon_end, lat_end, 0.0, 200.0, 2.0, 0.0),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + 50.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    assert result.diagnostics.detected_projected_epsg in {32661, 5041, None}
    mid = result.records[0]
    assert geodesic_distance_m(mid.longitude, mid.latitude, lon_mid, lat_mid) <= 0.60


# ===========================================================================
# Feature F4 — Multipath Outlier Gate Boundaries (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f04_spike_min_jump_45m_boundary_value_analysis(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=180, speed_mps=0.2, fix_step_s=30, measure_step_s=30)
    seq_below = inject_ping_pong_spikes(camp.sparse_fixes, [(3, 0.0, 41.0)])
    seq_above = inject_ping_pong_spikes(camp.sparse_fixes, [(3, 0.0, 49.0)])

    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    measures, fields, _ = load_measures_csv(m_csv)
    opts = EngineOptions(enable_spike_filter=True, spike_min_jump_m=45.0, spike_detour_ratio=0.30)

    pa_csv = write_plume_positions_csv(tmp_path / "pa.csv", seq_below)
    res_a = invoke_merge(measures, load_positions_file(pa_csv), fields, options=opts)
    assert res_a.diagnostics.multipath_outliers_flagged == 0

    pb_csv = write_plume_positions_csv(tmp_path / "pb.csv", seq_above)
    res_b = invoke_merge(measures, load_positions_file(pb_csv), fields, options=opts)
    assert res_b.diagnostics.multipath_outliers_flagged == 1


@pytest.mark.tier2
def test_t2_f04_spike_detour_ratio_030_boundary_value_analysis(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    t0 = 1771518000.0
    opts = EngineOptions(enable_spike_filter=True, spike_min_jump_m=45.0, spike_detour_ratio=0.30)

    # Sequence A: acute bounce d01=60m, d12=~60m, d02=20m -> ratio = 20 / 120 = 0.167 < 0.30
    seq_a = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 2.0, 90.0),
        GroundTruthPoint(
            t0 + 30.0, epoch_to_utc_str(t0 + 30.0), *enu_to_wgs84(10.0, 59.16), 10.0, 59.16, 2.0, 0.0
        ),
        GroundTruthPoint(
            t0 + 60.0, epoch_to_utc_str(t0 + 60.0), *enu_to_wgs84(20.0, 0.0), 20.0, 0.0, 2.0, 90.0
        ),
    ]
    # Sequence B: genuine 90° street corner d01=60m, d12=60m, d02=84.85m -> ratio = 0.707 > 0.30
    seq_b = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 2.0, 90.0),
        GroundTruthPoint(
            t0 + 30.0, epoch_to_utc_str(t0 + 30.0), *enu_to_wgs84(60.0, 0.0), 60.0, 0.0, 2.0, 90.0
        ),
        GroundTruthPoint(
            t0 + 60.0, epoch_to_utc_str(t0 + 60.0), *enu_to_wgs84(60.0, 60.0), 60.0, 60.0, 2.0, 0.0
        ),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0, t0 + 30.0, t0 + 60.0])
    measures, fields, _ = load_measures_csv(m_csv)

    pa_csv = write_plume_positions_csv(tmp_path / "pa.csv", seq_a)
    res_a = invoke_merge(measures, load_positions_file(pa_csv), fields, options=opts)
    assert res_a.diagnostics.multipath_outliers_flagged == 1

    pb_csv = write_plume_positions_csv(tmp_path / "pb.csv", seq_b)
    res_b = invoke_merge(measures, load_positions_file(pb_csv), fields, options=opts)
    assert res_b.diagnostics.multipath_outliers_flagged == 0


@pytest.mark.tier2
def test_t2_f04_fast_straight_highway_or_metro_not_misflagged(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=70, speed_mps=32.0, fix_step_s=10, measure_step_s=10)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(enable_spike_filter=True)
    )
    assert result.diagnostics.multipath_outliers_flagged == 0
    assert len(result.clean_positions) == 8


@pytest.mark.tier2
def test_t2_f04_initial_or_terminal_endpoint_teleport_spike_filtered(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=60, speed_mps=1.5, fix_step_s=10, measure_step_s=10)
    # Cold-start cell tower fix at idx 0 is 950 m away (implied v = 95 m/s > 45 m/s)
    spiky = inject_ping_pong_spikes(camp.sparse_fixes, [(0, -950.0, 0.0)])
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs[1:])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(enable_spike_filter=True)
    )
    assert result.diagnostics.multipath_outliers_flagged >= 1
    for rec in result.records:
        gt = camp.truth_1hz[int(round(rec.timestamp))]
        assert geodesic_distance_m(rec.longitude, rec.latitude, gt.lon, gt.lat) <= 2.5


@pytest.mark.tier2
def test_t2_f04_heavy_outlier_burst_graceful_recovery(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_collinear_walk(duration_s=195, speed_mps=1.5, fix_step_s=15, measure_step_s=15)
    spiky = inject_ping_pong_spikes(
        camp.sparse_fixes,
        [(2, 0.0, 420.0), (3, 0.0, -200.0), (7, 0.0, 420.0), (8, 0.0, -200.0), (11, 0.0, 220.0)],
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(enable_spike_filter=True)
    )
    assert result.diagnostics.multipath_outliers_flagged == 5
    assert result.diagnostics.clean_positions_used == 9


# ===========================================================================
# Feature F5 — 5-Regime State Machine Boundaries (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f05_33h_gps_off_home_gap_not_high_confidence_stationary(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771720549.0
    gap_s = 119194.0  # 33.11 hours
    fixes = [
        GroundTruthPoint(
            t0 - 180.0, epoch_to_utc_str(t0 - 180.0), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 0.0, 0.0
        ),
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(2.0, 1.0), 2.0, 1.0, 0.0, 0.0),
        GroundTruthPoint(
            t0 + gap_s,
            epoch_to_utc_str(t0 + gap_s),
            *enu_to_wgs84(28.7, 0.0),
            28.7,
            0.0,
            0.0,
            0.0,
        ),
    ]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + 50000.0])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(max_dwell_gap_seconds=3600.0, allow_coarse_long_gap_hold=False),
    )
    mid = result.records[0]
    assert mid.regime == "unresolved_gap"
    assert mid.latitude is None and mid.longitude is None
    assert mid.confidence_score == 0


@pytest.mark.tier2
def test_t2_f05_6_5km_relocation_none_vs_opt_in_coarse_hold(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    camp = build_relocation_gap(gap_seconds=65000.0, relocation_dist_m=6500.0, measure_step_s=16250)
    mid_ts = 1771518000.0 + 180.0 + 32500.0
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [mid_ts])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    res_strict = invoke_merge(
        measures, positions, fields, options=EngineOptions(allow_coarse_long_gap_hold=False)
    )
    assert res_strict.records[0].latitude is None
    assert res_strict.records[0].confidence_score == 0

    res_coarse = invoke_merge(
        measures, positions, fields, options=EngineOptions(allow_coarse_long_gap_hold=True)
    )
    assert res_coarse.records[0].latitude is not None
    assert 0 < res_coarse.records[0].confidence_score <= 35


@pytest.mark.tier2
def test_t2_f05_continuous_walk_across_utc_midnight_no_session_break(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    # 2026-02-19 23:58:00 UTC -> 2026-02-20 00:02:00 UTC
    t_start = 1771545480.0
    camp = build_collinear_walk(
        t0=t_start, duration_s=240, speed_mps=1.5, fix_step_s=60, measure_step_s=30
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    assert len({r.session_id for r in result.records}) == 1
    rec_235930 = [r for r in result.records if abs(r.timestamp - (t_start + 90.0)) < 1.0][0]
    assert rec_235930.regime == "transit_interpolated"
    gt = camp.truth_1hz[int(round(rec_235930.timestamp))]
    assert geodesic_distance_m(rec_235930.longitude, rec_235930.latitude, gt.lon, gt.lat) <= 0.35


@pytest.mark.tier2
def test_t2_f05_rapid_transit_metro_over_40mps_corridor_interpolated(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    t0 = 1771518000.0
    fixes = []
    for i in range(4):
        ts = t0 + i * 31.0
        e_m = i * 1380.0  # 44.52 m/s rapid transit
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat, e_m, 0.0, 44.52, 90.0))

    m_epochs = [t0 + 15.5, t0 + 46.5, t0 + 77.5]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(measures, positions, fields)
    for idx, rec in enumerate(result.records):
        assert rec.regime == "transit_interpolated"
        assert rec.movement_mode == "rapid_transit"
        exp_e = (idx + 0.5) * 1380.0
        exp_lon, exp_lat = enu_to_wgs84(exp_e, 0.0)
        assert geodesic_distance_m(rec.longitude, rec.latitude, exp_lon, exp_lat) < 25.0


@pytest.mark.tier2
def test_t2_f05_dwell_radius_30m_bva_and_270s_dead_branch_guard(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    t0 = 1771518000.0
    opts = EngineOptions(dwell_radius_m=30.0, dwell_min_seconds=180.0)

    # Case A: 24.0 m apart (<= 30 m) over dt = 270 s (inside legacy 240..300 s dead branch)
    fixes_a = [
        GroundTruthPoint(t0, epoch_to_utc_str(t0), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 0.0, 0.0),
        GroundTruthPoint(
            t0 + 270.0, epoch_to_utc_str(t0 + 270.0), *enu_to_wgs84(24.0, 0.0), 24.0, 0.0, 0.0, 0.0
        ),
    ]
    ma_csv = write_plume_measures_csv(tmp_path / "ma.csv", [t0 + 135.0])
    pa_csv = write_plume_positions_csv(tmp_path / "pa.csv", fixes_a)
    ma, fa, _ = load_measures_csv(ma_csv)
    res_a = invoke_merge(ma, load_positions_file(pa_csv), fa, options=opts)
    assert res_a.records[0].regime == "dwell_hold"
    assert res_a.records[0].confidence_score >= 70

    # Case B: Slow stroll 42.0 m apart (> 30 m) every 60 s over 240 s
    camp_b = build_collinear_walk(t0=t0, duration_s=240, speed_mps=0.70, fix_step_s=60, measure_step_s=90)
    mb_csv = write_plume_measures_csv(tmp_path / "mb.csv", [t0 + 90.0])
    pb_csv = write_plume_positions_csv(tmp_path / "pb.csv", camp_b.sparse_fixes)
    mb, fb, _ = load_measures_csv(mb_csv)
    res_b = invoke_merge(mb, load_positions_file(pb_csv), fb, options=opts)
    assert res_b.records[0].regime == "transit_interpolated"
    assert res_b.records[0].movement_mode == "walking"
