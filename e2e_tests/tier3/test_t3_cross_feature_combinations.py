"""Tier 3 Pairwise & Multi-Feature Interaction E2E Tests (C01..C18, 18 standalone tests)."""

from __future__ import annotations

import configparser
import csv
import inspect
import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from e2e_tests.conftest import (
    adapt_processing_params,
    ensure_processing_provider_registered,
    ensure_qgis_app,
    find_basemap_preset,
    invoke_cross_validator,
    invoke_merge,
    load_public_api,
    resolve_basemap_api,
    resolve_cartography_api,
    resolve_charts_api,
    resolve_cli_script,
    resolve_core_io,
    resolve_engine_options_cls,
    resolve_html_report_api,
    resolve_plugin_dir,
    resolve_print_layout_api,
)
from e2e_tests.helpers.artifact_verifiers import (
    build_isolated_subprocess_env,
    verify_gpkg,
    verify_html_report,
    verify_plugin_zip,
    verify_png,
    verify_svg,
    verify_vector_pdf,
)
from e2e_tests.helpers.local_osrm_server import EphemeralOsrmServer
from e2e_tests.helpers.synthetic_urban import (
    GroundTruthPoint,
    PLUME_FIELDNAMES,
    build_collinear_walk,
    build_curved_arterial,
    build_oneway_loop_layer,
    build_orthogonal_corner_turn,
    build_urban_grid_layer,
    enu_to_wgs84,
    epoch_to_utc_str,
    geodesic_distance_m,
    inject_ping_pong_spikes,
    min_distance_to_layer_m,
    wgs84_to_enu,
    write_generic_alias_csv,
    write_gpx_track,
    write_kml_gx_track,
    write_kml_points,
    write_meteotracker_csv,
    write_plume_measures_csv,
    write_plume_positions_csv,
)

pytestmark = pytest.mark.tier3


# ===========================================================================
# C01: F1 + F2 + F7 + F10 + F12 + F14
# ===========================================================================
@pytest.mark.tier3
def test_t3_c01_csv_kml_offline_hmm_gpkg_symbology_layout_consistency(
    tmp_path: Path, qgis_project
) -> None:
    load_measures_csv, load_positions_file, write_merged_csv, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    grid = build_urban_grid_layer(n_blocks_x=4, n_blocks_y=4, block_size_m=120.0)
    t0 = 1771518000.0
    rng = np.random.default_rng(101)
    fixes = []
    for i in range(25):
        ts = t0 + i * 25.0
        e_m = min(480.0, i * 20.0)
        n_m = float(rng.normal(0.0, 4.0))
        lon, lat = enu_to_wgs84(e_m, n_m)
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat, e_m, n_m, 0.8, 90.0))

    gx_kml = write_kml_gx_track(tmp_path / "anchors.gx.kml", fixes)
    ref_kml = write_kml_points(tmp_path / "ref_pts.kml", fixes[:6])

    m_rows = [
        {
            "date": epoch_to_utc_str(t0 + i * 5.0, iso_t=True),
            "pm25_ugm3": f"{8.0 + (i * 1.1) % 65.0:.2f}",
        }
        for i in range(120)
    ]
    m_csv = write_generic_alias_csv(tmp_path / "generic_aq.csv", m_rows, ["date", "pm25_ugm3"])

    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(gx_kml)
    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(
            interpolation_method="offline_hmm_network",
            prefer_network=True,
            enable_spike_filter=False,
        ),
        road_layer=grid,
    )

    out_csv = tmp_path / "merged.csv"
    assert write_merged_csv(out_csv, result) == 120
    assert result.diagnostics.total_measures_dedup == 120

    gpkg_out = tmp_path / "c01.gpkg"
    bundle = build_trajectory_layers(
        result,
        qgis_project,
        gpkg_path=gpkg_out,
        kml_path=ref_kml,
        target_field="pm25_ugm3",
    )
    assert bundle.points_layer.featureCount() == result.diagnostics.resolved_count
    assert bundle.anchors_layer.featureCount() == len(result.clean_positions)
    assert bundle.kml_layer is not None and bundle.kml_layer.isValid()

    apply_publication_symbology(bundle, result, field_name="pm25_ugm3", use_who_bands=True)
    verify_gpkg(gpkg_out, expected_min_layers=5, require_embedded_styles=True)

    pdf_out = tmp_path / "c01_map.pdf"
    export_publication_map(
        qgis_project, bundle, result, pdf_out, fmt="pdf", field_name="pm25_ugm3"
    )
    verify_vector_pdf(pdf_out, min_size_bytes=2000, full_page_px=(3507, 2480))
    transit_subset = [r for r in result.records[:30] if r.regime == "transit_interpolated"]
    assert len(transit_subset) >= 10
    for rec in transit_subset:
        assert min_distance_to_layer_m(rec.longitude, rec.latitude, grid) <= 5.0


# ===========================================================================
# C02: F1 + F4 + F15
# ===========================================================================
@pytest.mark.tier3
def test_t3_c02_plume_dedup_sentinels_spike_gate_gap_charts_and_html(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    _, _, export_chart, _ = resolve_charts_api()
    generate_html_report = resolve_html_report_api()

    t0 = 1771518000
    rows = []
    for i in range(79):
        ts = (t0 + i * 30) if i < 40 else (t0 + 4 * 3600 + (i - 40) * 30)
        is_sentinel = i in (2, 5, 8, 11, 14, 17)
        pm10_val = "" if is_sentinel else ("394.2" if i == 25 else f"{21.0 + (i % 6):.1f}")
        rows.append(
            {
                "timestamp": str(ts),
                "date (UTC)": epoch_to_utc_str(ts),
                "NO2 (ppb)": "15.0",
                "VOC (ppb)": "120.0",
                "pm 10 (ug/m3)": pm10_val,
                "pm 2.5 (ug/m3)": "" if is_sentinel else "12.5",
                "pm 1 (ug/m3)": "" if is_sentinel else "7.1",
                "NO2 (Plume AQI)": "15",
                "VOC (Plume AQI)": "12",
                "pm 10 (Plume AQI)": "0" if is_sentinel else ("210" if i == 25 else "21"),
                "pm 2.5 (Plume AQI)": "0" if is_sentinel else "18",
                "pm 1 (Plume AQI)": "0" if is_sentinel else "10",
            }
        )
    # Inject pagination duplicate -> 80 raw rows, 79 deduplicated
    rows.insert(40, dict(rows[-1]))
    m_csv = write_generic_alias_csv(tmp_path / "plume_c02.csv", rows, PLUME_FIELDNAMES)

    fixes = []
    for j in range(10):
        ts = float(t0 + j * 130)
        lon, lat = enu_to_wgs84(j * 180.0, 0.0)
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat, j * 180.0, 0.0, 1.4, 90.0))
    for j in range(10):
        ts = float(t0 + 4 * 3600 + j * 130)
        e_m = 2000.0 + j * 180.0
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat, e_m, 0.0, 1.4, 90.0))
    spiky = inject_ping_pong_spikes(fixes, [(3, 0.0, 680.0), (6, 0.0, -690.0), (14, 0.0, 680.0)])
    p_csv = write_plume_positions_csv(tmp_path / "pos_c02.csv", spiky)

    measures, fields, m_diag = load_measures_csv(m_csv, mask_sentinel_zeros=True, deduplicate=True)
    positions = load_positions_file(p_csv)
    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(
            enable_spike_filter=True, mask_sentinel_zeros=True, deduplicate_measures=True
        ),
    )

    assert len(result.records) == 79
    assert (result.diagnostics.duplicates_removed == 1) or (m_diag.get("duplicates_removed") == 1)
    assert result.diagnostics.sentinel_zeros_masked >= 6
    assert result.diagnostics.multipath_outliers_flagged == 3

    ts_svg = tmp_path / "ts.svg"
    kin_svg = tmp_path / "kin.svg"
    html_out = tmp_path / "c02.html"
    export_chart(result, ts_svg, kind="timeseries", field_name="pm 10 (ug/m3)", fmt="svg")
    export_chart(result, kin_svg, kind="kinematics", fmt="svg")
    generate_html_report(result, html_out)

    verify_svg(ts_svg, min_primitives=5)
    verify_svg(kin_svg, min_primitives=5)
    h_info = verify_html_report(html_out, min_inline_svgs=1)
    assert "79" in h_info["text"]


# ===========================================================================
# C03: F3 + F5 + F6
# ===========================================================================
@pytest.mark.tier3
def test_t3_c03_high_lat_geodesy_midnight_regimes_and_turn_damped_pchip(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    # Bergen Norway 32V (60.3913 N, 5.3221 E), crossing 00:00:00 UTC (1771545600)
    orig_lon, orig_lat, epsg = 5.3221, 60.3913, 32632
    t_mid = 1771545600.0
    t0 = t_mid - 500.0
    fixes = []
    # 10-min Stay-Point dwell [t0 .. t0+600] crossing midnight!
    for s in range(0, 601, 60):
        lon, lat = enu_to_wgs84(0.0, 0.0, orig_lon, orig_lat, epsg)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, 0.0, 0.0, 0.0, 0.0))
    # 90° street-corner walk: East to (180m, 0) over 90s, then North to (180m, 180m) over 90s
    corner_steps = (
        (630, (60.0, 0.0)),
        (660, (120.0, 0.0)),
        (690, (180.0, 0.0)),
        (720, (180.0, 60.0)),
        (750, (180.0, 120.0)),
        (780, (180.0, 180.0)),
    )
    for s, (e_m, n_m) in corner_steps:
        lon, lat = enu_to_wgs84(e_m, n_m, orig_lon, orig_lat, epsg)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, e_m, n_m, 2.0, 90.0))
    # 3,900 s (> max_dwell_gap_seconds=3600s) unmonitored gap
    lon_end, lat_end = enu_to_wgs84(2500.0, 180.0, orig_lon, orig_lat, epsg)
    fixes.append(
        GroundTruthPoint(
            t0 + 4680.0, epoch_to_utc_str(t0 + 4680.0), lon_end, lat_end, 2500.0, 180.0, 0.0, 0.0
        )
    )

    m_epochs = [t0 + 270.0, t_mid, t0 + 675.0, t0 + 705.0, t0 + 2600.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(
            interpolation_method="turn_damped_pchip",
            prefer_network=False,
            allow_coarse_long_gap_hold=False,
        ),
    )
    assert result.diagnostics.detected_projected_epsg == 32632
    assert result.records[0].regime == "dwell_hold"
    assert result.records[0].session_id == result.records[2].session_id

    for idx in (2, 3):
        e_m, n_m = wgs84_to_enu(
            result.records[idx].longitude, result.records[idx].latitude, orig_lon, orig_lat, epsg
        )
        assert e_m <= 180.40 and n_m >= -0.40

    assert result.records[4].regime == "unresolved_gap"
    assert result.records[4].latitude is None and result.records[4].confidence_score == 0


# ===========================================================================
# C04: F4 + F5
# ===========================================================================
@pytest.mark.tier3
def test_t3_c04_iterative_multipath_burst_protecting_stay_point_clusters(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    orig_lon, orig_lat = 7.582100, 45.062000
    rng = np.random.default_rng(44)
    t0 = 1771518000.0
    fixes = []
    # 35 min outdoor cafe dwell (36 fixes every 60 s within ~4 m scatter)
    for i in range(36):
        ts = t0 + i * 60.0
        de = float(rng.normal(0.0, 2.5))
        dn = float(rng.normal(0.0, 2.5))
        lon, lat = enu_to_wgs84(de, dn, orig_lon, orig_lat)
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat, de, dn, 0.0, 0.0))

    # Inject 4 consecutive cellular/Wi-Fi ping-pong spikes mid-dwell (180..260 m away)
    fixes = inject_ping_pong_spikes(
        fixes,
        [(14, 190.0, 40.0), (15, -210.0, 120.0), (16, 175.0, -160.0), (17, -240.0, -90.0)],
        origin_lon=orig_lon,
        origin_lat=orig_lat,
    )
    # Followed by a 150 s (< 240 s) walking departure
    lon_dep, lat_dep = enu_to_wgs84(225.0, 0.0, orig_lon, orig_lat)
    fixes.append(
        GroundTruthPoint(
            t0 + 2100.0 + 150.0,
            epoch_to_utc_str(t0 + 2250.0),
            lon_dep,
            lat_dep,
            225.0,
            0.0,
            1.5,
            90.0,
        )
    )

    m_epochs = [t0 + 330.0, t0 + 930.0, t0 + 1530.0, t0 + 2175.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(enable_spike_filter=True, dwell_radius_m=30.0),
    )
    assert result.diagnostics.multipath_outliers_flagged == 4
    cafe_clusters = {result.records[i].dwell_cluster_id for i in (0, 1, 2)}
    assert len(cafe_clusters) == 1 and None not in cafe_clusters
    for i in (0, 1, 2):
        assert result.records[i].regime == "dwell_hold"
        assert geodesic_distance_m(
            result.records[i].longitude, result.records[i].latitude, orig_lon, orig_lat
        ) <= 5.0
    assert result.records[3].regime == "transit_interpolated"


# ===========================================================================
# C05: F2 + F7 + F11 + F13
# ===========================================================================
@pytest.mark.tier3
def test_t3_c05_gpx_osrm_ephemeral_server_compat_and_basemap_stack(
    tmp_path: Path, qgis_project
) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    presets, add_or_activate_basemap, get_basemap_attribution = resolve_basemap_api()

    camp = build_collinear_walk(duration_s=180, speed_mps=1.5, fix_step_s=60, measure_step_s=20)
    gpx_path = write_gpx_track(tmp_path / "track.gpx", camp.sparse_fixes)
    mt_rows = [
        {
            "date": epoch_to_utc_str(ts, iso_t=True),
            "lat": "",
            "lon": "",
            "pm2.5": f"{14.0 + i * 1.5:.2f}",
            "pm10": f"{22.0 + i * 2.0:.2f}",
            "temp_c": "16.0",
            "speed_mps": "",
            "altitude_m": "",
        }
        for i, ts in enumerate(camp.measure_epochs)
    ]
    mt_csv = write_meteotracker_csv(tmp_path / "mt.csv", mt_rows)
    measures, fields, _ = load_measures_csv(mt_csv)
    positions = load_positions_file(gpx_path)

    with EphemeralOsrmServer() as srv:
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
        assert "python-urllib" not in srv.requests[0].user_agent.lower()

    assert any(r.location_method == "hmm_osrm_network" for r in result.records)
    bundle = build_trajectory_layers(result, qgis_project, target_field="pm2.5")
    pos_preset = find_basemap_preset(presets, "Positron")
    bm_lyr = add_or_activate_basemap(qgis_project, pos_preset)
    assert bm_lyr is not None and "zmax=19" in bm_lyr.source()
    assert "openstreetmap" in get_basemap_attribution(pos_preset).lower()

    qgis_project.removeMapLayer(bundle.routes_layer.id())
    apply_publication_symbology(bundle, result, field_name="pm2.5")
    assert bundle.points_layer.renderer() is not None


# ===========================================================================
# C06: F3 + F6 + F8
# ===========================================================================
@pytest.mark.tier3
def test_t3_c06_antimeridian_kalman_rts_and_anisotropic_conformal_ellipses(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    t0 = 1771518000.0
    lat0 = -16.80
    fixes = []
    # Burst of 12 fixes approaching +180° then 240 s gap crossing to -179.98°
    for i in range(12):
        ts = t0 + i * 10.0
        lon = 179.970 + i * 0.0020
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat0, 0.0, 0.0, 20.0, 90.0))
    for j in range(6):
        ts = t0 + 110.0 + 240.0 + j * 10.0
        lon = -179.985 + j * 0.0020
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat0, 0.0, 0.0, 20.0, 90.0))

    m_epochs = [t0 + 55.0, t0 + 110.0, t0 + 230.0, t0 + 350.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(
            interpolation_method="kalman_rts",
            conformal_calibrate=True,
            enable_spike_filter=False,
        ),
    )
    for rec in result.records:
        assert abs(rec.longitude) >= 179.94
        exp_conf = round(100.0 * math.exp(-float(rec.uncertainty_radius_95_m) / 120.0))
        assert abs(rec.confidence_score - exp_conf) <= 1

    r_anchor = result.records[1]
    r_gap_mid = result.records[2]
    assert r_gap_mid.uncertainty_radius_95_m > r_anchor.uncertainty_radius_95_m
    assert r_gap_mid.sigma_along_m >= r_gap_mid.sigma_cross_m * 0.95


# ===========================================================================
# C07: F5 + F9 + F16
# ===========================================================================
@pytest.mark.tier3
def test_t3_c07_regime_segmented_trajectory_through_processing_reconstruct_and_cv(
    tmp_path: Path,
) -> None:
    ensure_processing_provider_registered()
    from qgis import processing
    from qgis.core import QgsProcessing, QgsProcessingContext, QgsProcessingUtils, QgsVectorLayer

    t0 = 1771518000.0
    fixes = []
    # Dwell 0..240s, walking 240..480s, driving 480..720s, then 2400s unresolved gap to 3120s
    for s in range(0, 241, 60):
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), *enu_to_wgs84(0.0, 0.0), 0.0, 0.0, 0.0, 0.0))
    for s in range(300, 481, 60):
        e_m = (s - 240) * 1.5
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), *enu_to_wgs84(e_m, 0.0), e_m, 0.0, 1.5, 90.0))
    for s in range(510, 721, 30):
        e_m = 360.0 + (s - 480) * 10.0
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), *enu_to_wgs84(e_m, 0.0), e_m, 0.0, 10.0, 90.0))
    fixes.append(
        GroundTruthPoint(
            t0 + 3120.0, epoch_to_utc_str(t0 + 3120.0), *enu_to_wgs84(8000.0, 0.0), 8000.0, 0.0, 0.0, 0.0
        )
    )

    m_epochs = [t0 + 120.0, t0 + 330.0, t0 + 600.0, t0 + 1800.0, t0 + 2000.0]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)

    ctx = QgsProcessingContext()
    out_csv = tmp_path / "c07.csv"
    alg_rec = "env_data_interpolator:reconstruct_trajectory"
    res_rec = processing.run(
        alg_rec,
        adapt_processing_params(
            alg_rec,
            {
                "MEASURES_CSV": str(m_csv),
                "POSITIONS_FILE": str(p_csv),
                "OUTPUT_POINTS": QgsProcessing.TEMPORARY_OUTPUT,
                "OUTPUT_ROUTES": QgsProcessing.TEMPORARY_OUTPUT,
                "OUTPUT_UNCERTAINTY": QgsProcessing.TEMPORARY_OUTPUT,
                "OUTPUT_CSV": str(out_csv),
                "OUTPUT_HTML_REPORT": str(tmp_path / "c07.html"),
            },
        ),
        context=ctx,
    )
    pts_lyr = res_rec["OUTPUT_POINTS"]
    if not isinstance(pts_lyr, QgsVectorLayer):
        pts_lyr = QgsProcessingUtils.mapLayerFromString(str(pts_lyr), ctx)
    assert int(res_rec["TOTAL_MEASURES"]) == 5
    assert int(res_rec["RESOLVED_COUNT"]) == 3
    assert pts_lyr.featureCount() == 3

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 5
    assert csv_rows[3]["latitude"] == "" and csv_rows[4]["latitude"] == ""

    cv_json = tmp_path / "c07_cv.json"
    alg_cv = "env_data_interpolator:cross_validate_trajectory"
    res_cv = processing.run(
        alg_cv,
        adapt_processing_params(
            alg_cv,
            {
                "POSITIONS_FILE": str(p_csv),
                "OUTPUT_JSON": str(cv_json),
                "OUTPUT_CHART": str(tmp_path / "c07_cv.svg"),
            },
        ),
        context=ctx,
    )
    parsed = json.loads(cv_json.read_text(encoding="utf-8"))
    assert parsed["best_method"] == res_cv["BEST_METHOD"]
    assert float(res_cv["BEST_MEDIAN_ERROR_M"]) >= 0.0


# ===========================================================================
# C08: F7 + F8 + F12 + F13 + F14
# ===========================================================================
@pytest.mark.tier3
def test_t3_c08_oneway_hmm_uncertainty_corridor_basemap_and_vector_layout(
    tmp_path: Path, qgis_project
) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    presets, add_or_activate_basemap, _ = resolve_basemap_api()
    export_publication_map = resolve_print_layout_api()

    orig_lon, orig_lat = 7.657000, 45.066250
    oneway_loop = build_oneway_loop_layer(origin_lon=orig_lon, origin_lat=orig_lat)
    t0 = 1771518000
    lon_s, lat_s = enu_to_wgs84(142.0, 0.0, orig_lon, orig_lat)
    lon_e, lat_e = enu_to_wgs84(16.0, 0.0, orig_lon, orig_lat)

    p_csv = write_generic_alias_csv(
        tmp_path / "drive_oneway.csv",
        [
            {"timestamp": str(t0), "latitude": f"{lat_s:.8f}", "longitude": f"{lon_s:.8f}", "speed_mps": "12.0"},
            {"timestamp": str(t0 + 32), "latitude": f"{lat_e:.8f}", "longitude": f"{lon_e:.8f}", "speed_mps": "12.0"},
        ],
        ["timestamp", "latitude", "longitude", "speed_mps"],
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", [t0 + 8.0, t0 + 16.0, t0 + 24.0])
    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(
        measures,
        load_positions_file(p_csv),
        fields,
        options=EngineOptions(interpolation_method="offline_hmm_network", prefer_network=True),
        road_layer=oneway_loop,
    )
    _, n_mid = wgs84_to_enu(result.records[1].longitude, result.records[1].latitude, orig_lon, orig_lat)
    assert n_mid >= 60.0
    assert result.records[1].sigma_cross_m < result.records[1].sigma_along_m

    bundle = build_trajectory_layers(
        result, qgis_project, surface_mode="corridor", target_field="NO2 (ppb)"
    )
    apply_publication_symbology(bundle, result, field_name="NO2 (ppb)", ramp_name="Viridis")
    add_or_activate_basemap(qgis_project, find_basemap_preset(presets, "Offline"))

    svg_p = tmp_path / "c08.svg"
    pdf_p = tmp_path / "c08.pdf"
    export_publication_map(qgis_project, bundle, result, svg_p, fmt="svg", field_name="NO2 (ppb)")
    export_publication_map(qgis_project, bundle, result, pdf_p, fmt="pdf", field_name="NO2 (ppb)")
    verify_svg(svg_p, min_primitives=15)
    verify_vector_pdf(pdf_p, min_size_bytes=1500, full_page_px=(3507, 2480))


# ===========================================================================
# C09: F1 + F10 + F15
# ===========================================================================
@pytest.mark.tier3
def test_t3_c09_late_float_schema_typed_exports_and_batch_charts_zip(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, write_merged_csv, write_merged_geojson = resolve_core_io()
    _, _, _, export_all_charts_zip = resolve_charts_api()

    t0 = 1771518000.0
    rows = []
    for i in range(130):
        pm_val = "12.75" if i == 105 else str((i % 50) + 1)
        rows.append(
            {
                "date": epoch_to_utc_str(t0 + i * 5.0, iso_t=True),
                "pm2_5": pm_val,
                "site_note": "Torino — Caffè",
            }
        )
    m_csv = write_generic_alias_csv(
        tmp_path / "c09_m.csv", rows, ["date", "pm2_5", "site_note"]
    )
    camp = build_collinear_walk(t0=t0, duration_s=650, fix_step_s=130, measure_step_s=5)
    p_csv = write_plume_positions_csv(tmp_path / "c09_p.csv", camp.sparse_fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(measures, load_positions_file(p_csv), fields)
    assert result.field_types["pm2_5"] == "double"

    out_csv = tmp_path / "c09_out.csv"
    assert write_merged_csv(out_csv, result) == 130
    assert "Torino — Caffè" in out_csv.read_text(encoding="utf-8")

    pts_gj = tmp_path / "c09_pts.geojson"
    rts_gj = tmp_path / "c09_rts.geojson"
    write_merged_geojson(pts_gj, result, layer_kind="points")
    write_merged_geojson(rts_gj, result, layer_kind="routes")
    fc = json.loads(pts_gj.read_text(encoding="utf-8"))
    val_106 = fc["features"][105]["properties"]["pm2_5"]
    assert isinstance(val_106, float) and val_106 == pytest.approx(12.75, abs=1e-6)

    zip_p = tmp_path / "c09_charts.zip"
    n_charts = export_all_charts_zip(result, zip_p)
    assert type(n_charts) is int and n_charts > 0
    with zipfile.ZipFile(zip_p, "r") as zf:
        files = [i for i in zf.infolist() if not i.is_dir()]
        assert len(files) >= n_charts


# ===========================================================================
# C10: F6 + F9 + F15
# ===========================================================================
@pytest.mark.tier3
def test_t3_c10_pchip_vs_kalman_cross_validation_charts_and_html_agreement(tmp_path: Path) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    _, _, export_chart, _ = resolve_charts_api()
    generate_html_report = resolve_html_report_api()

    camp = build_curved_arterial(
        duration_s=1185, radius_m=500.0, speed_mps=3.5, fix_step_s=15, measure_step_s=15
    )
    assert len(camp.sparse_fixes) == 80
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)
    result = invoke_merge(measures, positions, fields)
    cv = invoke_cross_validator(
        positions,
        methods=["turn_damped_pchip", "kalman_rts"],
        holdout_modes=["loocv", "block_60s"],
    )
    assert cv.best_median_error_m < cv.legacy_median_error_m
    assert max(m.improvement_vs_legacy_pct for m in cv.metrics) > 0.0

    cv_svg = tmp_path / "cv_bench.svg"
    export_chart(result, cv_svg, kind="cv_benchmark", cv_report=cv, fmt="svg")
    s_info = verify_svg(cv_svg, min_primitives=5)
    s_low = s_info["raw_text"].lower()
    assert ("pchip" in s_low or "hermite" in s_low) and "kalman" in s_low

    html_p = tmp_path / "c10.html"
    generate_html_report(result, html_p, cv_report=cv, theme="Journal Publication")
    h_info = verify_html_report(html_p, min_inline_svgs=2)
    assert any(
        fmt_val in h_info["text"]
        for fmt_val in (
            f"{cv.best_median_error_m:.1f}",
            f"{cv.best_median_error_m:.2f}",
            f"{cv.best_rmse_m:.1f}",
            f"{cv.best_rmse_m:.2f}",
        )
    )


# ===========================================================================
# C11: F4 + F8 + F16
# ===========================================================================
@pytest.mark.tier3
def test_t3_c11_spike_filter_conformal_calibration_and_processing_feedback_cancel(
    tmp_path: Path,
) -> None:
    ensure_processing_provider_registered()
    from qgis import processing
    from qgis.core import (
        QgsApplication,
        QgsProcessing,
        QgsProcessingContext,
        QgsProcessingException,
        QgsProcessingFeedback,
        QgsProcessingUtils,
        QgsVectorLayer,
    )

    camp = build_collinear_walk(duration_s=780, speed_mps=1.5, fix_step_s=20, measure_step_s=5)
    spiky = inject_ping_pong_spikes(
        camp.sparse_fixes,
        [(4, 0.0, 200.0), (9, 0.0, -210.0), (15, 0.0, 195.0), (22, 0.0, -220.0), (28, 0.0, 205.0), (34, 0.0, -200.0)],
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs[:150])
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)

    ctx = QgsProcessingContext()
    alg_id = "env_data_interpolator:reconstruct_trajectory"
    assert QgsApplication.processingRegistry().algorithmById(alg_id) is not None
    params = adapt_processing_params(
        alg_id,
        {
            "MEASURES_CSV": str(m_csv),
            "POSITIONS_FILE": str(p_csv),
            "ENABLE_SPIKE_FILTER": True,
            "OUTPUT_POINTS": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_ROUTES": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_UNCERTAINTY": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_CSV": str(tmp_path / "c11.csv"),
            "OUTPUT_HTML_REPORT": str(tmp_path / "c11.html"),
        },
    )
    out = processing.run(alg_id, params, context=ctx)
    assert int(out["OUTLIERS_FILTERED"]) == 6
    pts_lyr = out["OUTPUT_POINTS"]
    unc_lyr = out["OUTPUT_UNCERTAINTY"]
    if not isinstance(pts_lyr, QgsVectorLayer):
        pts_lyr = QgsProcessingUtils.mapLayerFromString(str(pts_lyr), ctx)
    if not isinstance(unc_lyr, QgsVectorLayer):
        unc_lyr = QgsProcessingUtils.mapLayerFromString(str(unc_lyr), ctx)
    assert pts_lyr.featureCount() == int(out["RESOLVED_COUNT"])
    assert unc_lyr.featureCount() > 0

    fb = QgsProcessingFeedback()
    fb.cancel()
    assert QgsApplication.processingRegistry().algorithmById(alg_id) is not None
    try:
        processing.run(alg_id, params, context=QgsProcessingContext(), feedback=fb)
    except QgsProcessingException as exc:
        assert "not found" not in str(exc).lower()


# ===========================================================================
# C12: F5 + F9 + F14
# ===========================================================================
@pytest.mark.tier3
def test_t3_c12_unresolved_relocations_cv_report_and_print_layout_stats_card(
    tmp_path: Path, qgis_project
) -> None:
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    t0 = 1771518000.0
    fixes = []
    # Hub A walk: 0..400s (9 fixes)
    for i in range(9):
        ts = t0 + i * 50.0
        e_m = i * 75.0
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), *enu_to_wgs84(e_m, 0.0), e_m, 0.0, 1.5, 90.0))
    # 8 km / 4 h relocation -> Hub B walk: 14800..15200s (9 fixes)
    for i in range(9):
        ts = t0 + 14800.0 + i * 50.0
        e_m = 8000.0 + i * 75.0
        fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), *enu_to_wgs84(e_m, 500.0), e_m, 500.0, 1.5, 90.0))

    m_epochs = (
        [t0 + i * 10.0 for i in range(40)]
        + [t0 + 2000.0 + i * 500.0 for i in range(20)]
        + [t0 + 14800.0 + i * 10.0 for i in range(40)]
    )
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)
    result = invoke_merge(
        measures, positions, fields, options=EngineOptions(allow_coarse_long_gap_hold=False)
    )
    assert result.diagnostics.resolved_count == 80
    assert result.diagnostics.unresolved_count == 20

    cv = invoke_cross_validator(positions, holdout_modes=["loocv"])
    bundle = build_trajectory_layers(result, qgis_project, target_field="NO2 (ppb)")
    assert bundle.points_layer.featureCount() == 80
    apply_publication_symbology(bundle, result, field_name="NO2 (ppb)")

    svg_p = tmp_path / "c12.svg"
    pdf_p = tmp_path / "c12.pdf"
    export_publication_map(
        qgis_project, bundle, result, svg_p, fmt="svg", field_name="NO2 (ppb)", cv_report=cv
    )
    export_publication_map(
        qgis_project, bundle, result, pdf_p, fmt="pdf", field_name="NO2 (ppb)", cv_report=cv
    )
    s_info = verify_svg(svg_p, min_primitives=15)
    verify_vector_pdf(pdf_p, min_size_bytes=1500, full_page_px=(3507, 2480))
    if s_info["counts_by_tag"].get("text", 0) > 0:
        assert "80" in s_info["raw_text"]
    else:
        with_cv_subpaths = sum(d.count("M") for d in s_info["path_d_list"])
        assert with_cv_subpaths >= 40
        ctrl_svg = tmp_path / "c12_no_cv_ctrl.svg"
        export_publication_map(
            qgis_project,
            bundle,
            result,
            ctrl_svg,
            fmt="svg",
            field_name="NO2 (ppb)",
            title="A",
            subtitle="B",
            cv_report=None,
            attribution="C",
        )
        ctrl_info = verify_svg(ctrl_svg, min_primitives=10)
        ctrl_subpaths = sum(d.count("M") for d in ctrl_info["path_d_list"])
        assert with_cv_subpaths > ctrl_subpaths
        assert s_info["raw_text"] != ctrl_info["raw_text"]


# ===========================================================================
# C13: F1 + F10 + F16 + F18
# ===========================================================================
@pytest.mark.tier3
def test_t3_c13_packaged_zip_fresh_import_processing_and_typed_exports(
    tmp_path: Path, qgis_project
) -> None:
    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    zip_out = tmp_path / "edi.zip"
    env = build_isolated_subprocess_env(tmp_path)

    proc = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    verify_plugin_zip(zip_out, max_bytes=25_000_000)

    with zipfile.ZipFile(zip_out, "r") as zf:
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(zf.read("environmental_data_interpolator/metadata.txt").decode("utf-8"))
        assert cp.get("general", "hasProcessingProvider") == "True"
        assert cp.get("general", "experimental") == "False"

    unzip_dir = tmp_path / "c13_unzipped"
    with zipfile.ZipFile(zip_out, "r") as zf:
        zf.extractall(unzip_dir)

    camp = build_orthogonal_corner_turn(leg_seconds=90, fix_step_s=30, measure_step_s=10)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    out_pts = tmp_path / "proc_pts.geojson"
    out_rts = tmp_path / "proc_rts.geojson"
    out_unc = tmp_path / "proc_unc.geojson"
    out_csv = tmp_path / "proc.csv"
    out_html = tmp_path / "proc.html"
    api_pts = tmp_path / "api_pts.geojson"
    api_rts = tmp_path / "api_rts.geojson"
    gpkg_p = tmp_path / "c13.gpkg"

    sub_env = build_isolated_subprocess_env(
        tmp_path / "c13_sub_env",
        extra_pythonpath=[str(unzip_dir), str(Path(__file__).resolve().parents[2])],
        include_workspace=False,
    )
    sub_code = f"""
import inspect, sys
from pathlib import Path

unzip_root = Path({str(unzip_dir)!r}).resolve()
sys.path.insert(0, str(unzip_root))

import environmental_data_interpolator as edi
assert Path(inspect.getfile(edi)).resolve().is_relative_to(unzip_root), (
    f"Loaded from {{inspect.getfile(edi)}} instead of {{unzip_root}}"
)

from e2e_tests.conftest import (
    adapt_processing_params,
    ensure_processing_provider_registered,
    ensure_qgis_app,
    invoke_merge,
    resolve_cartography_api,
    resolve_core_io,
)
from qgis import processing
from qgis.core import QgsProject

ensure_qgis_app()
ensure_processing_provider_registered()

load_measures_csv, load_positions_file, _, write_merged_geojson = resolve_core_io()
build_trajectory_layers, _ = resolve_cartography_api()

alg_id = "env_data_interpolator:reconstruct_trajectory"
p_out = processing.run(
    alg_id,
    adapt_processing_params(
        alg_id,
        {{
            "MEASURES_CSV": {str(m_csv)!r},
            "POSITIONS_FILE": {str(p_csv)!r},
            "OUTPUT_POINTS": {str(out_pts)!r},
            "OUTPUT_ROUTES": {str(out_rts)!r},
            "OUTPUT_UNCERTAINTY": {str(out_unc)!r},
            "OUTPUT_CSV": {str(out_csv)!r},
            "OUTPUT_HTML_REPORT": {str(out_html)!r},
        }},
    ),
)

m_list, fields, _ = load_measures_csv(Path({str(m_csv)!r}))
result = invoke_merge(m_list, load_positions_file(Path({str(p_csv)!r})), fields)
assert int(p_out["TOTAL_MEASURES"]) == result.diagnostics.total_measures_dedup
assert int(p_out["RESOLVED_COUNT"]) == result.diagnostics.resolved_count
api_pts_cnt = write_merged_geojson(Path({str(api_pts)!r}), result, layer_kind="points")
assert api_pts_cnt == result.diagnostics.resolved_count
assert write_merged_geojson(Path({str(api_rts)!r}), result, layer_kind="routes") == len(result.segments)

proj = QgsProject.instance()
proj.clear()
build_trajectory_layers(result, proj, gpkg_path=Path({str(gpkg_p)!r}), target_field="NO2 (ppb)")
proj.clear()
"""
    sub_proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        cwd=tmp_path,
        env=sub_env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert sub_proc.returncode == 0, (
        f"C13 packaged-ZIP fresh-import subprocess failed:\n{sub_proc.stderr}\n{sub_proc.stdout}"
    )
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == len(camp.measure_epochs)
    assert json.loads(api_pts.read_text(encoding="utf-8"))["type"] == "FeatureCollection"
    assert json.loads(api_rts.read_text(encoding="utf-8"))["type"] == "FeatureCollection"
    verify_gpkg(gpkg_p, expected_min_layers=5, require_embedded_styles=True)


# ===========================================================================
# C14: F2 + F7 + F11 + F17
# ===========================================================================
@pytest.mark.tier3
def test_t3_c14_dock_kml_local_road_qgstask_merge_and_layer_tree_safety(
    tmp_path: Path, qgis_iface, qgis_project
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsApplication
    from e2e_tests.helpers.qgis_iface_stub import spin_event_loop_ms, wait_for_qgis_tasks

    class_factory = load_public_api("", "classFactory")
    dock_cls = load_public_api("gui.dock_widget", "EnvDataInterpolatorDock")
    assert len(Path(inspect.getfile(dock_cls)).read_text(encoding="utf-8").splitlines()) < 450

    plugin = class_factory(qgis_iface)
    plugin.initGui()
    try:
        plugin.show_dock()
        spin_event_loop_ms(100)
        assert len(qgis_project.mapLayers()) == 0

        grid = build_urban_grid_layer(n_blocks_x=3, n_blocks_y=3, block_size_m=120.0)
        qgis_project.addMapLayer(grid)
        camp = build_collinear_walk(duration_s=180, fix_step_s=60, measure_step_s=20)
        m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
        kml_pos = write_kml_points(tmp_path / "pos.kml", camp.sparse_fixes)

        load_measures_csv, load_positions_file, _, _ = resolve_core_io()
        EngineOptions = resolve_engine_options_cls()
        build_trajectory_layers, _ = resolve_cartography_api()

        measures, fields, _ = load_measures_csv(m_csv)
        positions = load_positions_file(kml_pos)
        result = invoke_merge(
            measures,
            positions,
            fields,
            options=EngineOptions(interpolation_method="offline_hmm_network", prefer_network=True),
            road_layer=grid,
        )
        wait_for_qgis_tasks(timeout_ms=5000)
        assert any(s.location_method == "hmm_local_network" for s in result.segments)

        bundle = build_trajectory_layers(
            result, qgis_project, kml_path=kml_pos, target_field="NO2 (ppb)"
        )
        grp = qgis_project.layerTreeRoot().findGroup(bundle.group_name)
        assert grp is not None and len(grp.findLayers()) == 6
    finally:
        plugin.unload()

    assert len(qgis_iface.vector_menu_actions) == 0
    assert len(qgis_iface.toolbar_actions) == 0
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is None


# ===========================================================================
# C15: F3 + F8 + F12
# ===========================================================================
@pytest.mark.tier3
def test_t3_c15_svalbard_polar_geodesy_uncertainty_and_deduped_25d_columns(
    tmp_path: Path, qgis_project
) -> None:
    ensure_qgis_app()
    from qgis.core import Qgs25DRenderer

    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()

    orig_lon, orig_lat, epsg = 15.6267, 78.2232, 32633
    t0 = 1771518000.0
    fixes = []
    # 600 s indoor dwell at Longyearbyen + 300 s outdoor walk
    for s in range(0, 601, 60):
        lon, lat = enu_to_wgs84(0.0, 0.0, orig_lon, orig_lat, epsg)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, 0.0, 0.0, 0.0, 0.0))
    for s in range(660, 901, 60):
        e_m = (s - 600) * 1.5
        lon, lat = enu_to_wgs84(e_m, 0.0, orig_lon, orig_lat, epsg)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, e_m, 0.0, 1.5, 90.0))

    m_epochs = [t0 + i * 10.0 for i in range(60)] + [t0 + 600.0 + i * 10.0 for i in range(1, 31)]
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(measures, load_positions_file(p_csv), fields)
    assert result.diagnostics.detected_projected_epsg == 32633

    bundle = build_trajectory_layers(
        result,
        qgis_project,
        surface_mode="columns_25d",
        target_field="NO2 (ppb)",
        cell_size_m=25.0,
    )
    apply_publication_symbology(bundle, result, field_name="NO2 (ppb)")
    assert 1 <= bundle.surface_layer.featureCount() < 35
    r25 = bundle.surface_layer.renderer()
    assert isinstance(r25, Qgs25DRenderer) or "25d" in r25.type().lower() or "2.5d" in r25.dump().lower()


# ===========================================================================
# C16: F6 + F11 + F13 + F17
# ===========================================================================
@pytest.mark.tier3
def test_t3_c16_dock_qsettings_basemap_persistence_map_tool_and_reloader(
    tmp_path: Path, qgis_iface, isolated_qsettings: Path
) -> None:
    ensure_qgis_app()
    from qgis.PyQt.QtCore import QSettings
    from qgis.PyQt.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox
    from qgis.gui import QgsMapToolExtent
    from e2e_tests.helpers.qgis_iface_stub import find_button_by_keywords, find_primary_tab_widget

    class_factory = load_public_api("", "classFactory")
    p1 = class_factory(qgis_iface)
    p1.initGui()
    p1.show_dock()
    dock1 = qgis_iface.dock_widgets[0]

    bm_combo = next(
        cb
        for cb in dock1.findChildren(QComboBox)
        if any("esri" in cb.itemText(i).lower() for i in range(cb.count()))
    )
    dark_idx = next(i for i in range(bm_combo.count()) if "dark" in bm_combo.itemText(i).lower())
    dark_label = bm_combo.itemText(dark_idx)
    bm_combo.setCurrentIndex(dark_idx)

    tab_w1 = find_primary_tab_widget(dock1)
    assert tab_w1 is not None
    merge_idx1 = next(
        (i for i in range(tab_w1.count()) if "merge" in tab_w1.tabText(i).lower()),
        1,
    )
    merge_page1 = tab_w1.widget(merge_idx1)
    assert merge_page1 is not None
    spins = merge_page1.findChildren(QDoubleSpinBox) + merge_page1.findChildren(QSpinBox)
    dwell_idx, dwell_sp = next(
        (idx_s, s)
        for idx_s, s in enumerate(spins)
        if s.maximum() >= 35.0 and s.minimum() <= 25.0
    )
    dwell_sp.setValue(28)
    sp_name = dwell_sp.objectName()

    btn_rect = (
        find_button_by_keywords(dock1, "draw", "extent")
        or find_button_by_keywords(dock1, "draw", "rectangle")
        or find_button_by_keywords(dock1, "extent")
    )
    assert btn_rect is not None
    btn_rect.click()
    assert isinstance(qgis_iface.mapCanvas().mapTool(), QgsMapToolExtent)

    for save_attr in ("save_settings", "_save_settings"):
        if hasattr(dock1, save_attr) and callable(getattr(dock1, save_attr)):
            getattr(dock1, save_attr)()
            break
    p1.unload()
    QSettings().sync()
    assert not isinstance(qgis_iface.mapCanvas().mapTool(), QgsMapToolExtent)

    p2 = class_factory(qgis_iface)
    p2.initGui()
    try:
        p2.show_dock()
        assert len(qgis_iface.toolbar_actions) == 1
        assert len(qgis_iface.vector_menu_actions) == 1
        dock2 = qgis_iface.dock_widgets[0]
        bm_combo2 = next(
            cb
            for cb in dock2.findChildren(QComboBox)
            if any("esri" in cb.itemText(i).lower() for i in range(cb.count()))
        )
        assert bm_combo2.currentText() == dark_label

        tab_w2 = find_primary_tab_widget(dock2)
        assert tab_w2 is not None
        merge_idx2 = next(
            (i for i in range(tab_w2.count()) if "merge" in tab_w2.tabText(i).lower()),
            1,
        )
        merge_page2 = tab_w2.widget(merge_idx2)
        assert merge_page2 is not None
        spins2 = merge_page2.findChildren(QDoubleSpinBox) + merge_page2.findChildren(QSpinBox)
        matched = (
            [s for s in spins2 if sp_name and s.objectName() == sp_name]
            or [spins2[dwell_idx]]
        )
        assert abs(float(matched[0].value()) - 28.0) < 1e-3

        camp = build_collinear_walk(duration_s=120, fix_step_s=60, measure_step_s=30)
        load_m, load_p, _, _ = resolve_core_io()
        m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
        p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
        m_list, fields, _ = load_m(m_csv)
        res = invoke_merge(m_list, load_p(p_csv), fields)
        assert len(res.records) == 5
    finally:
        p2.unload()


# ===========================================================================
# C17: F9 + F15 + F16 + F18
# ===========================================================================
@pytest.mark.tier3
def test_t3_c17_stock_qgis_no_scipy_matplotlib_processing_cv_charts_and_compliance(
    tmp_path: Path,
) -> None:
    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    env = build_isolated_subprocess_env(tmp_path)

    zip_p = tmp_path / "c17.zip"
    p_pkg = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_p)], env=env, timeout=60
    )
    assert p_pkg.returncode == 0
    p_val = subprocess.run(
        [sys.executable, str(val_script), str(zip_p), "--offline"], env=env, timeout=60
    )
    assert p_val.returncode == 0

    camp = build_curved_arterial(duration_s=240, fix_step_s=12, measure_step_s=12)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    cv_json = tmp_path / "stock_cv.json"
    cv_svg = tmp_path / "stock_cv.svg"
    charts_zip = tmp_path / "stock_charts.zip"
    html_out = tmp_path / "stock_rep.html"

    code = f"""
import importlib.abc, sys
from pathlib import Path

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(("scipy", "matplotlib", "pylab", "mpl_toolkits")):
            raise ImportError(f"Blocked {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())

from e2e_tests.conftest import (
    adapt_processing_params,
    ensure_processing_provider_registered,
    invoke_merge,
    resolve_charts_api,
    resolve_core_io,
    resolve_html_report_api,
)
from qgis import processing

ensure_processing_provider_registered()
alg_cv = "env_data_interpolator:cross_validate_trajectory"
processing.run(
    alg_cv,
    adapt_processing_params(
        alg_cv,
        {{
            "POSITIONS_FILE": {str(p_csv)!r},
            "OUTPUT_JSON": {str(cv_json)!r},
            "OUTPUT_CHART": {str(cv_svg)!r},
        }},
    ),
)

load_m, load_p, _, _ = resolve_core_io()
m_list, fields, _ = load_m(Path({str(m_csv)!r}))
res = invoke_merge(m_list, load_p(Path({str(p_csv)!r})), fields)
_, _, _, export_zip = resolve_charts_api()
cnt = export_zip(res, Path({str(charts_zip)!r}))
assert type(cnt) is int and cnt > 0
resolve_html_report_api()(res, Path({str(html_out)!r}))
assert "scipy" not in sys.modules and "matplotlib" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"
    verify_svg(cv_svg, min_primitives=4)
    verify_html_report(html_out, min_inline_svgs=1)


# ===========================================================================
# C18: F10 + F12 + F14 + F17 + F18
# ===========================================================================
@pytest.mark.tier3
def test_t3_c18_end_to_end_sample_safe_export_dir_gpkg_layout_and_repo_gate(
    tmp_path: Path, qgis_iface, qgis_project, sample_data_dir: Path
) -> None:
    from qgis.PyQt.QtWidgets import QLineEdit
    from e2e_tests.helpers.qgis_iface_stub import find_button_by_keywords, spin_event_loop_ms

    plugin_dir = resolve_plugin_dir()
    class_factory = load_public_api("", "classFactory")
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()

    plugin = class_factory(qgis_iface)
    plugin.initGui()
    try:
        plugin.show_dock()
        dock = qgis_iface.dock_widgets[0]
        btn_sample = find_button_by_keywords(dock, "sample")
        assert btn_sample is not None
        btn_sample.click()
        spin_event_loop_ms(120)

        for le in dock.findChildren(QLineEdit):
            txt = le.text().strip()
            if txt and "sample" not in Path(txt).parts and Path(txt).is_dir():
                assert not Path(txt).resolve().is_relative_to(plugin_dir)
    finally:
        plugin.unload()

    camp = build_collinear_walk(duration_s=180, fix_step_s=60, measure_step_s=15)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    m_list, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(m_list, load_positions_file(p_csv), fields)

    gpkg_out = tmp_path / "c18.gpkg"
    bundle = build_trajectory_layers(
        result, qgis_project, gpkg_path=gpkg_out, target_field="NO2 (ppb)"
    )
    apply_publication_symbology(bundle, result, field_name="NO2 (ppb)")

    a3_pdf = tmp_path / "a3_land.pdf"
    a3_png = tmp_path / "a3_land.png"
    export_publication_map(
        qgis_project, bundle, result, a3_pdf, fmt="pdf", page_size="A3", orientation="landscape", dpi=300
    )
    export_publication_map(
        qgis_project, bundle, result, a3_png, fmt="png", page_size="A3", orientation="landscape", dpi=300
    )
    verify_vector_pdf(a3_pdf, min_size_bytes=2000, full_page_px=(4960, 3507))
    verify_png(a3_png, expected_width=4960, expected_height=3507, px_tolerance=4)

    runtime_junk = [
        p for p in plugin_dir.rglob("*") if p.suffix.lower() in (".gpkg", ".pdf")
    ]
    assert runtime_junk == []

    env = build_isolated_subprocess_env(tmp_path)
    zip_out = tmp_path / "c18_release.zip"
    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    p_pkg = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)], env=env, timeout=60
    )
    assert p_pkg.returncode == 0
    p_val = subprocess.run(
        [sys.executable, str(val_script), str(zip_out), "--offline"], env=env, timeout=60
    )
    assert p_val.returncode == 0
