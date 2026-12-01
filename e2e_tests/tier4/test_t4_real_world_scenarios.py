"""Tier 4 End-to-End Real-World Urban Monitoring & Release Scenarios (S01..S10, 10 tests)."""

from __future__ import annotations

import configparser
import csv
import json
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
    _add_road_edge,
    _create_road_memory_layer,
    build_curved_arterial,
    enu_to_wgs84,
    epoch_to_utc_str,
    geodesic_distance_m,
    inject_ping_pong_spikes,
    wgs84_to_enu,
    write_gpx_track,
    write_kml_points,
    write_meteotracker_csv,
    write_plume_measures_csv,
    write_plume_positions_csv,
)

pytestmark = pytest.mark.tier4


# ===========================================================================
# S01: Full 6.33-Day Turin/Collegno Plume Flow 2 Campaign Reconstruction
# ===========================================================================
@pytest.mark.tier4
def test_t4_s01_turin_collegno_plume_campaign_full_reconstruction(
    tmp_path: Path, qgis_project, sample_data_dir: Path
) -> None:
    """(S1) Reconstruct full untouched 7,148-row / 1,666-fix Turin Plume Flow 2 dataset."""
    load_measures_csv, load_positions_file, write_merged_csv, write_merged_geojson = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    build_trajectory_layers, _ = resolve_cartography_api()

    m_file = sample_data_dir / "user_measures_20260219_20260226_1.csv"
    p_file = sample_data_dir / "user_positions_20260219_20260226_1.csv"

    measures, fields, _ = load_measures_csv(m_file, mask_sentinel_zeros=True, deduplicate=True)
    positions = load_positions_file(p_file)

    result = invoke_merge(
        measures,
        positions,
        fields,
        options=EngineOptions(allow_coarse_long_gap_hold=False),
    )
    diag = result.diagnostics

    # 1. Deduplication & Sentinel masking
    assert len(result.records) == 7147
    assert diag.total_measures_dedup == 7147
    assert diag.sentinel_zeros_masked >= 95
    pm10_masked_rows = 0
    pm25_masked_rows = 0
    for rec in result.records:
        if rec.values.get("pm 10 (ug/m3)", "").strip() == "":
            assert rec.numeric_values.get("pm 10 (Plume AQI)") is None
            pm10_masked_rows += 1
        if rec.values.get("pm 2.5 (ug/m3)", "").strip() == "":
            assert rec.numeric_values.get("pm 2.5 (Plume AQI)") is None
            pm25_masked_rows += 1
    assert pm10_masked_rows == 95
    assert pm25_masked_rows == 93

    # 2. Projection & Multipath Spike Gate
    assert diag.detected_projected_epsg == 32632
    assert diag.multipath_outliers_flagged >= 200
    assert len(result.flagged_outliers) >= 200

    # 3. Multi-hour GPS-off gaps (33.11 h & 20.28 h) and Collegno<->Turin relocations (6.5 km & 5.9 km)
    unresolved_intervals = (
        (1771640101.0, 1771705862.0),  # 6.5 km / 18.27 h Collegno<->Turin relocation
        (1771720549.0, 1771839743.0),  # 33.11 h GPS-off gap
        (1771872060.0, 1771945082.0),  # 20.28 h GPS-off gap
        (1771972044.0, 1772059382.0),  # 5.9 km / 24.26 h Collegno<->Turin relocation
    )
    for gap_start, gap_end in unresolved_intervals:
        interior = [
            r for r in result.records if (gap_start + 180.0) < r.timestamp < (gap_end - 180.0)
        ]
        assert len(interior) > 50
        for r in interior:
            assert r.regime == "unresolved_gap"
            assert r.latitude is None and r.longitude is None
            assert r.confidence_score == 0

    # 4. Active transit interpolation vastly beats legacy 49 rows
    assert diag.interpolated_count >= 400
    assert diag.resolved_count + diag.unresolved_count == 7147

    # 5. Typed CSV, GeoJSON, and GPKG exports
    out_csv = tmp_path / "turin_merged.csv"
    assert write_merged_csv(out_csv, result) == 7147

    pts_gj = tmp_path / "turin_points.geojson"
    rts_gj = tmp_path / "turin_routes.geojson"
    unc_gj = tmp_path / "turin_unc.geojson"
    n_pts = write_merged_geojson(pts_gj, result, layer_kind="points")
    assert n_pts == diag.resolved_count
    write_merged_geojson(rts_gj, result, layer_kind="routes")
    write_merged_geojson(unc_gj, result, layer_kind="uncertainty")

    fc = json.loads(pts_gj.read_text(encoding="utf-8"))
    spatial_feats = [f for f in fc["features"] if f["geometry"] is not None]
    assert len(spatial_feats) == diag.resolved_count
    for f in spatial_feats[:200]:
        lon, lat = f["geometry"]["coordinates"][:2]
        assert 7.50 <= lon <= 7.75 and 45.00 <= lat <= 45.15

    gpkg_out = tmp_path / "turin_campaign.gpkg"
    build_trajectory_layers(
        result, qgis_project, gpkg_path=gpkg_out, target_field="NO2 (ppb)"
    )
    verify_gpkg(gpkg_out, expected_min_layers=5, require_embedded_styles=True)


# ===========================================================================
# S02: Quantitative Spatial Cross-Validation Benchmark vs Legacy 37.04 m
# ===========================================================================
@pytest.mark.tier4
def test_t4_s02_turin_spatial_cross_validation_benchmark_vs_legacy(
    sample_data_dir: Path,
) -> None:
    """(S2) Benchmark spatial CV on real Turin trajectory vs legacy 37.04 m moving baseline."""
    _, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()

    positions = load_positions_file(sample_data_dir / "user_positions_20260219_20260226_1.csv")
    report = invoke_cross_validator(
        positions,
        options=EngineOptions(enable_spike_filter=True),
        holdout_modes=["loocv", "block_60s", "block_180s", "block_300s"],
    )

    modes_seen = {m.holdout_mode for m in report.metrics}
    assert {"loocv", "block_60s", "block_180s", "block_300s"}.issubset(modes_seen)
    for m in report.metrics:
        assert m.n_evaluated >= 25

    assert report.best_median_error_m < 18.5, (
        f"Expected >50% improvement (<18.5 m) vs 37.04 m legacy baseline, got {report.best_median_error_m:.2f} m"
    )
    assert report.best_rmse_m < report.legacy_rmse_m
    assert max(m.improvement_vs_legacy_pct for m in report.metrics) > 0.0

    best_entries = [m for m in report.metrics if m.method == report.best_method]
    assert any(0.80 <= m.empirical_coverage_95 <= 1.0 for m in best_entries)
    assert len(report.per_point_errors.get(report.best_method, [])) > 0
    assert json.dumps(report.to_dict())
    assert len(report.summary_text.strip()) > 0


# ===========================================================================
# S03: Urban Street-Canyon & Divided Controviali Offline HMM Campaign
# ===========================================================================
@pytest.mark.tier4
def test_t4_s03_turin_controviali_offline_hmm_and_styled_gpkg(
    tmp_path: Path, qgis_project
) -> None:
    """(S3) Multi-corridor divided boulevard + one-way loop HMM Viterbi & styled 6-layer GPKG."""
    ensure_qgis_app()
    from qgis.core import QgsSingleSymbolRenderer, QgsVectorLayer

    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()

    orig_lon, orig_lat = 7.657120, 45.066250
    corso_vl = _create_road_memory_layer("turin_corso_network", crs_epsg=4326)
    xs = np.linspace(0.0, 600.0, 7)
    main_pts = [enu_to_wgs84(float(x), 0.0, orig_lon, orig_lat) for x in xs]
    north_contro = [enu_to_wgs84(float(x), 18.0, orig_lon, orig_lat) for x in xs]
    north_loop = [enu_to_wgs84(float(x), 90.0, orig_lon, orig_lat) for x in xs]

    for i in range(len(xs) - 1):
        # Main corso Eastbound-only ('FT'); North loop Westbound-only ('FT')
        _add_road_edge(corso_vl, [main_pts[i], main_pts[i + 1]], f"main_{i}", "FT", 50.0)
        _add_road_edge(corso_vl, [north_contro[i], north_contro[i + 1]], f"contro_{i}", "FT", 30.0)
        _add_road_edge(corso_vl, [north_loop[i + 1], north_loop[i]], f"loop_wb_{i}", "FT", 45.0)
    # Connectors ONLY at x=0 and x=600
    _add_road_edge(corso_vl, [main_pts[0], north_contro[0]], "c_w1", "B", 25.0)
    _add_road_edge(corso_vl, [north_contro[0], north_loop[0]], "c_w2", "B", 25.0)
    _add_road_edge(corso_vl, [main_pts[-1], north_contro[-1]], "c_e1", "B", 25.0)
    _add_road_edge(corso_vl, [north_contro[-1], north_loop[-1]], "c_e2", "B", 25.0)
    corso_vl.updateExtents()

    # (a) Noisy Eastbound transect along main corso N=0 (with 12m canyon bias + 2 wild 160m spikes)
    t0 = 1771518000.0
    rng = np.random.default_rng(303)
    eb_fixes = []
    for i in range(13):
        ts = t0 + i * 25.0
        e_m = i * 45.0 + 20.0
        n_m = 11.5 if i == 6 else float(rng.normal(0.0, 4.5))
        lon, lat = enu_to_wgs84(e_m, n_m, orig_lon, orig_lat)
        eb_fixes.append(GroundTruthPoint(ts, epoch_to_utc_str(ts), lon, lat, e_m, n_m, 1.8, 90.0))
    eb_spiky = inject_ping_pong_spikes(
        eb_fixes, [(3, 0.0, -165.0), (9, 0.0, 175.0)], origin_lon=orig_lon, origin_lat=orig_lat
    )
    m_eb = [t0 + i * 10.0 for i in range(31)]
    m_csv = write_plume_measures_csv(tmp_path / "m_eb.csv", m_eb)
    p_csv = write_plume_positions_csv(tmp_path / "p_eb.csv", eb_spiky)
    ref_kml = write_kml_points(tmp_path / "ref.kml", eb_fixes[:5])

    measures, fields, _ = load_measures_csv(m_csv)
    res_eb = invoke_merge(
        measures,
        load_positions_file(p_csv),
        fields,
        options=EngineOptions(
            interpolation_method="offline_hmm_network",
            prefer_network=True,
            enable_spike_filter=True,
        ),
        road_layer=corso_vl,
    )
    errs = []
    for r in res_eb.records:
        dt = r.timestamp - t0
        true_e = 20.0 + 1.8 * dt
        tlon, tlat = enu_to_wgs84(true_e, 0.0, orig_lon, orig_lat)
        errs.append(geodesic_distance_m(r.longitude, r.latitude, tlon, tlat))
    assert float(np.median(errs)) < 8.0

    # (b) Westbound pedestrian vs Westbound driving along oneway='FT' main corso
    lon_w0, lat_w0 = enu_to_wgs84(550.0, 0.0, orig_lon, orig_lat)
    lon_w1, lat_w1 = enu_to_wgs84(50.0, 0.0, orig_lon, orig_lat)
    walk_p = write_plume_positions_csv(
        tmp_path / "pw.csv",
        [
            GroundTruthPoint(t0, epoch_to_utc_str(t0), lon_w0, lat_w0, 550.0, 0.0, 1.4, 270.0),
            GroundTruthPoint(t0 + 350.0, epoch_to_utc_str(t0 + 350.0), lon_w1, lat_w1, 50.0, 0.0, 1.4, 270.0),
        ],
    )
    mw_list, fw, _ = load_measures_csv(write_plume_measures_csv(tmp_path / "mw.csv", [t0 + 175.0]))
    res_walk = invoke_merge(
        mw_list,
        load_positions_file(walk_p),
        fw,
        options=EngineOptions(interpolation_method="offline_hmm_network", prefer_network=True),
        road_layer=corso_vl,
    )
    _, n_walk = wgs84_to_enu(res_walk.records[0].longitude, res_walk.records[0].latitude, orig_lon, orig_lat)
    assert abs(n_walk) <= 5.0

    drive_p = write_plume_positions_csv(
        tmp_path / "pd.csv",
        [
            GroundTruthPoint(t0, epoch_to_utc_str(t0), lon_w0, lat_w0, 550.0, 0.0, 14.0, 270.0),
            GroundTruthPoint(t0 + 48.0, epoch_to_utc_str(t0 + 48.0), lon_w1, lat_w1, 50.0, 0.0, 14.0, 270.0),
        ],
    )
    md_list, fd, _ = load_measures_csv(write_plume_measures_csv(tmp_path / "md.csv", [t0 + 24.0]))
    res_drive = invoke_merge(
        md_list,
        load_positions_file(drive_p),
        fd,
        options=EngineOptions(interpolation_method="offline_hmm_network", prefer_network=True),
        road_layer=corso_vl,
    )
    _, n_drive = wgs84_to_enu(res_drive.records[0].longitude, res_drive.records[0].latitude, orig_lon, orig_lat)
    assert n_drive >= 50.0

    # Export 6-layer GPKG and verify automatic style restoration in a fresh QgsProject
    gpkg_p = tmp_path / "s03_corso.gpkg"
    bundle = build_trajectory_layers(
        res_eb, qgis_project, gpkg_path=gpkg_p, kml_path=ref_kml, target_field="NO2 (ppb)"
    )
    apply_publication_symbology(bundle, res_eb, field_name="NO2 (ppb)", ramp_name="Viridis")
    if "gpkg" in bundle.points_layer.source().lower():
        bundle.points_layer.saveStyleToDatabase("default", "", True, "")

    info = verify_gpkg(gpkg_p, expected_min_layers=5, require_embedded_styles=True)
    qgis_project.clear()
    pts_tbl = next(k for k in info["layers"] if "point" in k.lower() or "measure" in k.lower())
    reloaded = QgsVectorLayer(f"{gpkg_p}|layername={pts_tbl}", "pts", "ogr")
    assert reloaded.isValid() and not isinstance(reloaded.renderer(), QgsSingleSymbolRenderer)


# ===========================================================================
# S04: Multi-Modal Commuter Workflow Including Rapid Transit / Metro Corridor
# ===========================================================================
@pytest.mark.tier4
def test_t4_s04_multimodal_commuter_with_underground_metro_corridor(tmp_path: Path) -> None:
    """(S4) Full commuter day: dwell -> walk -> 44.5 m/s underground metro -> walk -> dwell -> bike."""
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    _, _, export_chart, _ = resolve_charts_api()

    t0 = 1771518000.0
    fixes: list[GroundTruthPoint] = []
    cur_t = t0
    cur_e = 0.0

    # 1. Home dwell: 30 min (1800 s)
    for s in range(0, 1801, 180):
        lon, lat = enu_to_wgs84(cur_e, 0.0)
        fixes.append(GroundTruthPoint(cur_t + s, epoch_to_utc_str(cur_t + s), lon, lat, cur_e, 0.0, 0.0, 0.0))
    cur_t += 1800.0

    # 2. Walk to Fermi station: 12 min (720 s @ 1.4 m/s = 1008 m)
    for s in range(60, 721, 60):
        e_m = cur_e + 1.4 * s
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(cur_t + s, epoch_to_utc_str(cur_t + s), lon, lat, e_m, 0.0, 1.4, 90.0))
    cur_t += 720.0
    cur_e += 1008.0

    # 3. Underground Metro Line 1: 6 coarse station-portal hops (32 s each, up to 44.8 m/s)
    metro_start_t = cur_t
    for hop in range(1, 7):
        step_e = 1430.0 if hop in (2, 4) else 1050.0  # 44.69 m/s peak!
        cur_e += step_e
        cur_t += 32.0
        lon, lat = enu_to_wgs84(cur_e, 0.0)
        fixes.append(GroundTruthPoint(cur_t, epoch_to_utc_str(cur_t), lon, lat, cur_e, 0.0, step_e / 32.0, 90.0))
    metro_end_t = cur_t

    # 4. Walk to downtown studio: 10 min (600 s @ 1.4 m/s = 840 m)
    for s in range(60, 601, 60):
        e_m = cur_e + 1.4 * s
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(cur_t + s, epoch_to_utc_str(cur_t + s), lon, lat, e_m, 0.0, 1.4, 90.0))
    cur_t += 600.0
    cur_e += 840.0

    # 5. Office dwell: 60 min (3600 s)
    for s in range(300, 3601, 300):
        lon, lat = enu_to_wgs84(cur_e, 0.0)
        fixes.append(GroundTruthPoint(cur_t + s, epoch_to_utc_str(cur_t + s), lon, lat, cur_e, 0.0, 0.0, 0.0))
    cur_t += 3600.0

    # 6. Cycling return: 20 min (1200 s @ 4.8 m/s Westbound)
    for s in range(60, 1201, 60):
        e_m = cur_e - 4.8 * s
        lon, lat = enu_to_wgs84(e_m, 0.0)
        fixes.append(GroundTruthPoint(cur_t + s, epoch_to_utc_str(cur_t + s), lon, lat, e_m, 0.0, 4.8, 270.0))
    cur_t += 1200.0

    m_epochs = list(np.arange(t0, cur_t + 1.0, 15.0))
    m_csv = write_plume_measures_csv(tmp_path / "commuter_m.csv", m_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "commuter_p.csv", fixes)

    measures, fields, _ = load_measures_csv(m_csv)
    result = invoke_merge(measures, load_positions_file(p_csv), fields)

    metro_records = [
        r for r in result.records if (metro_start_t + 6.0) < r.timestamp < (metro_end_t - 6.0)
    ]
    assert len(metro_records) >= 6
    for mr in metro_records:
        assert mr.regime in ("transit_interpolated", "exact_match")
        assert mr.movement_mode != "unknown"
        assert mr.latitude is not None

    walk_r95 = [
        r.uncertainty_radius_95_m
        for r in result.records
        if r.movement_mode == "walking" and r.regime == "transit_interpolated"
    ]
    metro_r95 = [
        r.uncertainty_radius_95_m
        for r in metro_records
        if r.regime == "transit_interpolated"
    ]
    assert len(walk_r95) > 0 and len(metro_r95) > 0
    assert float(np.mean(metro_r95)) > float(np.mean(walk_r95))

    for kind in ("kinematics", "uncertainty_gaps", "regime_distribution"):
        svg_p = tmp_path / f"s04_{kind}.svg"
        export_chart(result, svg_p, kind=kind, field_name="NO2 (ppb)", fmt="svg")
        verify_svg(svg_p, min_primitives=5)


# ===========================================================================
# S05: Publication Cartography & Multi-Field Batch Map/Chart Archive
# ===========================================================================
@pytest.mark.tier4
def test_t4_s05_publication_cartography_vector_layouts_and_batch_zips(
    tmp_path: Path, qgis_project
) -> None:
    """(S5) WHO bands, Positron basemap, A4/A3 vector PDFs, SVG, 300-DPI PNG, Maps/Charts ZIPs, HTML5."""
    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    presets, add_or_activate_basemap, get_basemap_attribution = resolve_basemap_api()
    export_publication_map = resolve_print_layout_api()
    _, _, _, export_all_charts_zip = resolve_charts_api()
    generate_html_report = resolve_html_report_api()

    camp = build_curved_arterial(duration_s=300, fix_step_s=20, measure_step_s=10)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)
    result = invoke_merge(measures, positions, fields)
    cv = invoke_cross_validator(positions, holdout_modes=["loocv"])

    bundle = build_trajectory_layers(
        result, qgis_project, surface_mode="hex_grid", target_field="pm 2.5 (ug/m3)"
    )
    apply_publication_symbology(
        bundle, result, field_name="pm 2.5 (ug/m3)", use_who_bands=True
    )
    pos_preset = find_basemap_preset(presets, "Positron")
    add_or_activate_basemap(qgis_project, pos_preset)
    attr = get_basemap_attribution(pos_preset)

    a4_pdf = tmp_path / "s05_a4.pdf"
    a3_pdf = tmp_path / "s05_a3_portrait.pdf"
    svg_p = tmp_path / "s05.svg"
    png_p = tmp_path / "s05.png"

    export_publication_map(
        qgis_project,
        bundle,
        result,
        a4_pdf,
        fmt="pdf",
        page_size="A4",
        orientation="landscape",
        cv_report=cv,
        attribution=attr,
    )
    export_publication_map(
        qgis_project,
        bundle,
        result,
        a3_pdf,
        fmt="pdf",
        page_size="A3",
        orientation="portrait",
        cv_report=cv,
        attribution=attr,
    )
    export_publication_map(
        qgis_project, bundle, result, svg_p, fmt="svg", field_name="pm 2.5 (ug/m3)", cv_report=cv, attribution=attr
    )
    export_publication_map(
        qgis_project, bundle, result, png_p, fmt="png", page_size="A4", orientation="landscape", dpi=300
    )

    verify_vector_pdf(a4_pdf, min_size_bytes=2000, full_page_px=(3507, 2480))
    verify_vector_pdf(a3_pdf, min_size_bytes=2000, full_page_px=(3507, 4960))
    s_info = verify_svg(svg_p, min_primitives=20)
    if s_info["counts_by_tag"].get("text", 0) > 0:
        assert "OpenStreetMap" in s_info["raw_text"]
    else:
        attr_subpaths = sum(d.count("M") for d in s_info["path_d_list"])
        assert attr_subpaths >= 50
        ctrl_svg = tmp_path / "s05_ctrl.svg"
        export_publication_map(
            qgis_project,
            bundle,
            result,
            ctrl_svg,
            fmt="svg",
            field_name="pm 2.5 (ug/m3)",
            title="A",
            subtitle="B",
            cv_report=None,
            attribution="C",
        )
        ctrl_info = verify_svg(ctrl_svg, min_primitives=10)
        ctrl_subpaths = sum(d.count("M") for d in ctrl_info["path_d_list"])
        assert attr_subpaths > ctrl_subpaths
        assert s_info["raw_text"] != ctrl_info["raw_text"]
    verify_png(png_p, expected_width=3507, expected_height=2480, px_tolerance=4)

    # Batch multi-field Maps ZIP across 3 numeric fields
    maps_zip = tmp_path / "batch_maps.zip"
    with zipfile.ZipFile(maps_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fld in ("NO2 (ppb)", "pm 2.5 (ug/m3)", "pm 10 (ug/m3)"):
            apply_publication_symbology(bundle, result, field_name=fld)
            fp = tmp_path / f"map_{fld[:4].strip()}.pdf"
            export_publication_map(qgis_project, bundle, result, fp, fmt="pdf", field_name=fld)
            zf.write(fp, arcname=fp.name)
    with zipfile.ZipFile(maps_zip, "r") as zf:
        assert zf.testzip() is None and len(zf.namelist()) == 3

    charts_zip = tmp_path / "batch_charts.zip"
    c_count = export_all_charts_zip(result, charts_zip, cv_report=cv)
    assert type(c_count) is int and c_count >= 3

    html_p = tmp_path / "s05_report.html"
    generate_html_report(result, html_p, cv_report=cv)
    verify_html_report(html_p, min_inline_svgs=2)


# ===========================================================================
# S06: Chained Headless QGIS Processing Toolbox Pipeline
# ===========================================================================
@pytest.mark.tier4
def test_t4_s06_chained_headless_qgis_processing_pipeline(tmp_path: Path) -> None:
    """(S6) Sequential execution of all 3 native Processing algorithms + Modeler chaining."""
    ensure_processing_provider_registered()
    from qgis import processing
    from qgis.core import QgsProcessing, QgsProcessingContext, QgsProcessingUtils, QgsVectorLayer

    camp = build_curved_arterial(duration_s=240, fix_step_s=20, measure_step_s=10)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    ctx = QgsProcessingContext()

    # Step 1: reconstruct_trajectory
    rec_csv = tmp_path / "s06_rec.csv"
    rec_html = tmp_path / "s06_rec.html"
    alg1 = "env_data_interpolator:reconstruct_trajectory"
    out1 = processing.run(
        alg1,
        adapt_processing_params(
            alg1,
            {
                "MEASURES_CSV": str(m_csv),
                "POSITIONS_FILE": str(p_csv),
                "OUTPUT_POINTS": QgsProcessing.TEMPORARY_OUTPUT,
                "OUTPUT_ROUTES": QgsProcessing.TEMPORARY_OUTPUT,
                "OUTPUT_UNCERTAINTY": QgsProcessing.TEMPORARY_OUTPUT,
                "OUTPUT_CSV": str(rec_csv),
                "OUTPUT_HTML_REPORT": str(rec_html),
            },
        ),
        context=ctx,
    )
    pts_lyr = out1["OUTPUT_POINTS"]
    if not isinstance(pts_lyr, QgsVectorLayer):
        pts_lyr = QgsProcessingUtils.mapLayerFromString(str(pts_lyr), ctx)
    assert pts_lyr is not None and pts_lyr.featureCount() == int(out1["RESOLVED_COUNT"])
    with rec_csv.open("r", encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == int(out1["TOTAL_MEASURES"])

    # Chain OUTPUT_POINTS into native:buffer
    buf_out = processing.run(
        "native:buffer",
        {
            "INPUT": pts_lyr,
            "DISTANCE": 0.0005,
            "SEGMENTS": 5,
            "END_CAP_STYLE": 0,
            "JOIN_STYLE": 0,
            "MITER_LIMIT": 2,
            "DISSOLVE": False,
            "OUTPUT": QgsProcessing.TEMPORARY_OUTPUT,
        },
        context=ctx,
    )["OUTPUT"]
    if not isinstance(buf_out, QgsVectorLayer):
        buf_out = QgsProcessingUtils.mapLayerFromString(str(buf_out), ctx)
    assert buf_out.featureCount() == pts_lyr.featureCount()

    # Step 2: cross_validate_trajectory
    cv_json = tmp_path / "s06_cv.json"
    cv_svg = tmp_path / "s06_cv.svg"
    alg2 = "env_data_interpolator:cross_validate_trajectory"
    out2 = processing.run(
        alg2,
        adapt_processing_params(
            alg2,
            {
                "POSITIONS_FILE": str(p_csv),
                "OUTPUT_JSON": str(cv_json),
                "OUTPUT_CHART": str(cv_svg),
            },
        ),
        context=ctx,
    )
    assert cv_json.is_file() and float(out2["BEST_MEDIAN_ERROR_M"]) < 30.0
    verify_svg(cv_svg, min_primitives=4)

    # Step 3: export_publication_outputs
    pub_paths = {
        "OUTPUT_GPKG": tmp_path / "s06.gpkg",
        "OUTPUT_MAP_PDF": tmp_path / "s06.pdf",
        "OUTPUT_MAP_PNG": tmp_path / "s06.png",
        "OUTPUT_MAP_SVG": tmp_path / "s06.svg",
        "OUTPUT_CHART_PNG": tmp_path / "s06_chart.png",
        "OUTPUT_CHART_SVG": tmp_path / "s06_chart.svg",
        "OUTPUT_HTML_REPORT": tmp_path / "s06_pub.html",
    }
    alg3 = "env_data_interpolator:export_publication_outputs"
    processing.run(
        alg3,
        adapt_processing_params(
            alg3,
            {
                "MEASURES_CSV": str(m_csv),
                "POSITIONS_FILE": str(p_csv),
                "TARGET_FIELD": "NO2 (ppb)",
                "SURFACE_MODE": "hex_grid",
                "COLOR_RAMP": "Viridis",
                "CHART_THEME": "Scientific",
                "BASEMAP_PRESET": "Offline Clean Graticule",
                **{k: str(v) for k, v in pub_paths.items()},
            },
        ),
        context=ctx,
    )
    verify_gpkg(pub_paths["OUTPUT_GPKG"], expected_min_layers=4, require_embedded_styles=True)
    verify_vector_pdf(pub_paths["OUTPUT_MAP_PDF"], min_size_bytes=1500, full_page_px=(3507, 2480))
    verify_png(pub_paths["OUTPUT_MAP_PNG"], min_rgb_std=2.0)
    verify_svg(pub_paths["OUTPUT_MAP_SVG"], min_primitives=10)
    verify_png(pub_paths["OUTPUT_CHART_PNG"], min_rgb_std=2.0)
    verify_svg(pub_paths["OUTPUT_CHART_SVG"], min_primitives=5)
    verify_html_report(pub_paths["OUTPUT_HTML_REPORT"], min_inline_svgs=1)


# ===========================================================================
# S07: Full 6-Tab EnvDataInterpolatorDock Session & Plugin Reloader Lifecycle
# ===========================================================================
@pytest.mark.tier4
def test_t4_s07_full_dockwidget_session_qsettings_and_plugin_reloader(
    qgis_iface, qgis_project, isolated_qsettings: Path, sample_data_dir: Path
) -> None:
    """(S7) Complete 6-tab researcher UI workflow, QgsMapToolExtent, QSettings, and clean reload."""
    ensure_qgis_app()
    from qgis.PyQt.QtCore import QSettings
    from qgis.PyQt.QtWidgets import QComboBox, QLineEdit
    from qgis.core import QgsApplication
    from qgis.gui import QgsMapToolExtent
    from e2e_tests.helpers.qgis_iface_stub import (
        find_button_by_keywords,
        find_primary_tab_widget,
        spin_event_loop_ms,
        wait_for_qgis_tasks,
    )

    plugin_dir = resolve_plugin_dir()
    class_factory = load_public_api("", "classFactory")

    p1 = class_factory(qgis_iface)
    p1.initGui()
    assert len(qgis_iface.vector_menu_actions) == 1
    assert len(qgis_iface.toolbar_actions) == 1
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is not None

    p1.show_dock()
    spin_event_loop_ms(400)
    assert len(qgis_project.mapLayers()) == 0, "show_dock() injected unsolicited startup layers"

    dock1 = qgis_iface.dock_widgets[0]
    tabs = find_primary_tab_widget(dock1)
    assert tabs is not None and tabs.count() == 6

    btn_sample = find_button_by_keywords(dock1, "sample")
    assert btn_sample is not None
    btn_sample.click()
    spin_event_loop_ms(120)

    for le in dock1.findChildren(QLineEdit):
        val = le.text().strip()
        if val and "sample" not in Path(val).parts and Path(val).is_dir():
            assert not Path(val).resolve().is_relative_to(plugin_dir)

    btn_run = find_button_by_keywords(dock1, "run", "merge") or find_button_by_keywords(dock1, "merge")
    if btn_run is not None and btn_run.isEnabled():
        btn_run.click()
        wait_for_qgis_tasks(timeout_ms=20000)

    btn_rect = (
        find_button_by_keywords(dock1, "draw", "extent")
        or find_button_by_keywords(dock1, "draw", "rectangle")
        or find_button_by_keywords(dock1, "extent")
    )
    assert btn_rect is not None
    btn_rect.click()
    assert isinstance(qgis_iface.mapCanvas().mapTool(), QgsMapToolExtent)

    bm_combo = next(
        cb
        for cb in dock1.findChildren(QComboBox)
        if any("esri" in cb.itemText(i).lower() for i in range(cb.count()))
    )
    idx_dark = next(i for i in range(bm_combo.count()) if "dark" in bm_combo.itemText(i).lower())
    chosen_bm = bm_combo.itemText(idx_dark)
    bm_combo.setCurrentIndex(idx_dark)

    for save_attr in ("save_settings", "_save_settings"):
        if hasattr(dock1, save_attr) and callable(getattr(dock1, save_attr)):
            getattr(dock1, save_attr)()
            break

    p1.unload()
    QSettings().sync()
    assert not isinstance(qgis_iface.mapCanvas().mapTool(), QgsMapToolExtent)
    assert len(qgis_iface.vector_menu_actions) == 0
    assert len(qgis_iface.toolbar_actions) == 0
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is None

    p2 = class_factory(qgis_iface)
    p2.initGui()
    p2.show_dock()
    dock2 = qgis_iface.dock_widgets[0]
    bm_combo2 = next(
        cb
        for cb in dock2.findChildren(QComboBox)
        if any("esri" in cb.itemText(i).lower() for i in range(cb.count()))
    )
    assert bm_combo2.currentText() == chosen_bm
    p2.unload()


# ===========================================================================
# S08: Stock-QGIS Zero-Extra-Dependency (scipy=None, matplotlib=None) Run
# ===========================================================================
@pytest.mark.tier4
def test_t4_s08_stock_qgis_zero_scipy_matplotlib_subprocess_workflow(tmp_path: Path) -> None:
    """(S8) Full merge, CV, 6x2 PNG+SVG charts, batch ZIP, and HTML5 report without scipy/matplotlib."""
    camp = build_curved_arterial(duration_s=240, fix_step_s=15, measure_step_s=10)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    out_dir = tmp_path / "stock_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    status_json = out_dir / "status.json"

    env = build_isolated_subprocess_env(tmp_path)
    code = f"""
import importlib.abc, json, sys
from pathlib import Path

BLOCKED = ("scipy", "matplotlib", "pylab", "mpl_toolkits", "networkx", "shapely", "pyproj")
class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == b or fullname.startswith(b + ".") for b in BLOCKED):
            raise ModuleNotFoundError(f"Blocked {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())

from e2e_tests.conftest import (
    ensure_qgis_app,
    invoke_cross_validator,
    invoke_merge,
    resolve_charts_api,
    resolve_core_io,
    resolve_engine_options_cls,
    resolve_html_report_api,
)

ensure_qgis_app()
load_m, load_p, _, _ = resolve_core_io()
EngineOptions = resolve_engine_options_cls()
m_list, fields, _ = load_m(Path({str(m_csv)!r}))
p_list = load_p(Path({str(p_csv)!r}))

for method in ("auto_hybrid", "turn_damped_pchip", "kalman_rts"):
    res = invoke_merge(m_list, p_list, fields, options=EngineOptions(interpolation_method=method))
    assert res.diagnostics.resolved_count == len(m_list)

cv = invoke_cross_validator(p_list, holdout_modes=["loocv"])
kinds, _, export_chart, export_zip = resolve_charts_api()
odir = Path({str(out_dir)!r})

req_kinds = ["timeseries", "uncertainty_gaps", "kinematics", "regime_distribution", "cv_benchmark", "multi_pollutant"]
for k in req_kinds:
    export_chart(res, odir / f"{{k}}.png", kind=k, field_name="NO2 (ppb)", cv_report=cv, fmt="png")
    export_chart(res, odir / f"{{k}}.svg", kind=k, field_name="NO2 (ppb)", cv_report=cv, fmt="svg")

z_cnt = export_zip(res, odir / "charts.zip", cv_report=cv)
resolve_html_report_api()(res, odir / "report.html", cv_report=cv)

Path({str(status_json)!r}).write_text(json.dumps({{
    "scipy_loaded": "scipy" in sys.modules,
    "matplotlib_loaded": "matplotlib" in sys.modules,
    "resolved_count": res.diagnostics.resolved_count,
    "best_median_error_m": cv.best_median_error_m,
    "zip_count": z_cnt,
}}), encoding="utf-8")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"S08 subprocess failed:\n{proc.stderr}\n{proc.stdout}"
    st = json.loads(status_json.read_text(encoding="utf-8"))
    assert st["scipy_loaded"] is False and st["matplotlib_loaded"] is False
    assert st["resolved_count"] > 0 and st["best_median_error_m"] < 20.0
    assert st["zip_count"] >= 6

    for k in (
        "timeseries",
        "uncertainty_gaps",
        "kinematics",
        "regime_distribution",
        "cv_benchmark",
        "multi_pollutant",
    ):
        verify_png(out_dir / f"{k}.png", min_rgb_std=1.5)
        verify_svg(out_dir / f"{k}.svg", min_primitives=4)
    verify_html_report(out_dir / "report.html", min_inline_svgs=2)


# ===========================================================================
# S09: Third-Party Meteotracker + GPX/KML + Ephemeral OSRM Cache Campaign
# ===========================================================================
@pytest.mark.tier4
def test_t4_s09_meteotracker_gpx_kml_and_local_osrm_cache_campaign(
    tmp_path: Path, qgis_project
) -> None:
    """(S9) Meteotracker CSV (late float row 106+) + GPX + KML + Local OSRM multi-profile & cache."""
    load_measures_csv, load_positions_file, write_merged_csv, write_merged_geojson = resolve_core_io()
    EngineOptions = resolve_engine_options_cls()
    build_trajectory_layers, _ = resolve_cartography_api()

    t0 = 1771518000.0
    mt_rows = []
    for i in range(140):
        pm_val = "14.6" if i >= 105 else str((i % 35) + 1)
        mt_rows.append(
            {
                "date": epoch_to_utc_str(t0 + i * 5.0, iso_t=True),
                "lat": "",
                "lon": "",
                "pm2.5": pm_val,
                "pm10": "24",
                "temp_c": "15",
                "speed_mps": "",
                "altitude_m": "",
            }
        )
    mt_csv = write_meteotracker_csv(tmp_path / "mt_140.csv", mt_rows)

    fixes = []
    # Walking 0..350s (1.4 m/s), then Driving 350..700s (11.0 m/s)
    cur_e = 0.0
    for s in range(0, 351, 70):
        cur_e = 1.4 * s
        lon, lat = enu_to_wgs84(cur_e, cur_e * 0.5)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, cur_e, cur_e * 0.5, 1.4, 60.0))
    base_e = cur_e
    for s in range(420, 701, 70):
        cur_e = base_e + 11.0 * (s - 350)
        lon, lat = enu_to_wgs84(cur_e, cur_e * 0.5)
        fixes.append(GroundTruthPoint(t0 + s, epoch_to_utc_str(t0 + s), lon, lat, cur_e, cur_e * 0.5, 11.0, 60.0))

    gpx_p = write_gpx_track(tmp_path / "s09.gpx", fixes)
    ref_kml = write_kml_points(tmp_path / "s09_ref.kml", fixes)

    measures, fields, _ = load_measures_csv(mt_csv)
    positions = load_positions_file(gpx_p)

    with EphemeralOsrmServer() as srv:
        opts = EngineOptions(
            interpolation_method="online_osrm_network",
            prefer_network=True,
            osrm_base_url=srv.base_url,
        )
        res1 = invoke_merge(measures, positions, fields, options=opts)
        run1_count = len(srv.requests)
        assert run1_count >= 2
        for req in srv.requests:
            ua = req.user_agent.lower()
            assert "python-urllib" not in ua and ("qgis" in ua or "interpolator" in ua)
        profiles_used = {(r.profile_prefix or r.osrm_profile) for r in srv.requests}
        assert len(profiles_used) >= 2

        srv.clear_requests()
        res2 = invoke_merge(measures, positions, fields, options=opts)
        assert len(srv.requests) == 0, "Expected 0 duplicate HTTP calls on cached Run 2!"

    for r1, r2 in zip(res1.records, res2.records):
        assert abs(r1.latitude - r2.latitude) <= 1e-7
        assert abs(r1.longitude - r2.longitude) <= 1e-7

    out_csv = tmp_path / "s09_out.csv"
    assert write_merged_csv(out_csv, res1) == 140
    out_gj = tmp_path / "s09_pts.geojson"
    write_merged_geojson(out_gj, res1, layer_kind="points")
    fc = json.loads(out_gj.read_text(encoding="utf-8"))
    assert fc["features"][110]["properties"]["pm2.5"] == pytest.approx(14.6, abs=1e-6)

    bundle = build_trajectory_layers(res1, qgis_project, kml_path=ref_kml, target_field="pm2.5")
    assert bundle.kml_layer is not None and bundle.kml_layer.isValid()
    feats = list(bundle.points_layer.getFeatures())
    assert float(feats[110]["pm2.5"]) == pytest.approx(14.6, abs=1e-6)


# ===========================================================================
# S10: Official plugins.qgis.org Packaging, Compliance & Fresh-Install Smoke
# ===========================================================================
@pytest.mark.tier4
def test_t4_s10_official_qgis_repo_packaging_compliance_and_fresh_install_smoke(
    tmp_path: Path,
) -> None:
    """(S10) Build release ZIP, run offline repo validator + flake8, unzip into fresh dir & smoke test."""
    ensure_qgis_app()
    from qgis.PyQt.QtGui import QImage

    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    plugin_dir = resolve_plugin_dir()
    env = build_isolated_subprocess_env(tmp_path)

    zip_out = tmp_path / "environmental_data_interpolator.zip"
    p_pkg = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_pkg.returncode == 0, f"{p_pkg.stderr}\n{p_pkg.stdout}"

    p_val = subprocess.run(
        [sys.executable, str(val_script), str(zip_out), "--offline"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_val.returncode == 0, f"{p_val.stderr}\n{p_val.stdout}"

    p_flake = subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=120", str(plugin_dir)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_flake.returncode == 0 and p_flake.stdout.strip() == ""

    verify_plugin_zip(zip_out, expected_root="environmental_data_interpolator", max_bytes=25_000_000)
    with zipfile.ZipFile(zip_out, "r") as zf:
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(zf.read("environmental_data_interpolator/metadata.txt").decode("utf-8"))
        assert cp.get("general", "experimental") == "False"
        assert cp.get("general", "hasProcessingProvider") == "True"
        assert not cp.has_option("general", "supportsQt6")
        icon_bytes = zf.read(f"environmental_data_interpolator/{cp.get('general', 'icon').strip()}")
        qim = QImage()
        assert qim.loadFromData(icon_bytes) and qim.width() >= 32 and qim.height() >= 32

    fresh_plugins = tmp_path / "fresh_qgis_plugins"
    with zipfile.ZipFile(zip_out, "r") as zf:
        zf.extractall(fresh_plugins)

    fresh_env = build_isolated_subprocess_env(
        tmp_path,
        extra_pythonpath=[str(fresh_plugins), str(Path(__file__).resolve().parents[2])],
        include_workspace=False,
    )
    smoke_code = f"""
import inspect, sys
from pathlib import Path

# Ensure fresh_qgis_plugins precedes repo root on sys.path
fresh_root = Path({str(fresh_plugins)!r}).resolve()
sys.path.insert(0, str(fresh_root))

import environmental_data_interpolator as edi
loaded_from = Path(inspect.getfile(edi)).resolve()
assert loaded_from.is_relative_to(fresh_root), f"Loaded from {{loaded_from}} instead of {{fresh_root}}"

from e2e_tests.conftest import adapt_processing_params, ensure_qgis_app
from e2e_tests.helpers.qgis_iface_stub import StubQgisInterface
from qgis import processing
from qgis.core import QgsProcessing

ensure_qgis_app()
iface = StubQgisInterface()
plugin = edi.classFactory(iface)
plugin.initGui()

sample_dir = fresh_root / "environmental_data_interpolator" / "sample"
alg_id = "env_data_interpolator:reconstruct_trajectory"
out = processing.run(
    alg_id,
    adapt_processing_params(
        alg_id,
        {{
            "MEASURES_CSV": str(sample_dir / "user_measures_20260219_20260226_1.csv"),
            "POSITIONS_FILE": str(sample_dir / "user_positions_20260219_20260226_1.csv"),
            "OUTPUT_POINTS": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_ROUTES": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_UNCERTAINTY": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_CSV": str(Path({str(tmp_path / 's10_smoke.csv')!r})),
            "OUTPUT_HTML_REPORT": str(Path({str(tmp_path / 's10_smoke.html')!r})),
        }},
    ),
)
assert int(out["TOTAL_MEASURES"]) == 7147 and 1500 <= int(out["RESOLVED_COUNT"]) <= 2800
plugin.unload()
iface.teardown()
"""
    p_smoke = subprocess.run(
        [sys.executable, "-c", smoke_code],
        cwd=tmp_path,
        env=fresh_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p_smoke.returncode == 0, f"Fresh-install smoke failed:\n{p_smoke.stderr}\n{p_smoke.stdout}"
