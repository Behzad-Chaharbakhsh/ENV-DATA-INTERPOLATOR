"""Tier 2 QGIS Compatibility, Cartography, Basemap & Layout Edge Tests for F11..F14 (20 standalone tests)."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from e2e_tests.conftest import (
    ensure_qgis_app,
    find_basemap_preset,
    load_public_api,
    resolve_basemap_api,
    resolve_cartography_api,
    resolve_plugin_dir,
    resolve_print_layout_api,
)
from e2e_tests.helpers.artifact_verifiers import (
    verify_gpkg,
    verify_png,
    verify_svg,
    verify_vector_pdf,
)
from e2e_tests.helpers.synthetic_urban import build_synthetic_merge_result

pytestmark = pytest.mark.tier2


# ===========================================================================
# Feature F11 — Compatibility & Layer Liveness Edge Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f11_01_deleted_layer_before_apply_symbology_zero_runtime_error(qgis_project) -> None:
    ensure_qgis_app()
    from qgis.PyQt import sip

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=24)
    bundle = build_trajectory_layers(result, qgis_project)

    qgis_project.removeMapLayer(bundle.points_layer.id())
    qgis_project.removeMapLayer(bundle.surface_layer.id())
    assert sip.isdeleted(bundle.points_layer) is True
    assert sip.isdeleted(bundle.surface_layer) is True

    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")
    assert sip.isdeleted(bundle.routes_layer) is False
    assert bundle.routes_layer.renderer() is not None


@pytest.mark.tier2
def test_t2_f11_02_repeated_build_trajectory_layers_no_duplicate_root_clutter(
    qgis_project,
) -> None:
    build_trajectory_layers, _ = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=18)

    bundle = None
    for _ in range(3):
        bundle = build_trajectory_layers(result, qgis_project)

    assert bundle is not None
    assert len(qgis_project.mapLayers()) <= 7
    root = qgis_project.layerTreeRoot()
    ungrouped_layers = root.findLayers()
    grp = root.findGroup(bundle.group_name)
    assert grp is not None
    grp_layer_ids = {ln.layerId() for ln in grp.findLayers()}
    assert {ln.layerId() for ln in ungrouped_layers} == grp_layer_ids


@pytest.mark.tier2
def test_t2_f11_03_sample_data_inside_plugin_dir_redirects_default_export_dir(
    qgis_iface, sample_data_dir: Path
) -> None:
    from qgis.PyQt.QtWidgets import QLineEdit
    from e2e_tests.helpers.qgis_iface_stub import find_button_by_keywords, spin_event_loop_ms

    plugin_dir = resolve_plugin_dir()
    compat_mod = load_public_api("cartography.compat")
    for fn_name in ("resolve_safe_export_dir", "safe_export_dir", "get_safe_output_dir"):
        if hasattr(compat_mod, fn_name):
            safe_dir = Path(getattr(compat_mod, fn_name)(plugin_dir / "sample" / "x.csv")).resolve()
            assert not safe_dir.is_relative_to(plugin_dir)

    class_factory = load_public_api("", "classFactory")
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
            if not txt:
                continue
            p = Path(txt)
            # Input sample CSV paths may point to sample/, but any output/export directory must NOT
            obj_l = le.objectName().lower()
            is_export_field = ("export" in obj_l) or ("out" in obj_l) or p.is_dir()
            if "sample" not in p.parts and is_export_field:
                assert not p.resolve().is_relative_to(plugin_dir), (
                    f"Default export path {p} points inside plugin_dir {plugin_dir}!"
                )
    finally:
        plugin.unload()


@pytest.mark.tier2
def test_t2_f11_04_unknown_or_unexpected_field_type_graceful_string_fallback(
    qgis_project,
) -> None:
    ensure_qgis_app()
    from qgis.PyQt.QtCore import QVariant

    build_trajectory_layers, _ = resolve_cartography_api()
    result = build_synthetic_merge_result(
        n_records=12,
        custom_field_types={"custom_json_blob": "decimal128"},
    )
    bundle = build_trajectory_layers(result, qgis_project)
    idx = bundle.points_layer.fields().indexFromName("custom_json_blob")
    assert idx >= 0
    assert bundle.points_layer.fields().at(idx).type() == QVariant.String


@pytest.mark.tier2
def test_t2_f11_05_project_clear_during_active_bundle_and_dock_lifecycle(
    qgis_iface, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    class_factory = load_public_api("", "classFactory")

    result = build_synthetic_merge_result(n_records=18)
    plugin = class_factory(qgis_iface)
    plugin.initGui()
    try:
        plugin.show_dock()
        bundle1 = build_trajectory_layers(result, qgis_project)
        qgis_project.clear()
        apply_publication_symbology(bundle1, result, field_name="PM2.5 (ug/m3)")

        bundle2 = build_trajectory_layers(result, qgis_project)
        assert bundle2.points_layer.isValid() and bundle2.points_layer.featureCount() > 0
    finally:
        plugin.unload()


# ===========================================================================
# Feature F12 — Cartography & Symbology Boundary Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f12_01_hundred_colocated_dwell_points_deduplicated_25d_columns_no_zfighting(
    qgis_project,
) -> None:
    build_trajectory_layers, _ = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=101)
    for i, rec in enumerate(result.records):
        if i < 100:
            rec.regime = "dwell_hold"
            rec.longitude = 7.66500 + (i % 5) * 1e-6
            rec.latitude = 45.07000 + (i % 3) * 1e-6
        else:
            rec.regime = "dwell_hold"
            rec.longitude = 7.67650
            rec.latitude = 45.07000

    bundle = build_trajectory_layers(
        result,
        qgis_project,
        surface_mode="columns_25d",
        target_field="PM2.5 (ug/m3)",
        cell_size_m=40.0,
    )
    fc = bundle.surface_layer.featureCount()
    assert fc == 2, f"Expected 2 de-duplicated spatial cells (not 101 stacked polygons), got {fc}"
    geoms = [f.geometry() for f in bundle.surface_layer.getFeatures()]
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            inter_area = geoms[i].intersection(geoms[j]).area()
            assert inter_area < 1e-12


@pytest.mark.tier2
def test_t2_f12_02_constant_value_sensor_column_zero_span_classification_safety(
    qgis_project,
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsRenderContext

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=25, constant_value=15.0)
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")

    apply_publication_symbology(
        bundle, result, field_name="PM2.5 (ug/m3)", classification="Quantile", classes=7
    )
    renderer = bundle.points_layer.renderer()
    assert renderer is not None
    assert len(renderer.symbols(QgsRenderContext())) >= 1


@pytest.mark.tier2
def test_t2_f12_03_all_null_or_missing_target_field_graceful_renderer_fallback(
    qgis_project,
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    result = build_synthetic_merge_result(
        n_records=18, custom_field_types={"ALL_MASKED_AQI": "double"}
    )
    for rec in result.records:
        rec.values["ALL_MASKED_AQI"] = ""
        rec.numeric_values["ALL_MASKED_AQI"] = None

    bundle = build_trajectory_layers(result, qgis_project)
    apply_publication_symbology(bundle, result, field_name="NON_EXISTENT_POLLUTANT")
    assert bundle.points_layer.renderer() is not None

    apply_publication_symbology(bundle, result, field_name="ALL_MASKED_AQI")
    assert bundle.points_layer.renderer() is not None


@pytest.mark.tier2
def test_t2_f12_04_minimum_class_opacity_at_least_085_on_light_basemaps(qgis_project) -> None:
    ensure_qgis_app()
    from qgis.core import QgsRenderContext

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=35)
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(
        bundle, result, field_name="PM2.5 (ug/m3)", ramp_name="Viridis", classes=7
    )

    syms = bundle.points_layer.renderer().symbols(QgsRenderContext())
    assert len(syms) >= 7
    for sym in syms:
        assert sym.opacity() >= 0.85
        assert sym.color().alpha() >= 215
        sl0 = sym.symbolLayer(0)
        stroke_w = getattr(sl0, "strokeWidth", lambda: 0.3)()
        assert stroke_w > 0.0


@pytest.mark.tier2
def test_t2_f12_05_gpkg_embedded_default_style_auto_reloads_in_fresh_project(
    tmp_path: Path, qgis_project
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsSingleSymbolRenderer, QgsVectorLayer

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=30)
    gpkg_path = tmp_path / "styled.gpkg"

    bundle = build_trajectory_layers(
        result, qgis_project, gpkg_path=gpkg_path, target_field="PM2.5 (ug/m3)"
    )
    apply_publication_symbology(
        bundle, result, field_name="PM2.5 (ug/m3)", ramp_name="Viridis", classes=7
    )
    if "gpkg" in bundle.points_layer.source().lower():
        bundle.points_layer.saveStyleToDatabase("default", "", True, "")

    info = verify_gpkg(gpkg_path, expected_min_layers=5, require_embedded_styles=True)
    qgis_project.clear()

    pts_table = next(
        name for name in info["layers"] if "point" in name.lower() or "measure" in name.lower()
    )
    reloaded = QgsVectorLayer(f"{gpkg_path}|layername={pts_table}", "reloaded_pts", "ogr")
    assert reloaded.isValid()
    assert not isinstance(reloaded.renderer(), QgsSingleSymbolRenderer)


# ===========================================================================
# Feature F13 — Basemap Policy, Security & Offline Edge Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f13_01_zero_cartocdn_apikey_urls_zero_google_tos_urls_zero_r_tokens(
    qgis_project,
) -> None:
    presets, add_or_activate_basemap, _ = resolve_basemap_api()
    basemaps_mod = load_public_api("cartography.basemaps")
    mod_src = Path(basemaps_mod.__file__).read_text(encoding="utf-8")

    for forbidden in ("cartocdn.com", "mt1.google.com", "google.com/vt", "www.google.com"):
        assert forbidden not in mod_src.lower(), f"Forbidden URL '{forbidden}' in basemaps.py"

    for p in presets:
        lyr = add_or_activate_basemap(qgis_project, p)
        if lyr is not None:
            s = lyr.source()
            sl = s.lower()
            assert "cartocdn.com" not in sl
            assert "mt1.google.com" not in sl and "google.com/vt" not in sl
            assert "{r}" not in s and "%7br%7d" not in sl


@pytest.mark.tier2
def test_t2_f13_02_zero_zmax22_on_any_osm_or_esri_basemap_source(qgis_project) -> None:
    presets, add_or_activate_basemap, _ = resolve_basemap_api()
    for p in presets:
        lyr = add_or_activate_basemap(qgis_project, p)
        if lyr is not None:
            src = lyr.source()
            assert "zmax=22" not in src
            if "tile.openstreetmap.org" in src:
                assert "zmax=19" in src


@pytest.mark.tier2
def test_t2_f13_03_offline_clean_graticule_preset_requires_zero_web_tiles(qgis_project) -> None:
    presets, add_or_activate_basemap, get_basemap_attribution = resolve_basemap_api()
    offline_p = find_basemap_preset(presets, "Offline")
    add_or_activate_basemap(qgis_project, offline_p)

    for lyr in qgis_project.mapLayers().values():
        src_l = lyr.source().lower()
        assert "http://" not in src_l and "https://" not in src_l
    attr = get_basemap_attribution(offline_p)
    assert isinstance(attr, str) and len(attr.strip()) > 0


@pytest.mark.tier2
def test_t2_f13_04_idempotent_basemap_switching_replaces_without_duplicate_layers(
    qgis_project,
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsRasterLayer

    presets, add_or_activate_basemap, _ = resolve_basemap_api()
    pos_p = find_basemap_preset(presets, "Positron")
    dark_p = find_basemap_preset(presets, "Dark")

    add_or_activate_basemap(qgis_project, pos_p)
    add_or_activate_basemap(qgis_project, dark_p)
    add_or_activate_basemap(qgis_project, pos_p)

    rasters = [
        lyr for lyr in qgis_project.mapLayers().values() if isinstance(lyr, QgsRasterLayer)
    ]
    assert len(rasters) <= 1


@pytest.mark.tier2
def test_t2_f13_05_invalid_unknown_basemap_preset_name_clean_handling(qgis_project) -> None:
    _, add_or_activate_basemap, get_basemap_attribution = resolve_basemap_api()
    for bogus in ("NonExistent_Mars_Tiles_999", ""):
        try:
            res = add_or_activate_basemap(qgis_project, bogus)
            assert res is None
        except ValueError:
            pass
        try:
            attr = get_basemap_attribution(bogus)
            assert isinstance(attr, str)
        except ValueError:
            pass
    assert all(lyr.isValid() for lyr in qgis_project.mapLayers().values())


# ===========================================================================
# Feature F14 — QgsPrintLayout Geometric & Filesystem Boundary Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f14_01_zoom_to_extent_prevents_50pct_vertical_crop_on_tall_trajectory(
    tmp_path: Path, qgis_project
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsRectangle

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=11)
    for i, rec in enumerate(result.records):
        rec.regime = "transit_interpolated"
        rec.longitude = 7.6600
        rec.latitude = 45.0600 + i * 0.0020  # Tall 5:1 N-S aspect [45.060, 45.080]
    result.segments.clear()

    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    tall_rect = QgsRectangle(7.6580, 45.0600, 7.6620, 45.0800)
    svg_out = tmp_path / "tall.svg"
    export_publication_map(
        qgis_project,
        bundle,
        result,
        svg_out,
        fmt="svg",
        page_size="A4",
        orientation="landscape",
        extent=tall_rect,
    )
    info = verify_svg(svg_out, min_primitives=15)
    raw = info["raw_text"]
    # Verify both northern (>=45.075) and southern (<=45.065) ticks or full 11 markers rendered
    lat_ticks = [
        float(m.group(0))
        for m in re.finditer(r"\b45\.0[5678]\d*\b", raw)
    ]
    if len(lat_ticks) >= 2:
        assert max(lat_ticks) - min(lat_ticks) >= 0.014
    else:
        assert info["counts_by_tag"]["circle"] + info["counts_by_tag"]["path"] >= 11


@pytest.mark.tier2
def test_t2_f14_02_zero_sys_tmp_or_tempdir_banner_png_pollution_during_exports(
    tmp_path: Path, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=18)
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    sys_tmp = Path("/tmp")  # noqa: S108
    scratch_tmp = Path(tempfile.gettempdir())
    before_sys = set(sys_tmp.iterdir()) if sys_tmp.is_dir() else set()
    before_scratch = set(scratch_tmp.iterdir()) if scratch_tmp.is_dir() else set()

    export_publication_map(qgis_project, bundle, result, tmp_path / "m.pdf", fmt="pdf")
    export_publication_map(qgis_project, bundle, result, tmp_path / "m.svg", fmt="svg")
    export_publication_map(qgis_project, bundle, result, tmp_path / "m.png", fmt="png")

    after_sys = set(sys_tmp.iterdir()) if sys_tmp.is_dir() else set()
    after_scratch = set(scratch_tmp.iterdir()) if scratch_tmp.is_dir() else set()
    assert {p for p in (after_sys - before_sys) if p.name != "oauth2-cache"} == set()
    leaked_banners = [
        p.name
        for p in (after_scratch - before_scratch)
        if "bch" in p.name.lower() or "banner" in p.name.lower()
    ]
    assert leaked_banners == []


@pytest.mark.tier2
def test_t2_f14_03_single_point_degenerate_zero_area_extent_safe_padding(
    tmp_path: Path, qgis_project
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsRectangle

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=6)
    for rec in result.records:
        rec.longitude = 7.6650
        rec.latitude = 45.0700
    result.segments.clear()

    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    degen_rect = QgsRectangle(7.6650, 45.0700, 7.6650, 45.0700)
    pdf_out = tmp_path / "single_pt.pdf"
    export_publication_map(
        qgis_project, bundle, result, pdf_out, fmt="pdf", extent=degen_rect
    )
    verify_vector_pdf(pdf_out, min_size_bytes=1500, full_page_px=(3507, 2480))


@pytest.mark.tier2
def test_t2_f14_04_long_pollutant_name_and_ten_class_legend_untruncated(
    tmp_path: Path, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    long_field = "Ultrafine Black Carbon Equivalent (ng/m3)"
    result = build_synthetic_merge_result(
        n_records=40, custom_field_types={long_field: "double"}
    )
    for i, rec in enumerate(result.records):
        v = 50.0 + i * 25.0
        rec.values[long_field] = f"{v:.1f}"
        rec.numeric_values[long_field] = v

    bundle = build_trajectory_layers(result, qgis_project, target_field=long_field)
    apply_publication_symbology(bundle, result, field_name=long_field, classes=10)

    svg_out = tmp_path / "long_legend.svg"
    export_publication_map(
        qgis_project, bundle, result, svg_out, fmt="svg", field_name=long_field
    )
    info = verify_svg(svg_out, min_primitives=20)
    raw = info["raw_text"]
    assert "\u25a0" not in raw
    if info["counts_by_tag"].get("text", 0) > 0:
        assert "Ultrafine Black Carbon Equivalent" in raw
    else:
        long_subpaths = sum(d.count("M") for d in info["path_d_list"])
        assert long_subpaths >= 50
        apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)", classes=2)
        ctrl_svg = tmp_path / "short_legend_ctrl.svg"
        export_publication_map(
            qgis_project,
            bundle,
            result,
            ctrl_svg,
            fmt="svg",
            field_name="PM2.5 (ug/m3)",
            title="A",
            subtitle="B",
            attribution="C",
        )
        ctrl_info = verify_svg(ctrl_svg, min_primitives=10)
        ctrl_subpaths = sum(d.count("M") for d in ctrl_info["path_d_list"])
        assert long_subpaths > ctrl_subpaths
        assert raw != ctrl_info["raw_text"]


@pytest.mark.tier2
def test_t2_f14_05_custom_sub_extent_qgsrectangle_export_isolation(
    tmp_path: Path, qgis_project
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsRectangle

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=40)
    for i, rec in enumerate(result.records):
        rec.longitude = 7.6000 + i * 0.0030
        rec.latitude = 45.0600 + (i % 5) * 0.0040

    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    full_png = tmp_path / "full.png"
    zoom_png = tmp_path / "zoom.png"
    export_publication_map(qgis_project, bundle, result, full_png, fmt="png", extent=None, dpi=300)
    export_publication_map(
        qgis_project,
        bundle,
        result,
        zoom_png,
        fmt="png",
        extent=QgsRectangle(7.6580, 45.0680, 7.6640, 45.0720),
        dpi=300,
    )

    verify_png(full_png, expected_width=3507, expected_height=2480, px_tolerance=3)
    verify_png(zoom_png, expected_width=3507, expected_height=2480, px_tolerance=3)

    arr_full = np.asarray(Image.open(full_png).convert("RGB"), dtype=np.float32)
    arr_zoom = np.asarray(Image.open(zoom_png).convert("RGB"), dtype=np.float32)
    assert float(np.mean(np.abs(arr_full - arr_zoom))) > 0.25
