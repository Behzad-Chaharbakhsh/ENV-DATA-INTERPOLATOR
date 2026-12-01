"""Tier 1 Happy-Path Opaque-Box E2E Tests for Features F11..F14 (20 standalone tests)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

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
    audit_python_tree_bandit_74_and_qt_hygiene,
    verify_png,
    verify_svg,
    verify_vector_pdf,
)
from e2e_tests.helpers.synthetic_urban import (
    build_collinear_walk,
    build_synthetic_cv_report,
    build_synthetic_merge_result,
    write_kml_points,
)

pytestmark = pytest.mark.tier1


def _snapshot_non_pycache(root_dir: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for p in root_dir.rglob("*"):
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if p.is_file():
            st = p.stat()
            snap[str(p.relative_to(root_dir))] = (int(st.st_size), int(st.st_mtime_ns))
    return snap


# ===========================================================================
# Feature F11 — Cross-Version QGIS 3.28–4.x Compatibility & Liveness (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f11_01_qgs_field_all_five_types_on_qgis_334(qgis_project) -> None:
    ensure_qgis_app()
    from qgis.PyQt.QtCore import QVariant
    from qgis.core import Qgis

    load_public_api("cartography.compat")
    build_trajectory_layers, _ = resolve_cartography_api()

    result = build_synthetic_merge_result(
        n_records=18,
        custom_field_types={
            "sensor_label": "string",
            "aqi_idx": "int",
            "epoch_ms": "longlong",
            "pm25_ugm3": "double",
            "is_calibrated": "bool",
        },
    )
    assert Qgis.QGIS_VERSION_INT >= 32800
    bundle = build_trajectory_layers(result, qgis_project)
    fields = bundle.points_layer.fields()
    expected_qvariant = {
        "sensor_label": QVariant.String,
        "aqi_idx": QVariant.Int,
        "epoch_ms": QVariant.LongLong,
        "pm25_ugm3": QVariant.Double,
        "is_calibrated": QVariant.Bool,
    }
    for fname, qtype in expected_qvariant.items():
        idx = fields.indexFromName(fname)
        assert idx >= 0, f"Field '{fname}' missing from points_layer"
        assert fields.at(idx).type() == qtype


@pytest.mark.tier1
def test_t1_f11_02_sip_isdeleted_layer_liveness_guard(qgis_project) -> None:
    ensure_qgis_app()
    from qgis.PyQt import sip

    compat_mod = load_public_api("cartography.compat")
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()

    result = build_synthetic_merge_result(n_records=18)
    bundle = build_trajectory_layers(result, qgis_project)
    qgis_project.removeMapLayer(bundle.routes_layer.id())

    assert sip.isdeleted(bundle.routes_layer) is True
    assert sip.isdeleted(bundle.points_layer) is False

    for helper_name in ("is_layer_alive", "is_valid_layer", "layer_is_alive"):
        if hasattr(compat_mod, helper_name):
            fn = getattr(compat_mod, helper_name)
            assert fn(bundle.routes_layer) is False
            assert fn(bundle.points_layer) is True

    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")
    assert bundle.points_layer.renderer() is not None


@pytest.mark.tier1
def test_t1_f11_03_qtgui_qaction_import_and_plugin_action_types(qgis_iface) -> None:
    ensure_qgis_app()
    from qgis.PyQt.QtGui import QAction

    class_factory = load_public_api("", "classFactory")
    plugin = class_factory(qgis_iface)
    plugin.initGui()
    try:
        assert len(qgis_iface.vector_menu_actions) >= 1
        assert len(qgis_iface.toolbar_actions) >= 1
        for _, act in qgis_iface.vector_menu_actions:
            assert isinstance(act, QAction)
        for act in qgis_iface.toolbar_actions:
            assert isinstance(act, QAction)
    finally:
        plugin.unload()

    issues = audit_python_tree_bandit_74_and_qt_hygiene(resolve_plugin_dir())
    qt_action_issues = [v for v in issues if "V14" in v or "QGS103" in v]
    assert qt_action_issues == []


@pytest.mark.tier1
def test_t1_f11_04_scoped_qt_enums_compatibility_across_package() -> None:
    ensure_qgis_app()
    from qgis.PyQt.QtCore import Qt
    from qgis.PyQt.QtGui import QPainter

    load_public_api("cartography.compat")
    assert Qt.AlignmentFlag.AlignCenter is not None
    assert Qt.DockWidgetArea.RightDockWidgetArea is not None
    assert QPainter.RenderHint.Antialiasing is not None

    issues = audit_python_tree_bandit_74_and_qt_hygiene(resolve_plugin_dir())
    enum_issues = [v for v in issues if "QT6_ENUM" in v or "QT6_COMPAT" in v]
    assert enum_issues == [], f"Legacy unscoped Qt5-only usages found: {enum_issues}"


@pytest.mark.tier1
def test_t1_f11_05_zero_runtime_writes_inside_plugin_directory(
    tmp_path: Path, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()
    result = build_synthetic_merge_result(n_records=24)
    plugin_dir = resolve_plugin_dir()

    before_snap = _snapshot_non_pycache(plugin_dir)
    bundle = build_trajectory_layers(result, qgis_project, gpkg_path=tmp_path / "out.gpkg")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")
    export_publication_map(
        qgis_project,
        bundle,
        result,
        tmp_path / "map.pdf",
        fmt="pdf",
        field_name="PM2.5 (ug/m3)",
    )
    after_snap = _snapshot_non_pycache(plugin_dir)
    assert before_snap == after_snap


# ===========================================================================
# Feature F12 — Coordinated 6-Layer Publication Cartography (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f12_01_six_layer_tree_group_hierarchy_and_bundle_contracts(
    tmp_path: Path, qgis_project
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsWkbTypes

    build_trajectory_layers, _ = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=30)
    camp = build_collinear_walk(duration_s=120, fix_step_s=30, measure_step_s=30)
    sample_kml = write_kml_points(tmp_path / "ref.kml", camp.sparse_fixes)

    bundle = build_trajectory_layers(
        result,
        qgis_project,
        gpkg_path=tmp_path / "bundle.gpkg",
        kml_path=sample_kml,
        surface_mode="hex_grid",
        target_field="PM2.5 (ug/m3)",
    )
    assert isinstance(bundle.group_name, str) and len(bundle.group_name) > 0
    grp = qgis_project.layerTreeRoot().findGroup(bundle.group_name)
    assert grp is not None

    expected_layers = [
        (bundle.anchors_layer, QgsWkbTypes.GeometryType.PointGeometry),
        (bundle.points_layer, QgsWkbTypes.GeometryType.PointGeometry),
        (bundle.routes_layer, QgsWkbTypes.GeometryType.LineGeometry),
        (bundle.uncertainty_layer, QgsWkbTypes.GeometryType.PolygonGeometry),
        (bundle.surface_layer, QgsWkbTypes.GeometryType.PolygonGeometry),
    ]
    for lyr, exp_geom in expected_layers:
        assert lyr is not None and lyr.isValid()
        assert lyr.featureCount() > 0
        assert lyr.geometryType() == exp_geom
        assert grp.findLayer(lyr.id()) is not None

    assert bundle.kml_layer is not None and bundle.kml_layer.isValid()
    assert bundle.kml_layer.featureCount() == 5
    assert grp.findLayer(bundle.kml_layer.id()) is not None


@pytest.mark.tier1
def test_t1_f12_02_genuine_qgsstyle_perceptual_color_ramps_low_to_high(qgis_project) -> None:
    ensure_qgis_app()
    from qgis.core import QgsGraduatedSymbolRenderer, QgsRenderContext

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=42)
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")

    for ramp in ("Viridis", "Inferno", "Turbo"):
        apply_publication_symbology(
            bundle,
            result,
            field_name="PM2.5 (ug/m3)",
            ramp_name=ramp,
            classification="Quantile",
            classes=7,
            use_who_bands=False,
        )
        renderer = bundle.points_layer.renderer()
        assert renderer is not None
        if isinstance(renderer, QgsGraduatedSymbolRenderer):
            ranges = renderer.ranges()
            assert len(ranges) == 7
            c0 = ranges[0].symbol().color()
            c_last = ranges[-1].symbol().color()
        else:
            syms = renderer.symbols(QgsRenderContext())
            assert len(syms) >= 7
            c0 = syms[0].color()
            c_last = syms[-1].color()

        if ramp in ("Viridis", "Inferno"):
            lum0 = 0.2126 * c0.red() + 0.7152 * c0.green() + 0.0722 * c0.blue()
            lum_last = 0.2126 * c_last.red() + 0.7152 * c_last.green() + 0.0722 * c_last.blue()
            assert lum0 < lum_last, (
                f"Ramp {ramp} is inverted (class 0 lum {lum0:.1f} >= top lum {lum_last:.1f})"
            )


@pytest.mark.tier1
def test_t1_f12_03_who_2021_and_eu_aqi_semantic_bands_symbology(qgis_project) -> None:
    ensure_qgis_app()
    from qgis.core import QgsGraduatedSymbolRenderer, QgsRenderContext

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=42)
    who_samples = [2.0, 8.0, 12.0, 20.0, 30.0, 55.0, 90.0]
    for i, r in enumerate(result.records):
        v = who_samples[i % len(who_samples)]
        r.values["PM2.5 (ug/m3)"] = f"{v:.1f}"
        r.numeric_values["PM2.5 (ug/m3)"] = v

    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(
        bundle, result, field_name="PM2.5 (ug/m3)", use_who_bands=True
    )
    renderer = bundle.points_layer.renderer()
    assert renderer is not None

    if isinstance(renderer, QgsGraduatedSymbolRenderer):
        ranges = renderer.ranges()
        assert len(ranges) >= 4
        bounds = [round(rg.upperValue(), 2) for rg in ranges[:-1]]
        assert bounds == sorted(bounds)
        assert any(b in (5.0, 10.0, 15.0, 25.0) for b in bounds)
        rgb_set = {
            (rg.symbol().color().red(), rg.symbol().color().green(), rg.symbol().color().blue())
            for rg in ranges
        }
        assert len(rgb_set) >= 4
    else:
        syms = renderer.symbols(QgsRenderContext())
        assert len(syms) >= 4


@pytest.mark.tier1
def test_t1_f12_04_directional_arrows_and_method_dash_styling_on_routes(qgis_project) -> None:
    ensure_qgis_app()
    from qgis.core import (
        QgsArrowSymbolLayer,
        QgsMarkerLineSymbolLayer,
        QgsRenderContext,
        QgsSingleSymbolRenderer,
    )

    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=36)
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    renderer = bundle.routes_layer.renderer()
    assert renderer is not None
    syms = renderer.symbols(QgsRenderContext())
    assert len(syms) >= 1

    has_directional_layer = False
    total_sym_layers = 0
    for sym in syms:
        for i in range(sym.symbolLayerCount()):
            total_sym_layers += 1
            sl = sym.symbolLayer(i)
            if isinstance(sl, (QgsArrowSymbolLayer, QgsMarkerLineSymbolLayer)):
                has_directional_layer = True
    assert has_directional_layer, "Expected QgsArrowSymbolLayer or QgsMarkerLineSymbolLayer on routes"
    assert not (isinstance(renderer, QgsSingleSymbolRenderer) and total_sym_layers == 1)


@pytest.mark.tier1
def test_t1_f12_05_exposure_surface_modes_hex_corridor_and_columns_25d(qgis_project) -> None:
    ensure_qgis_app()
    from qgis.core import Qgs25DRenderer, QgsWkbTypes

    build_trajectory_layers, _ = resolve_cartography_api()
    result = build_synthetic_merge_result(n_records=30)

    b_hex = build_trajectory_layers(
        result, qgis_project, surface_mode="hex_grid", target_field="PM2.5 (ug/m3)", cell_size_m=40.0
    )
    assert b_hex.surface_layer.isValid() and b_hex.surface_layer.featureCount() > 0
    assert b_hex.surface_layer.geometryType() == QgsWkbTypes.GeometryType.PolygonGeometry
    f_hex = next(b_hex.surface_layer.getFeatures())
    ring = f_hex.geometry().asPolygon() or f_hex.geometry().asMultiPolygon()[0]
    assert len(ring[0]) >= 7

    b_cor = build_trajectory_layers(
        result, qgis_project, surface_mode="corridor", target_field="PM2.5 (ug/m3)", cell_size_m=40.0
    )
    assert b_cor.surface_layer.isValid() and b_cor.surface_layer.featureCount() > 0
    assert b_cor.surface_layer.geometryType() == QgsWkbTypes.GeometryType.PolygonGeometry

    b_25d = build_trajectory_layers(
        result, qgis_project, surface_mode="columns_25d", target_field="PM2.5 (ug/m3)", cell_size_m=40.0
    )
    assert b_25d.surface_layer.isValid() and b_25d.surface_layer.featureCount() > 0
    r25 = b_25d.surface_layer.renderer()
    assert r25 is not None
    assert isinstance(r25, Qgs25DRenderer) or "25d" in r25.type().lower() or "2.5d" in r25.dump().lower()


# ===========================================================================
# Feature F13 — Policy-Compliant High-DPI Basemap Manager (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f13_01_eight_verified_basemap_presets_catalog() -> None:
    presets, _, _ = resolve_basemap_api()
    assert isinstance(presets, list)
    assert len(presets) >= 8
    joined = " | ".join(p.lower() for p in presets)
    for kw in ("positron", "dark", "esri", "openstreetmap", "opentopomap", "offline"):
        assert kw in joined or ("osm" in joined and kw == "openstreetmap"), (
            f"Missing semantic basemap category '{kw}' in {presets}"
        )


@pytest.mark.tier1
def test_t1_f13_02_positron_light_osm_zmax19_and_raster_pipe_filters(qgis_project) -> None:
    presets, add_or_activate_basemap, _ = resolve_basemap_api()
    pos_name = find_basemap_preset(presets, "Positron")
    lyr = add_or_activate_basemap(qgis_project, pos_name)

    assert lyr is not None and lyr.isValid()
    src = lyr.source()
    assert "tile.openstreetmap.org" in src
    assert "zmax=19" in src
    hs = lyr.pipe().hueSaturationFilter()
    bc = lyr.pipe().brightnessFilter()
    assert hs is not None and bc is not None
    assert hs.saturation() < 0 or hs.grayscaleMode() != 0
    assert bc.brightness() > 0


@pytest.mark.tier1
def test_t1_f13_03_dark_matter_osm_zmax19_and_raster_pipe_filters(qgis_project) -> None:
    presets, add_or_activate_basemap, _ = resolve_basemap_api()
    dark_name = find_basemap_preset(presets, "Dark", "Matter")
    lyr = add_or_activate_basemap(qgis_project, dark_name)

    assert lyr is not None and lyr.isValid()
    src = lyr.source()
    assert "tile.openstreetmap.org" in src
    assert "zmax=19" in src
    hs = lyr.pipe().hueSaturationFilter()
    bc = lyr.pipe().brightnessFilter()
    assert hs is not None and bc is not None
    assert (
        bc.brightness() < 0
        or getattr(hs, "invertColors", lambda: False)()
        or hs.colorizeOn()
    )


@pytest.mark.tier1
def test_t1_f13_04_accurate_per_provider_zmax_caps_16_17_19(qgis_project) -> None:
    presets, add_or_activate_basemap, _ = resolve_basemap_api()

    esri_gray = find_basemap_preset(presets, "Esri", "Gray")
    opentopo = find_basemap_preset(presets, "OpenTopo")
    osm_std = [
        p
        for p in presets
        if ("osm" in p.lower() or "openstreetmap" in p.lower())
        and "positron" not in p.lower()
        and "dark" not in p.lower()
    ][0]
    esri_high = next(
        (p for p in presets if "esri" in p.lower() and "gray" not in p.lower()),
        None,
    )
    assert esri_high is not None, f"No non-Gray Esri preset (Topo/Imagery) found in {presets}"

    def _zmax(preset_label: str) -> int:
        lyr = add_or_activate_basemap(qgis_project, preset_label)
        assert lyr is not None
        m = re.search(r"zmax=(\d+)", lyr.source())
        assert m is not None, f"Missing zmax= in {lyr.source()}"
        return int(m.group(1))

    assert _zmax(esri_gray) == 16
    assert _zmax(opentopo) == 17
    assert _zmax(osm_std) == 19
    assert _zmax(esri_high) == 19


@pytest.mark.tier1
def test_t1_f13_05_odbl_and_esri_attribution_strings_and_layer_metadata(qgis_project) -> None:
    presets, add_or_activate_basemap, get_basemap_attribution = resolve_basemap_api()
    for p in presets:
        attr = get_basemap_attribution(p)
        assert isinstance(attr, str) and len(attr.strip()) >= 10
        if "esri" in p.lower():
            assert "esri" in attr.lower()
        elif "offline" not in p.lower():
            assert "openstreetmap" in attr.lower()

        lyr = add_or_activate_basemap(qgis_project, p)
        if lyr is not None and "http" in lyr.source():
            srv_props = lyr.serverProperties()
            srv_attr = (
                (srv_props.attribution() if hasattr(srv_props, "attribution") else "")
                or lyr.attribution()
                or " ".join(lyr.metadata().rights())
            )
            assert len(str(srv_attr).strip()) > 0


# ===========================================================================
# Feature F14 — Publication-Grade Vector QgsPrintLayout Composer (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f14_01_vector_pdf_export_unrasterized_streams_and_fonts(
    tmp_path: Path, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=30)
    cv_report = build_synthetic_cv_report()
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    pdf_out = tmp_path / "map.pdf"
    ret = export_publication_map(
        qgis_project,
        bundle,
        result,
        pdf_out,
        fmt="pdf",
        field_name="PM2.5 (ug/m3)",
        title="Turin Campaign",
        subtitle="PM2.5 Reconstruction",
        dpi=300,
        cv_report=cv_report,
        attribution="© OpenStreetMap contributors (ODbL)",
    )
    assert Path(ret) == pdf_out
    verify_vector_pdf(pdf_out, min_size_bytes=2000, full_page_px=(3507, 2480))


@pytest.mark.tier1
def test_t1_f14_02_vector_svg_map_export_valid_xml_and_primitives(
    tmp_path: Path, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=24)
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    svg_out = tmp_path / "map.svg"
    export_publication_map(
        qgis_project,
        bundle,
        result,
        svg_out,
        fmt="svg",
        field_name="PM2.5 (ug/m3)",
        title="Turin SVG Map",
    )
    verify_svg(svg_out, min_primitives=15)


@pytest.mark.tier1
def test_t1_f14_03_png_300dpi_exact_pixel_dimensions_and_rgb_variance(
    tmp_path: Path, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=24)
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    png_out = tmp_path / "map.png"
    export_publication_map(
        qgis_project,
        bundle,
        result,
        png_out,
        fmt="png",
        page_size="A4",
        orientation="landscape",
        dpi=300,
    )
    verify_png(png_out, expected_width=3507, expected_height=2480, px_tolerance=3, min_rgb_std=4.0)


@pytest.mark.tier1
def test_t1_f14_04_a4_and_a3_landscape_and_portrait_page_sizing(
    tmp_path: Path, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=18)
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    specs = [
        ("A4", "landscape", 3507, 2480),
        ("A4", "portrait", 2480, 3507),
        ("A3", "landscape", 4960, 3507),
        ("A3", "portrait", 3507, 4960),
    ]
    for psize, orient, exp_w, exp_h in specs:
        out_p = tmp_path / f"map_{psize}_{orient}.png"
        export_publication_map(
            qgis_project,
            bundle,
            result,
            out_p,
            fmt="png",
            page_size=psize,
            orientation=orient,
            dpi=300,
        )
        verify_png(out_p, expected_width=exp_w, expected_height=exp_h, px_tolerance=3)


@pytest.mark.tier1
def test_t1_f14_05_complete_cartographic_elements_legend_stats_attribution_sparkline(
    tmp_path: Path, qgis_project
) -> None:
    build_trajectory_layers, apply_publication_symbology = resolve_cartography_api()
    export_publication_map = resolve_print_layout_api()

    result = build_synthetic_merge_result(n_records=30)
    cv_report = build_synthetic_cv_report()
    bundle = build_trajectory_layers(result, qgis_project, target_field="PM2.5 (ug/m3)")
    apply_publication_symbology(bundle, result, field_name="PM2.5 (ug/m3)")

    sparkline_svg = tmp_path / "sparkline.svg"
    sparkline_svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="50">'
        '<polyline points="0,40 50,20 100,30 150,10 200,25" fill="none" stroke="#1f77b4"/>'
        "</svg>",
        encoding="utf-8",
    )

    svg_out = tmp_path / "full_elements.svg"
    export_publication_map(
        qgis_project,
        bundle,
        result,
        svg_out,
        fmt="svg",
        field_name="PM2.5 (ug/m3)",
        title="Urban AQ Study",
        subtitle="Run 01",
        cv_report=cv_report,
        attribution="© OpenStreetMap contributors",
        sparkline_svg_path=sparkline_svg,
    )
    info = verify_svg(svg_out, min_primitives=20)
    raw = info["raw_text"]
    if info["counts_by_tag"].get("text", 0) > 0:
        assert "Urban AQ Study" in raw
        assert "Run 01" in raw
        assert "OpenStreetMap" in raw
        assert ("11.4" in raw) or ("7.8" in raw) or ("RMSE" in raw) or ("30" in raw)
        assert re.search(r"\b(m|km)\b", raw) is not None
    else:
        full_subpaths = sum(d.count("M") for d in info["path_d_list"])
        assert full_subpaths >= 50
        ctrl_svg = tmp_path / "minimal_elements_ctrl.svg"
        export_publication_map(
            qgis_project,
            bundle,
            result,
            ctrl_svg,
            fmt="svg",
            field_name="PM2.5 (ug/m3)",
            title="A",
            subtitle="B",
            cv_report=None,
            attribution="C",
            sparkline_svg_path=None,
        )
        ctrl_info = verify_svg(ctrl_svg, min_primitives=10)
        ctrl_subpaths = sum(d.count("M") for d in ctrl_info["path_d_list"])
        assert full_subpaths > ctrl_subpaths
        assert raw != ctrl_info["raw_text"]
