"""Tier 1 Happy-Path Opaque-Box E2E Tests for Features F15..F18 (20 standalone tests)."""

from __future__ import annotations

import configparser
import inspect
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from e2e_tests.conftest import (
    WORKSPACE_ROOT,
    adapt_processing_params,
    ensure_processing_provider_registered,
    ensure_qgis_app,
    load_public_api,
    resolve_charts_api,
    resolve_cli_script,
    resolve_html_report_api,
)
from e2e_tests.helpers.artifact_verifiers import (
    audit_python_tree_bandit_74_and_qt_hygiene,
    build_isolated_subprocess_env,
    verify_gpkg,
    verify_html_report,
    verify_plugin_zip,
    verify_png,
    verify_svg,
    verify_vector_pdf,
)
from e2e_tests.helpers.synthetic_urban import (
    build_collinear_walk,
    build_curved_arterial,
    build_synthetic_cv_report,
    build_synthetic_merge_result,
    build_urban_grid_layer,
    inject_ping_pong_spikes,
    write_plume_measures_csv,
    write_plume_positions_csv,
)

pytestmark = pytest.mark.tier1


# ===========================================================================
# Feature F15 — Multi-Diagnostic Scientific Charts & HTML5 Report (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f15_01_all_six_chart_kinds_render_valid_graphics(tmp_path: Path) -> None:
    chart_kinds, _, export_chart, _ = resolve_charts_api()
    required_kinds = {
        "timeseries",
        "uncertainty_gaps",
        "kinematics",
        "regime_distribution",
        "cv_benchmark",
        "multi_pollutant",
    }
    assert required_kinds.issubset(set(chart_kinds))

    result = build_synthetic_merge_result(n_records=36)
    cv_report = build_synthetic_cv_report()
    svg_texts = set()
    for kind in sorted(required_kinds):
        out_svg = tmp_path / f"chart_{kind}.svg"
        ret = export_chart(
            result,
            out_svg,
            kind=kind,
            field_name="PM2.5 (ug/m3)",
            cv_report=cv_report,
            fmt="svg",
        )
        assert Path(ret) == out_svg
        info = verify_svg(out_svg, min_primitives=5)
        svg_texts.add(info["raw_text"])
    assert len(svg_texts) == 6


@pytest.mark.tier1
def test_t1_f15_02_all_six_chart_themes_including_journal_publication(tmp_path: Path) -> None:
    _, chart_themes, export_chart, _ = resolve_charts_api()
    required_themes = [
        "Particle Night",
        "Scientific",
        "Minimal Light",
        "Ember Glow",
        "Monochrome Wire",
        "Journal Publication",
    ]
    for th in required_themes:
        assert th in chart_themes

    result = build_synthetic_merge_result(n_records=30)
    lum_by_theme: dict[str, float] = {}
    for th in required_themes:
        slug = th.lower().replace(" ", "_")
        out_png = tmp_path / f"theme_{slug}.png"
        export_chart(
            result,
            out_png,
            kind="timeseries",
            field_name="PM2.5 (ug/m3)",
            theme=th,
            fmt="png",
            dpi=150,
        )
        info = verify_png(out_png, min_rgb_std=2.0)
        lum_by_theme[th] = info["mean_luminance"]

    assert lum_by_theme["Particle Night"] < 110.0
    assert lum_by_theme["Journal Publication"] > 170.0


@pytest.mark.tier1
def test_t1_f15_03_chart_single_exports_png_svg_and_vector_pdf(tmp_path: Path) -> None:
    _, _, export_chart, _ = resolve_charts_api()
    result = build_synthetic_merge_result(n_records=30)

    png_p = tmp_path / "single.png"
    svg_p = tmp_path / "single.svg"
    pdf_p = tmp_path / "single.pdf"

    export_chart(result, png_p, kind="timeseries", field_name="PM2.5 (ug/m3)", fmt="png", dpi=300)
    export_chart(result, svg_p, kind="timeseries", field_name="PM2.5 (ug/m3)", fmt="svg")
    export_chart(result, pdf_p, kind="timeseries", field_name="PM2.5 (ug/m3)", fmt="pdf")

    verify_png(png_p, min_rgb_std=2.0)
    verify_svg(svg_p, min_primitives=5)
    verify_vector_pdf(pdf_p, min_size_bytes=800, full_page_px=None)


@pytest.mark.tier1
def test_t1_f15_04_export_all_charts_zip_returns_positive_int_and_valid_archive(
    tmp_path: Path,
) -> None:
    _, _, _, export_all_charts_zip = resolve_charts_api()
    result = build_synthetic_merge_result(n_records=30)
    cv_report = build_synthetic_cv_report()

    zip_p = tmp_path / "all_charts.zip"
    count = export_all_charts_zip(
        result, zip_p, theme="Scientific", cv_report=cv_report
    )
    assert type(count) is int and count >= 3
    assert zip_p.is_file()
    with zipfile.ZipFile(zip_p, "r") as zf:
        assert zf.testzip() is None
        non_dir = [i for i in zf.infolist() if not i.is_dir()]
        assert len(non_dir) >= count
        assert all(i.file_size > 500 for i in non_dir)


@pytest.mark.tier1
def test_t1_f15_05_standalone_offline_html5_report_with_inline_svgs(tmp_path: Path) -> None:
    generate_html_report = resolve_html_report_api()
    result = build_synthetic_merge_result(n_records=36)
    cv_report = build_synthetic_cv_report()

    html_p = tmp_path / "report.html"
    ret = generate_html_report(
        result, html_p, cv_report=cv_report, theme="Journal Publication"
    )
    assert Path(ret) == html_p
    info = verify_html_report(html_p, min_inline_svgs=2)
    txt = info["text"]
    assert "36" in txt
    assert ("7.8" in txt) or ("11.4" in txt) or ("turn_damped_pchip" in txt)


# ===========================================================================
# Feature F16 — Native QGIS Processing Toolbox Provider (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f16_01_provider_registration_and_three_algorithms_discovery() -> None:
    provider = ensure_processing_provider_registered()
    assert provider.id() == "env_data_interpolator"
    alg_ids = {a.id() for a in provider.algorithms()}
    expected = {
        "env_data_interpolator:reconstruct_trajectory",
        "env_data_interpolator:cross_validate_trajectory",
        "env_data_interpolator:export_publication_outputs",
    }
    assert expected.issubset(alg_ids)
    for alg in provider.algorithms():
        if alg.id() in expected:
            assert len(alg.displayName().strip()) > 0
            help_txt = (alg.shortHelpString() or "") + (alg.helpString() or "")
            assert len(help_txt.strip()) > 0


@pytest.mark.tier1
def test_t1_f16_02_processing_reconstruct_trajectory_headless_execution(tmp_path: Path) -> None:
    ensure_processing_provider_registered()
    from qgis import processing

    camp = build_collinear_walk(duration_s=390, speed_mps=1.5, fix_step_s=35, measure_step_s=10)
    spiky = inject_ping_pong_spikes(camp.sparse_fixes, [(4, 0.0, 185.0)])
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", spiky)
    road_layer = build_urban_grid_layer(n_blocks_x=5, n_blocks_y=2, block_size_m=150.0)

    out_pts = tmp_path / "pts.geojson"
    out_rts = tmp_path / "rts.geojson"
    out_unc = tmp_path / "unc.geojson"
    out_csv = tmp_path / "merged.csv"
    out_html = tmp_path / "report.html"

    alg_id = "env_data_interpolator:reconstruct_trajectory"
    raw_params = {
        "MEASURES_CSV": str(m_csv),
        "POSITIONS_FILE": str(p_csv),
        "ROAD_NETWORK": road_layer,
        "INTERPOLATION_METHOD": "offline_hmm_network",
        "ENABLE_SPIKE_FILTER": True,
        "MASK_SENTINEL_ZEROS": True,
        "OUTPUT_POINTS": str(out_pts),
        "OUTPUT_ROUTES": str(out_rts),
        "OUTPUT_UNCERTAINTY": str(out_unc),
        "OUTPUT_CSV": str(out_csv),
        "OUTPUT_HTML_REPORT": str(out_html),
    }
    out = processing.run(alg_id, adapt_processing_params(alg_id, raw_params))

    for p in (out_pts, out_rts, out_unc, out_csv, out_html):
        assert p.is_file() and p.stat().st_size > 0
    assert int(out["TOTAL_MEASURES"]) == 40
    assert int(out["RESOLVED_COUNT"]) > 0
    assert int(out["INTERPOLATED_COUNT"]) > 0
    assert int(out["OUTLIERS_FILTERED"]) >= 1


@pytest.mark.tier1
def test_t1_f16_03_processing_cross_validate_trajectory_json_chart_and_metrics(
    tmp_path: Path,
) -> None:
    ensure_processing_provider_registered()
    from qgis import processing

    camp = build_curved_arterial(duration_s=240, fix_step_s=10, measure_step_s=10)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    out_json = tmp_path / "cv.json"
    out_chart = tmp_path / "cv_chart.svg"

    alg_id = "env_data_interpolator:cross_validate_trajectory"
    raw_params = {
        "POSITIONS_FILE": str(p_csv),
        "ENABLE_SPIKE_FILTER": True,
        "OUTPUT_JSON": str(out_json),
        "OUTPUT_CHART": str(out_chart),
    }
    out = processing.run(alg_id, adapt_processing_params(alg_id, raw_params))

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert "metrics" in parsed
    verify_svg(out_chart, min_primitives=4)
    assert isinstance(out["BEST_METHOD"], str) and len(out["BEST_METHOD"]) > 0
    assert 0.0 <= float(out["BEST_MEDIAN_ERROR_M"]) < 50.0
    assert float(out["BEST_RMSE_M"]) >= float(out["BEST_MEDIAN_ERROR_M"]) - 1e-6
    cov = float(out["EMPIRICAL_COV_95"])
    assert (0.0 <= cov <= 1.0) or (0.0 <= cov <= 100.0)


@pytest.mark.tier1
def test_t1_f16_04_processing_export_publication_outputs_end_to_end_bundle(
    tmp_path: Path,
) -> None:
    ensure_processing_provider_registered()
    from qgis import processing

    camp = build_collinear_walk(duration_s=240, fix_step_s=60, measure_step_s=15)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    out_gpkg = tmp_path / "pub.gpkg"
    out_pdf = tmp_path / "pub_map.pdf"
    out_png = tmp_path / "pub_map.png"
    out_svg = tmp_path / "pub_map.svg"
    out_cpng = tmp_path / "pub_chart.png"
    out_csvg = tmp_path / "pub_chart.svg"
    out_html = tmp_path / "pub_report.html"

    alg_id = "env_data_interpolator:export_publication_outputs"
    raw_params = {
        "MEASURES_CSV": str(m_csv),
        "POSITIONS_FILE": str(p_csv),
        "TARGET_FIELD": "pm 2.5 (ug/m3)",
        "SURFACE_MODE": "hex_grid",
        "COLOR_RAMP": "Viridis",
        "CHART_THEME": "Scientific",
        "BASEMAP_PRESET": "Offline Clean Graticule",
        "OUTPUT_GPKG": str(out_gpkg),
        "OUTPUT_MAP_PDF": str(out_pdf),
        "OUTPUT_MAP_PNG": str(out_png),
        "OUTPUT_MAP_SVG": str(out_svg),
        "OUTPUT_CHART_PNG": str(out_cpng),
        "OUTPUT_CHART_SVG": str(out_csvg),
        "OUTPUT_HTML_REPORT": str(out_html),
    }
    processing.run(alg_id, adapt_processing_params(alg_id, raw_params))

    verify_gpkg(out_gpkg, expected_min_layers=4, require_embedded_styles=True)
    verify_vector_pdf(out_pdf, min_size_bytes=1500, full_page_px=(3507, 2480))
    verify_png(out_png, min_rgb_std=2.0)
    verify_svg(out_svg, min_primitives=10)
    verify_png(out_cpng, min_rgb_std=2.0)
    verify_svg(out_csvg, min_primitives=5)
    verify_html_report(out_html, min_inline_svgs=1)


@pytest.mark.tier1
def test_t1_f16_05_processing_temporary_output_modeler_chaining(tmp_path: Path) -> None:
    ensure_processing_provider_registered()
    from qgis import processing
    from qgis.core import QgsProcessing, QgsProcessingContext, QgsProcessingUtils, QgsVectorLayer

    camp = build_collinear_walk(duration_s=180, fix_step_s=60, measure_step_s=15)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    ctx = QgsProcessingContext()
    alg_id = "env_data_interpolator:reconstruct_trajectory"
    raw_params = {
        "MEASURES_CSV": str(m_csv),
        "POSITIONS_FILE": str(p_csv),
        "OUTPUT_POINTS": QgsProcessing.TEMPORARY_OUTPUT,
        "OUTPUT_ROUTES": QgsProcessing.TEMPORARY_OUTPUT,
        "OUTPUT_UNCERTAINTY": QgsProcessing.TEMPORARY_OUTPUT,
        "OUTPUT_CSV": str(tmp_path / "tmp.csv"),
        "OUTPUT_HTML_REPORT": str(tmp_path / "tmp.html"),
    }
    out = processing.run(alg_id, adapt_processing_params(alg_id, raw_params), context=ctx)

    pts_ref = out["OUTPUT_POINTS"]
    pts_lyr = (
        pts_ref
        if isinstance(pts_ref, QgsVectorLayer)
        else QgsProcessingUtils.mapLayerFromString(str(pts_ref), ctx)
    )
    assert pts_lyr is not None and pts_lyr.isValid() and pts_lyr.featureCount() == 13

    buf = processing.run(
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
    )
    buf_lyr = buf["OUTPUT"]
    if not isinstance(buf_lyr, QgsVectorLayer):
        buf_lyr = QgsProcessingUtils.mapLayerFromString(str(buf_lyr), ctx)
    assert buf_lyr is not None and buf_lyr.featureCount() == 13


# ===========================================================================
# Feature F17 — Modular 6-Tab DockWidget UI, QgsTask & Clean unload() (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f17_01_class_factory_initgui_vector_menu_toolbar_and_processing(qgis_iface) -> None:
    ensure_qgis_app()
    from qgis.core import QgsApplication

    class_factory = load_public_api("", "classFactory")
    plugin = class_factory(qgis_iface)
    plugin.initGui()
    assert len(qgis_iface.vector_menu_actions) >= 1
    assert len(qgis_iface.toolbar_actions) >= 1
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is not None

    plugin.unload()
    assert len(qgis_iface.vector_menu_actions) == 0
    assert len(qgis_iface.toolbar_actions) == 0
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is None


@pytest.mark.tier1
def test_t1_f17_02_six_tabs_preservation_and_modular_dock_coordinator_size(qgis_iface) -> None:
    from e2e_tests.helpers.qgis_iface_stub import find_primary_tab_widget

    class_factory = load_public_api("", "classFactory")
    dock_cls = load_public_api("gui.dock_widget", "EnvDataInterpolatorDock")

    plugin = class_factory(qgis_iface)
    plugin.initGui()
    try:
        plugin.show_dock()
        assert len(qgis_iface.dock_widgets) == 1
        dock = qgis_iface.dock_widgets[0]
        assert isinstance(dock, dock_cls)
        tab_widget = find_primary_tab_widget(dock)
        assert tab_widget is not None and tab_widget.count() == 6
        titles = [tab_widget.tabText(i).lower() for i in range(tab_widget.count())]
        for expected_kw in ("input", "merge", "qgis", "chart", "map", "info"):
            assert any(expected_kw in t for t in titles), f"Missing '{expected_kw}' tab in {titles}"

        dock_file = Path(inspect.getfile(dock_cls)).resolve()
        line_count = len(dock_file.read_text(encoding="utf-8").splitlines())
        assert line_count < 450, f"Coordinator {dock_file.name} has {line_count} >= 450 lines"
        tabs_dir = dock_file.parent / "tabs"
        for mod_name in (
            "input_tab.py",
            "merge_tab.py",
            "layers_tab.py",
            "charts_tab.py",
            "map_tab.py",
            "info_tab.py",
        ):
            assert (tabs_dir / mod_name).is_file(), f"Missing modular tab file {mod_name}"
    finally:
        plugin.unload()


@pytest.mark.tier1
def test_t1_f17_03_qsettings_persistence_basemap_and_merge_spinboxes(
    qgis_iface, isolated_qsettings: Path
) -> None:
    ensure_qgis_app()
    from qgis.PyQt.QtCore import QSettings
    from qgis.PyQt.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox
    from e2e_tests.helpers.qgis_iface_stub import find_primary_tab_widget

    class_factory = load_public_api("", "classFactory")
    p1 = class_factory(qgis_iface)
    p1.initGui()
    p1.show_dock()
    dock1 = qgis_iface.dock_widgets[0]

    # Locate basemap combo box and select Dark Matter
    combos = dock1.findChildren(QComboBox)
    bm_combo = None
    target_bm_text = ""
    for cb in combos:
        items = [cb.itemText(i) for i in range(cb.count())]
        if any("dark" in it.lower() for it in items) and any("esri" in it.lower() for it in items):
            bm_combo = cb
            idx = next(i for i, it in enumerate(items) if "dark" in it.lower())
            target_bm_text = items[idx]
            cb.setCurrentIndex(idx)
            break
    assert bm_combo is not None, "Basemap QComboBox not found in dock"

    # Modify spinbox value strictly on Merge tab
    tab_w1 = find_primary_tab_widget(dock1)
    assert tab_w1 is not None
    merge_idx1 = next(
        (i for i in range(tab_w1.count()) if "merge" in tab_w1.tabText(i).lower()),
        1,
    )
    merge_page1 = tab_w1.widget(merge_idx1)
    assert merge_page1 is not None
    spinboxes = merge_page1.findChildren(QDoubleSpinBox) + merge_page1.findChildren(QSpinBox)
    target_spin_obj_or_idx = None
    for idx_s, sp in enumerate(spinboxes):
        if sp.maximum() >= 35.0 and sp.minimum() <= 25.0:
            sp.setValue(27)
            target_spin_obj_or_idx = (sp.objectName(), idx_s, float(sp.value()))
            break
    assert target_spin_obj_or_idx is not None

    for save_attr in ("save_settings", "_save_settings"):
        if hasattr(dock1, save_attr) and callable(getattr(dock1, save_attr)):
            getattr(dock1, save_attr)()
            break
    p1.unload()
    QSettings().sync()

    # Reload a fresh plugin instance against the same QSettings INI
    p2 = class_factory(qgis_iface)
    p2.initGui()
    try:
        p2.show_dock()
        dock2 = qgis_iface.dock_widgets[0]
        combos2 = dock2.findChildren(QComboBox)
        bm_combo2 = next(
            cb
            for cb in combos2
            if any("esri" in cb.itemText(i).lower() for i in range(cb.count()))
        )
        assert bm_combo2.currentText() == target_bm_text
        assert "carto" not in bm_combo2.currentText().lower()

        obj_name, idx_s, exp_val = target_spin_obj_or_idx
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
            [s for s in spins2 if obj_name and s.objectName() == obj_name]
            or [spins2[idx_s]]
        )
        assert float(matched[0].value()) == pytest.approx(exp_val, abs=1e-3)
    finally:
        p2.unload()


@pytest.mark.tier1
def test_t1_f17_04_cancellable_qgstask_background_merge_execution(tmp_path: Path) -> None:
    ensure_qgis_app()
    from qgis.core import QgsApplication, QgsTask
    from e2e_tests.helpers.qgis_iface_stub import wait_for_qgis_tasks

    tasks_mod = load_public_api("core.tasks")
    task_classes = [
        obj
        for _, obj in inspect.getmembers(tasks_mod, inspect.isclass)
        if issubclass(obj, QgsTask) and obj is not QgsTask
    ]
    assert len(task_classes) >= 1, "Expected at least one QgsTask subclass in core.tasks"

    camp = build_collinear_walk(duration_s=237, fix_step_s=12, measure_step_s=3)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    from e2e_tests.conftest import resolve_core_io, resolve_engine_options_cls

    load_measures_csv, load_positions_file, _, _ = resolve_core_io()
    measures, fields, _ = load_measures_csv(m_csv)
    positions = load_positions_file(p_csv)
    opts = resolve_engine_options_cls()()

    # Select merge task class and construct via inspected signature
    merge_task_cls = next(
        (c for c in task_classes if "merge" in c.__name__.lower() or "reconstruct" in c.__name__.lower()),
        task_classes[0],
    )
    sig = inspect.signature(merge_task_cls.__init__)
    params = list(sig.parameters.keys())[1:]
    kwargs = {}
    for p in params:
        pl = p.lower()
        if "measure" in pl and "field" not in pl and "path" not in pl and "csv" not in pl:
            kwargs[p] = measures
        elif "measure" in pl and ("path" in pl or "csv" in pl or "file" in pl):
            kwargs[p] = m_csv
        elif "position" in pl and ("path" in pl or "csv" in pl or "file" in pl):
            kwargs[p] = p_csv
        elif "position" in pl:
            kwargs[p] = positions
        elif "field" in pl:
            kwargs[p] = fields
        elif "option" in pl:
            kwargs[p] = opts
    task = merge_task_cls(**kwargs)
    assert isinstance(task, QgsTask)
    assert task.canCancel() is True

    QgsApplication.taskManager().addTask(task)
    assert wait_for_qgis_tasks(timeout_ms=15000) is True
    res = getattr(task, "result", None)
    if callable(res):
        res = res()
    if res is None:
        res = getattr(task, "merge_result", None)
    assert res is not None and len(res.records) == 80


@pytest.mark.tier1
def test_t1_f17_05_load_sample_data_and_ui_workflow_smoke(
    qgis_iface, sample_data_dir: Path
) -> None:
    from qgis.PyQt.QtWidgets import QLabel, QLineEdit, QPlainTextEdit, QTextEdit
    from e2e_tests.helpers.qgis_iface_stub import find_button_by_keywords, spin_event_loop_ms

    class_factory = load_public_api("", "classFactory")
    plugin = class_factory(qgis_iface)
    plugin.initGui()
    try:
        plugin.show_dock()
        dock = qgis_iface.dock_widgets[0]
        btn_sample = find_button_by_keywords(dock, "sample")
        assert btn_sample is not None, "Load Sample Data button not found"
        btn_sample.click()
        spin_event_loop_ms(150)

        line_texts = [le.text() for le in dock.findChildren(QLineEdit) if le.text().strip()]
        label_texts = [lb.text() for lb in dock.findChildren(QLabel)]
        edit_texts = [
            te.toPlainText()
            for te in (dock.findChildren(QTextEdit) + dock.findChildren(QPlainTextEdit))
        ]
        combined = " ".join(line_texts + label_texts + edit_texts)
        assert "user_measures" in combined or "7147" in combined or "7148" in combined or "7,14" in combined
    finally:
        plugin.unload()


# ===========================================================================
# Feature F18 — Official plugins.qgis.org Packaging & Compliance (5 tests)
# ===========================================================================
@pytest.mark.tier1
def test_t1_f18_01_package_plugin_cli_produces_compliant_zip_under_25mb(tmp_path: Path) -> None:
    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    zip_out = tmp_path / "environmental_data_interpolator.zip"
    env = build_isolated_subprocess_env(tmp_path)

    proc = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"package_plugin.py failed: {proc.stderr}\n{proc.stdout}"
    verify_plugin_zip(zip_out, expected_root="environmental_data_interpolator", max_bytes=25_000_000)


@pytest.mark.tier1
def test_t1_f18_02_metadata_txt_complete_repository_and_visibility_rules(tmp_path: Path) -> None:
    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    zip_out = tmp_path / "environmental_data_interpolator.zip"
    env = build_isolated_subprocess_env(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0

    with zipfile.ZipFile(zip_out, "r") as zf:
        meta_raw = zf.read("environmental_data_interpolator/metadata.txt").decode("utf-8")

    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str  # type: ignore[assignment]
    cp.read_string(meta_raw)
    assert cp.has_section("general")
    meta = dict(cp.items("general"))

    required_keys = {
        "name",
        "description",
        "about",
        "version",
        "qgisMinimumVersion",
        "author",
        "email",
        "tracker",
        "repository",
        "homepage",
        "changelog",
        "icon",
        "category",
        "experimental",
        "hasProcessingProvider",
    }
    missing = required_keys - set(meta.keys())
    assert not missing, f"Missing metadata.txt keys: {sorted(missing)}"
    assert "plugin" not in meta["name"].lower()
    assert "/" not in meta["author"]
    assert meta["experimental"] == "False"
    assert meta["hasProcessingProvider"] == "True"
    assert "supportsQt6" not in meta
    assert meta["qgisMinimumVersion"] == "3.28"
    for url_key in ("tracker", "repository", "homepage"):
        assert meta[url_key].startswith("https://")


@pytest.mark.tier1
def test_t1_f18_03_raster_icon_png_license_and_required_documentation(tmp_path: Path) -> None:
    ensure_qgis_app()
    from qgis.PyQt.QtGui import QImage

    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    zip_out = tmp_path / "environmental_data_interpolator.zip"
    env = build_isolated_subprocess_env(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0

    with zipfile.ZipFile(zip_out, "r") as zf:
        meta_raw = zf.read("environmental_data_interpolator/metadata.txt").decode("utf-8")
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(meta_raw)
        icon_rel = cp.get("general", "icon").strip()
        assert icon_rel.endswith(".png")

        icon_bytes = zf.read(f"environmental_data_interpolator/{icon_rel}")
        icon_tmp = tmp_path / "icon_check.png"
        icon_tmp.write_bytes(icon_bytes)
        with Image.open(icon_tmp) as pil_icon:
            assert pil_icon.format == "PNG"
            assert 32 <= pil_icon.width <= 256 and pil_icon.width == pil_icon.height
        qim = QImage()
        assert qim.loadFromData(icon_bytes) is True and not qim.isNull()

        if "environmental_data_interpolator/assets/bch_icon.svg" in zf.namelist():
            svg_txt = zf.read("environmental_data_interpolator/assets/bch_icon.svg").decode("utf-8")
            assert 'stop-color="rgba(' not in svg_txt.lower()

        lic_txt = zf.read("environmental_data_interpolator/LICENSE").decode("utf-8")
        assert len(lic_txt) > 30000 and "GNU GENERAL PUBLIC LICENSE" in lic_txt

    for doc_rel in ("docs/METHODOLOGY.md",):
        doc_path = WORKSPACE_ROOT / doc_rel
        assert doc_path.is_file() and doc_path.stat().st_size > 1000


@pytest.mark.tier1
def test_t1_f18_04_validate_qgis_repo_compliance_cli_passes_clean_zip(tmp_path: Path) -> None:
    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    zip_out = tmp_path / "environmental_data_interpolator.zip"
    env = build_isolated_subprocess_env(tmp_path)

    p_pkg = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_pkg.returncode == 0

    p_val = subprocess.run(
        [sys.executable, str(val_script), str(zip_out), "--offline"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_val.returncode == 0, f"Validator failed on clean ZIP: {p_val.stdout}\n{p_val.stderr}"


@pytest.mark.tier1
def test_t1_f18_05_zero_flake8_and_zero_bandit_74_rule_violations(tmp_path: Path) -> None:
    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    zip_out = tmp_path / "environmental_data_interpolator.zip"
    env = build_isolated_subprocess_env(tmp_path)

    p_pkg = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_pkg.returncode == 0

    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(zip_out, "r") as zf:
        zf.extractall(extract_dir)
    pkg_root = extract_dir / "environmental_data_interpolator"

    p_flake = subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=120", str(pkg_root)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_flake.returncode == 0 and p_flake.stdout.strip() == "", (
        f"Flake8 violations:\n{p_flake.stdout}\n{p_flake.stderr}"
    )

    ast_issues = audit_python_tree_bandit_74_and_qt_hygiene(pkg_root)
    assert ast_issues == [], f"Bandit-74 / Qt hygiene violations: {ast_issues}"
