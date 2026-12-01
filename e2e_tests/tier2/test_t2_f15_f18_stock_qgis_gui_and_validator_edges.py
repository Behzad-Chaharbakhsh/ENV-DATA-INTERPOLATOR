"""Tier 2 Stock-QGIS, Charts, Processing, GUI & Repo Validator Edge Tests for F15..F18 (21 tests)."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Callable

import pytest

from e2e_tests.conftest import (
    adapt_processing_params,
    ensure_processing_provider_registered,
    ensure_qgis_app,
    load_public_api,
    resolve_charts_api,
    resolve_cli_script,
    resolve_plugin_dir,
)
from e2e_tests.helpers.artifact_verifiers import (
    build_isolated_subprocess_env,
    verify_html_report,
    verify_png,
    verify_svg,
)
from e2e_tests.helpers.synthetic_urban import (
    build_collinear_walk,
    build_curved_arterial,
    build_empty_road_layer,
    build_synthetic_merge_result,
    epoch_to_utc_str,
    write_plume_measures_csv,
    write_plume_positions_csv,
)

pytestmark = pytest.mark.tier2


def _build_clean_release_zip(tmp_path: Path, name: str = "clean.zip") -> Path:
    pkg_script = resolve_cli_script("scripts/package_plugin.py")
    zip_out = tmp_path / name
    env = build_isolated_subprocess_env(tmp_path)
    proc = subprocess.run(
        [sys.executable, str(pkg_script), "--output", str(zip_out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"package_plugin.py failed: {proc.stderr}\n{proc.stdout}"
    return zip_out


def _mutate_zip(
    src_zip: Path,
    dst_zip: Path,
    mutate_fn: Callable[[zipfile.ZipInfo, bytes], list[tuple[zipfile.ZipInfo, bytes]]],
    extra_entries: list[tuple[zipfile.ZipInfo, bytes]] = (),
) -> Path:
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(
        dst_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for zinfo in zin.infolist():
            data = zin.read(zinfo.filename)
            for new_info, new_data in mutate_fn(zinfo, data):
                zout.writestr(new_info, new_data)
        for ex_info, ex_data in extra_entries:
            zout.writestr(ex_info, ex_data)
    return dst_zip


# ===========================================================================
# Feature F15 — Analytical Charts & Stock-QGIS Fallback Edge Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f15_01_acute_pollution_spike_394_not_clamped_at_98th_percentile(
    tmp_path: Path,
) -> None:
    _, _, export_chart, _ = resolve_charts_api()
    result = build_synthetic_merge_result(n_records=100)
    for i, rec in enumerate(result.records):
        v = 394.2 if i == 50 else (18.0 + (i % 5) * 0.8)
        rec.values["PM10 (ug/m3)"] = f"{v:.1f}"
        rec.numeric_values["PM10 (ug/m3)"] = v

    svg_out = tmp_path / "spike.svg"
    export_chart(
        result, svg_out, kind="timeseries", field_name="PM10 (ug/m3)", fmt="svg"
    )
    info = verify_svg(svg_out, min_primitives=5)
    numeric_labels = []
    for txt in info["text_elements"]:
        for m in re.finditer(r"\b\d+(?:\.\d+)?\b", txt):
            val = float(m.group(0))
            if val < 1900.0:  # exclude 4-digit year timestamps like 2026
                numeric_labels.append(val)
    assert any(v >= 350.0 for v in numeric_labels), (
        f"Acute 394.2 ug/m3 spike was clamped! Tick/label numbers: {sorted(set(numeric_labels))}"
    )


@pytest.mark.tier2
def test_t2_f15_02_multihour_sensor_dropout_breaks_polyline_across_gap(tmp_path: Path) -> None:
    _, _, export_chart, _ = resolve_charts_api()
    result = build_synthetic_merge_result(n_records=40)
    t0 = 1771518000.0
    for i, rec in enumerate(result.records):
        if i < 20:
            ts = t0 + i * 60.0
            rec.session_id = 1
        else:
            ts = t0 + 14 * 3600.0 + (i - 20) * 60.0
            rec.session_id = 2
        rec.timestamp = ts
        rec.datetime_utc = epoch_to_utc_str(ts)

    svg_out = tmp_path / "gap.svg"
    export_chart(
        result, svg_out, kind="timeseries", field_name="PM2.5 (ug/m3)", fmt="svg"
    )
    info = verify_svg(svg_out, min_primitives=5)
    multi_moveto_paths = [
        d for d in info["path_d_list"] if len(re.findall(r"[Mm]", d)) >= 2 and len(d) > 80
    ]
    long_polylines = [p for p in info["polyline_points_list"] if len(p) > 60]
    long_single_paths = [d for d in info["path_d_list"] if len(d) > 80]
    assert (len(multi_moveto_paths) >= 1) or (len(long_polylines) >= 2) or (len(long_single_paths) >= 2)


@pytest.mark.tier2
def test_t2_f15_03_export_all_charts_zip_zero_numeric_fields_returns_int_zero(
    tmp_path: Path,
) -> None:
    _, _, _, export_all_charts_zip = resolve_charts_api()
    zero_num_result = build_synthetic_merge_result(n_records=12, zero_numeric_fields=True)
    res = export_all_charts_zip(zero_num_result, tmp_path / "empty_charts.zip")
    assert res is not None and type(res) is int and res == 0
    assert (res > 0) is False


@pytest.mark.tier2
def test_t2_f15_04_stock_qgis_subprocess_matplotlib_none_pure_qpainter_svg_png(
    tmp_path: Path,
) -> None:
    env = build_isolated_subprocess_env(tmp_path)
    png_out = tmp_path / "stock_chart.png"
    svg_out = tmp_path / "stock_chart.svg"
    html_out = tmp_path / "stock_report.html"

    code = f"""
import importlib.abc, sys
from pathlib import Path

class _BlockMpl(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "matplotlib" or fullname.startswith(("matplotlib.", "pylab", "mpl_toolkits")):
            raise ModuleNotFoundError(f"Blocked {{fullname}} in stock-QGIS mode")
        return None

sys.meta_path.insert(0, _BlockMpl())

from e2e_tests.conftest import ensure_qgis_app, resolve_charts_api, resolve_html_report_api
from e2e_tests.helpers.synthetic_urban import build_synthetic_merge_result, build_synthetic_cv_report

ensure_qgis_app()
_, _, export_chart, _ = resolve_charts_api()
gen_html = resolve_html_report_api()
res = build_synthetic_merge_result(n_records=24)
cv = build_synthetic_cv_report()

export_chart(res, Path({str(png_out)!r}), kind="timeseries", field_name="PM2.5 (ug/m3)", fmt="png")
export_chart(res, Path({str(svg_out)!r}), kind="timeseries", field_name="PM2.5 (ug/m3)", fmt="svg")
gen_html(res, Path({str(html_out)!r}), cv_report=cv)
assert "matplotlib" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Stock-QGIS chart subprocess failed:\n{proc.stderr}\n{proc.stdout}"
    verify_png(png_out, min_rgb_std=1.5)
    verify_svg(
        svg_out,
        min_primitives=5,
        forbidden_phrases=("QtCharts is not available", "fallback chart is being used"),
    )
    verify_html_report(html_out, min_inline_svgs=1)


@pytest.mark.tier2
def test_t2_f15_05_watermark_text_and_logo_toggle_safety(tmp_path: Path) -> None:
    _, _, export_chart, _ = resolve_charts_api()
    result = build_synthetic_merge_result(n_records=24)

    svg_on = tmp_path / "wm_on.svg"
    svg_off = tmp_path / "wm_off.svg"
    export_chart(
        result,
        svg_on,
        kind="timeseries",
        field_name="PM2.5 (ug/m3)",
        fmt="svg",
        watermark_text="Custom Lab Attribution 2026",
        include_logo=True,
    )
    export_chart(
        result,
        svg_off,
        kind="timeseries",
        field_name="PM2.5 (ug/m3)",
        fmt="svg",
        watermark_text="",
        include_logo=False,
    )
    info_on = verify_svg(svg_on, min_primitives=5)
    info_off = verify_svg(svg_off, min_primitives=5)
    assert "Custom Lab Attribution 2026" in info_on["raw_text"]
    assert "Custom Lab Attribution 2026" not in info_off["raw_text"]


# ===========================================================================
# Feature F16 — Processing Provider Error, Trap & Lifecycle Edge Cases (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f16_01_missing_measures_csv_raises_clean_qgsprocessingexception(
    tmp_path: Path,
) -> None:
    ensure_processing_provider_registered()
    from qgis import processing
    from qgis.core import QgsApplication, QgsProcessing, QgsProcessingException

    camp = build_collinear_walk(duration_s=60, fix_step_s=30, measure_step_s=30)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    alg_id = "env_data_interpolator:reconstruct_trajectory"
    assert QgsApplication.processingRegistry().algorithmById(alg_id) is not None
    params = adapt_processing_params(
        alg_id,
        {
            "MEASURES_CSV": str(tmp_path / "does_not_exist_999.csv"),
            "POSITIONS_FILE": str(p_csv),
            "OUTPUT_POINTS": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_ROUTES": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_UNCERTAINTY": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_CSV": str(tmp_path / "out.csv"),
            "OUTPUT_HTML_REPORT": str(tmp_path / "out.html"),
        },
    )
    with pytest.raises(QgsProcessingException) as exc_info:
        processing.run(alg_id, params)
    err_msg = str(exc_info.value).lower()
    assert not ("algorithm" in err_msg and "not found" in err_msg)


@pytest.mark.tier2
def test_t2_f16_02_empty_zero_feature_road_network_avoids_null_island_snap_trap(
    tmp_path: Path,
) -> None:
    ensure_processing_provider_registered()
    from qgis import processing
    from qgis.core import QgsProcessing, QgsProcessingContext, QgsProcessingUtils, QgsVectorLayer

    camp = build_collinear_walk(duration_s=120, fix_step_s=60, measure_step_s=20)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    empty_roads = build_empty_road_layer()

    ctx = QgsProcessingContext()
    alg_id = "env_data_interpolator:reconstruct_trajectory"
    params = adapt_processing_params(
        alg_id,
        {
            "MEASURES_CSV": str(m_csv),
            "POSITIONS_FILE": str(p_csv),
            "ROAD_NETWORK": empty_roads,
            "INTERPOLATION_METHOD": "offline_hmm_network",
            "OUTPUT_POINTS": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_ROUTES": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_UNCERTAINTY": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_CSV": str(tmp_path / "out.csv"),
            "OUTPUT_HTML_REPORT": str(tmp_path / "out.html"),
        },
    )
    out = processing.run(alg_id, params, context=ctx)
    pts_lyr = out["OUTPUT_POINTS"]
    if not isinstance(pts_lyr, QgsVectorLayer):
        pts_lyr = QgsProcessingUtils.mapLayerFromString(str(pts_lyr), ctx)
    assert pts_lyr is not None and pts_lyr.featureCount() == 7
    for feat in pts_lyr.getFeatures():
        pt = feat.geometry().asPoint()
        assert 7.5 <= pt.x() <= 7.8 and 45.0 <= pt.y() <= 45.2


@pytest.mark.tier2
def test_t2_f16_03_processing_feedback_cancellation_aborts_cleanly(tmp_path: Path) -> None:
    ensure_processing_provider_registered()
    from qgis import processing
    from qgis.core import QgsApplication, QgsProcessingException, QgsProcessingFeedback

    camp = build_curved_arterial(duration_s=500, fix_step_s=10, measure_step_s=10)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    class _EarlyCancelFeedback(QgsProcessingFeedback):
        def setProgress(self, progress: float) -> None:
            super().setProgress(progress)
            if progress >= 5.0:
                self.cancel()

    fb = _EarlyCancelFeedback()
    fb.cancel()
    alg_id = "env_data_interpolator:cross_validate_trajectory"
    assert QgsApplication.processingRegistry().algorithmById(alg_id) is not None
    params = adapt_processing_params(
        alg_id,
        {
            "POSITIONS_FILE": str(p_csv),
            "OUTPUT_JSON": str(tmp_path / "cv.json"),
            "OUTPUT_CHART": str(tmp_path / "cv.svg"),
        },
    )
    t0 = time.monotonic()
    try:
        processing.run(alg_id, params, feedback=fb)
    except QgsProcessingException as exc:
        assert "not found" not in str(exc).lower()
    assert (time.monotonic() - t0) < 4.0


@pytest.mark.tier2
def test_t2_f16_04_plugin_unload_unregisters_processing_provider_cleanly(qgis_iface) -> None:
    ensure_qgis_app()
    from qgis.core import QgsApplication

    class_factory = load_public_api("", "classFactory")
    plugin = class_factory(qgis_iface)
    plugin.initGui()
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is not None
    plugin.unload()
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is None


@pytest.mark.tier2
def test_t2_f16_05_out_of_range_negative_numeric_parameters_rejected(tmp_path: Path) -> None:
    ensure_processing_provider_registered()
    from qgis import processing
    from qgis.core import QgsApplication, QgsProcessing, QgsProcessingException

    camp = build_collinear_walk(duration_s=60, fix_step_s=30, measure_step_s=30)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)

    alg_id = "env_data_interpolator:reconstruct_trajectory"
    assert QgsApplication.processingRegistry().algorithmById(alg_id) is not None
    params = adapt_processing_params(
        alg_id,
        {
            "MEASURES_CSV": str(m_csv),
            "POSITIONS_FILE": str(p_csv),
            "DWELL_RADIUS_M": -25.0,
            "MAX_INTERP_GAP_SECONDS": -10.0,
            "OUTPUT_POINTS": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_ROUTES": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_UNCERTAINTY": QgsProcessing.TEMPORARY_OUTPUT,
            "OUTPUT_CSV": str(tmp_path / "out.csv"),
            "OUTPUT_HTML_REPORT": str(tmp_path / "out.html"),
        },
    )
    with pytest.raises((QgsProcessingException, ValueError)) as exc_info:
        processing.run(alg_id, params)
    assert "not found" not in str(exc_info.value).lower()


# ===========================================================================
# Feature F17 — GUI Startup Hygiene, QgsMapToolExtent & unload() Edges (5 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f17_01_show_dock_zero_unsolicited_startup_qtimer_basemap_mutation(
    qgis_iface, qgis_project
) -> None:
    from e2e_tests.helpers.qgis_iface_stub import spin_event_loop_ms

    assert len(qgis_project.mapLayers()) == 0
    class_factory = load_public_api("", "classFactory")
    plugin = class_factory(qgis_iface)
    plugin.initGui()
    try:
        plugin.show_dock()
        spin_event_loop_ms(1400)
        assert len(qgis_project.mapLayers()) == 0
    finally:
        plugin.unload()


@pytest.mark.tier2
def test_t2_f17_02_active_qgsmaptoolextent_unset_from_canvas_on_unload(qgis_iface) -> None:
    ensure_qgis_app()
    from qgis.gui import QgsMapToolExtent
    from e2e_tests.helpers.qgis_iface_stub import find_button_by_keywords

    class_factory = load_public_api("", "classFactory")
    plugin = class_factory(qgis_iface)
    plugin.initGui()
    plugin.show_dock()
    dock = qgis_iface.dock_widgets[0]

    btn_rect = (
        find_button_by_keywords(dock, "draw", "extent")
        or find_button_by_keywords(dock, "draw", "rectangle")
        or find_button_by_keywords(dock, "extent")
    )
    assert btn_rect is not None, "Draw Export Rectangle/Extent button not found"
    btn_rect.click()
    assert isinstance(qgis_iface.mapCanvas().mapTool(), QgsMapToolExtent)

    plugin.unload()
    assert not isinstance(qgis_iface.mapCanvas().mapTool(), QgsMapToolExtent)


@pytest.mark.tier2
def test_t2_f17_03_mid_run_qgstask_canceled_safely_during_plugin_unload(
    tmp_path: Path, qgis_iface
) -> None:
    ensure_qgis_app()
    from qgis.core import QgsApplication, QgsTask
    from e2e_tests.helpers.qgis_iface_stub import spin_event_loop_ms

    class _SlowDummyPluginTask(QgsTask):
        def __init__(self) -> None:
            super().__init__("Slow background test task", QgsTask.Flag.CanCancel)

        def run(self) -> bool:
            for _ in range(40):
                if self.isCanceled():
                    return False
                time.sleep(0.02)
            return True

    class_factory = load_public_api("", "classFactory")
    plugin = class_factory(qgis_iface)
    plugin.initGui()
    plugin.show_dock()

    slow_task = _SlowDummyPluginTask()
    QgsApplication.taskManager().addTask(slow_task)
    plugin.unload()
    slow_task.cancel()
    spin_event_loop_ms(300)
    assert len(qgis_iface.dock_widgets) == 0


@pytest.mark.tier2
def test_t2_f17_04_plugin_reloader_double_initgui_unload_cycle_idempotency(qgis_iface) -> None:
    ensure_qgis_app()
    from qgis.core import QgsApplication

    class_factory = load_public_api("", "classFactory")

    p1 = class_factory(qgis_iface)
    p1.initGui()
    p1.show_dock()
    p1.unload()

    p2 = class_factory(qgis_iface)
    p2.initGui()
    p2.show_dock()
    assert len(qgis_iface.vector_menu_actions) == 1
    assert len(qgis_iface.toolbar_actions) == 1
    assert len(qgis_iface.dock_widgets) == 1
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is not None

    p2.unload()
    assert len(qgis_iface.vector_menu_actions) == 0
    assert len(qgis_iface.toolbar_actions) == 0
    assert len(qgis_iface.dock_widgets) == 0
    assert QgsApplication.processingRegistry().providerById("env_data_interpolator") is None


@pytest.mark.tier2
def test_t2_f17_05_zero_qapplication_processevents_calls_in_codebase() -> None:
    pkg_dir = resolve_plugin_dir()
    hits = []
    for py_path in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "processEvents"
            ):
                hits.append(f"{py_path.relative_to(pkg_dir)}:{node.lineno}")
    assert hits == [], f"Forbidden QApplication.processEvents() calls found: {hits}"


# ===========================================================================
# Feature F18 — Negative Mutated-ZIP Validator & Stock-QGIS Resilience (6 tests)
# ===========================================================================
@pytest.mark.tier2
def test_t2_f18_01_validator_rejects_hyphenated_non_pep8_root_folder(tmp_path: Path) -> None:
    clean_zip = _build_clean_release_zip(tmp_path)
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    env = build_isolated_subprocess_env(tmp_path)

    def _rename_root(zinfo: zipfile.ZipInfo, data: bytes):
        ni = zipfile.ZipInfo(
            zinfo.filename.replace(
                "environmental_data_interpolator/", "invalid-hyphen-package/", 1
            )
        )
        ni.external_attr = zinfo.external_attr
        return [(ni, data)]

    bad_zip = _mutate_zip(clean_zip, tmp_path / "bad_root.zip", _rename_root)
    proc = subprocess.run(
        [sys.executable, str(val_script), str(bad_zip), "--offline"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0


@pytest.mark.tier2
def test_t2_f18_02_validator_rejects_bandit_b310_urlopen_and_b110_except_pass(
    tmp_path: Path,
) -> None:
    clean_zip = _build_clean_release_zip(tmp_path)
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    env = build_isolated_subprocess_env(tmp_path)

    zi_b310 = zipfile.ZipInfo("environmental_data_interpolator/_bad_b310.py")
    zi_b310.external_attr = 0o100644 << 16
    bad_b310 = _mutate_zip(
        clean_zip,
        tmp_path / "bad_b310.zip",
        lambda zi, d: [(zi, d)],
        extra_entries=[
            (zi_b310, b'import urllib.request\nurllib.request.urlopen("https://example.com")\n')
        ],
    )

    zi_b110 = zipfile.ZipInfo("environmental_data_interpolator/_bad_b110.py")
    zi_b110.external_attr = 0o100644 << 16
    bad_b110 = _mutate_zip(
        clean_zip,
        tmp_path / "bad_b110.zip",
        lambda zi, d: [(zi, d)],
        extra_entries=[(zi_b110, b"try:\n    x = 1\nexcept Exception:\n    pass\n")],
    )

    for zp in (bad_b310, bad_b110):
        proc = subprocess.run(
            [sys.executable, str(val_script), str(zp), "--offline"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0, f"Validator failed to reject {zp.name}"


@pytest.mark.tier2
def test_t2_f18_03_validator_rejects_pycache_pyc_shell_script_and_0755_executable_py(
    tmp_path: Path,
) -> None:
    clean_zip = _build_clean_release_zip(tmp_path)
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    env = build_isolated_subprocess_env(tmp_path)

    zi_pyc = zipfile.ZipInfo("environmental_data_interpolator/__pycache__/foo.cpython-312.pyc")
    zi_pyc.external_attr = 0o100644 << 16
    z_pyc = _mutate_zip(
        clean_zip,
        tmp_path / "bad_pyc.zip",
        lambda zi, d: [(zi, d)],
        extra_entries=[(zi_pyc, b"\x00\x01\x02\x03")],
    )

    zi_sh = zipfile.ZipInfo("environmental_data_interpolator/deploy.sh")
    zi_sh.external_attr = 0o100644 << 16
    z_sh = _mutate_zip(
        clean_zip,
        tmp_path / "bad_sh.zip",
        lambda zi, d: [(zi, d)],
        extra_entries=[(zi_sh, b"#!/bin/sh\necho hi\n")],
    )

    def _make_exec(zi: zipfile.ZipInfo, d: bytes):
        if zi.filename == "environmental_data_interpolator/__init__.py":
            ni = zipfile.ZipInfo(zi.filename)
            ni.external_attr = 0o100755 << 16
            return [(ni, d)]
        return [(zi, d)]

    z_exec = _mutate_zip(clean_zip, tmp_path / "bad_exec.zip", _make_exec)

    for zp in (z_pyc, z_sh, z_exec):
        proc = subprocess.run(
            [sys.executable, str(val_script), str(zp), "--offline"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0, f"Validator failed to reject {zp.name}"


@pytest.mark.tier2
def test_t2_f18_04_validator_rejects_missing_license_experimental_true_and_supports_qt6(
    tmp_path: Path,
) -> None:
    clean_zip = _build_clean_release_zip(tmp_path)
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    env = build_isolated_subprocess_env(tmp_path)

    z_nolic = _mutate_zip(
        clean_zip,
        tmp_path / "no_license.zip",
        lambda zi, d: [] if zi.filename.endswith("/LICENSE") else [(zi, d)],
    )

    def _exp_true(zi: zipfile.ZipInfo, d: bytes):
        if zi.filename.endswith("/metadata.txt"):
            txt = d.decode("utf-8").replace("experimental=False", "experimental=True")
            return [(zi, txt.encode("utf-8"))]
        return [(zi, d)]

    z_exp = _mutate_zip(clean_zip, tmp_path / "exp_true.zip", _exp_true)

    def _qt6_key(zi: zipfile.ZipInfo, d: bytes):
        if zi.filename.endswith("/metadata.txt"):
            txt = d.decode("utf-8") + "\nsupportsQt6=True\n"
            return [(zi, txt.encode("utf-8"))]
        return [(zi, d)]

    z_qt6 = _mutate_zip(clean_zip, tmp_path / "supports_qt6.zip", _qt6_key)

    for zp in (z_nolic, z_exp, z_qt6):
        proc = subprocess.run(
            [sys.executable, str(val_script), str(zp), "--offline"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0, f"Validator failed to reject {zp.name}"


@pytest.mark.tier2
def test_t2_f18_05_validator_rejects_missing_homepage_svg_icon_and_slash_in_author(
    tmp_path: Path,
) -> None:
    clean_zip = _build_clean_release_zip(tmp_path)
    val_script = resolve_cli_script("scripts/validate_qgis_repo_compliance.py")
    env = build_isolated_subprocess_env(tmp_path)

    def _drop_homepage(zi: zipfile.ZipInfo, d: bytes):
        if zi.filename.endswith("/metadata.txt"):
            lines = [ln for ln in d.decode("utf-8").splitlines() if not ln.startswith("homepage=")]
            return [(zi, ("\n".join(lines) + "\n").encode("utf-8"))]
        return [(zi, d)]

    def _svg_icon(zi: zipfile.ZipInfo, d: bytes):
        if zi.filename.endswith("/metadata.txt"):
            txt = re.sub(r"^icon=.*$", "icon=assets/bch_icon.svg", d.decode("utf-8"), flags=re.M)
            return [(zi, txt.encode("utf-8"))]
        return [(zi, d)]

    def _slash_author(zi: zipfile.ZipInfo, d: bytes):
        if zi.filename.endswith("/metadata.txt"):
            txt = re.sub(r"^author=.*$", "author=Behzad / DIST", d.decode("utf-8"), flags=re.M)
            return [(zi, txt.encode("utf-8"))]
        return [(zi, d)]

    for idx, fn in enumerate((_drop_homepage, _svg_icon, _slash_author)):
        zp = _mutate_zip(clean_zip, tmp_path / f"bad_meta_{idx}.zip", fn)
        proc = subprocess.run(
            [sys.executable, str(val_script), str(zp), "--offline"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0, f"Validator failed to reject bad_meta_{idx}.zip"


@pytest.mark.tier2
def test_t2_f18_06_stock_qgis_subprocess_scipy_none_and_matplotlib_none_full_smoke(
    tmp_path: Path,
) -> None:
    clean_zip = _build_clean_release_zip(tmp_path)
    unzip_dir = tmp_path / "stock_plugins"
    with zipfile.ZipFile(clean_zip, "r") as zf:
        zf.extractall(unzip_dir)

    camp = build_collinear_walk(duration_s=180, fix_step_s=30, measure_step_s=15)
    m_csv = write_plume_measures_csv(tmp_path / "m.csv", camp.measure_epochs)
    p_csv = write_plume_positions_csv(tmp_path / "p.csv", camp.sparse_fixes)
    svg_out = tmp_path / "stock_smoke.svg"

    env = build_isolated_subprocess_env(
        tmp_path,
        extra_pythonpath=[str(unzip_dir), str(Path(__file__).resolve().parents[2])],
        include_workspace=False,
    )
    code = f"""
import importlib.abc, inspect, sys
from pathlib import Path

BLOCKED = ("scipy", "matplotlib", "pylab", "mpl_toolkits", "networkx", "shapely", "pyproj")
class _StockBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == b or fullname.startswith(b + ".") for b in BLOCKED):
            raise ModuleNotFoundError(f"Stock-QGIS blocked {{fullname}}")
        return None

sys.meta_path.insert(0, _StockBlocker())
unzip_root = Path({str(unzip_dir)!r}).resolve()
sys.path.insert(0, str(unzip_root))

import environmental_data_interpolator as edi
assert Path(inspect.getfile(edi)).resolve().is_relative_to(unzip_root), (
    f"Loaded from {{inspect.getfile(edi)}} instead of {{unzip_root}}"
)

from e2e_tests.conftest import (
    ensure_qgis_app,
    invoke_cross_validator,
    invoke_merge,
    load_public_api,
    resolve_charts_api,
    resolve_core_io,
)
from e2e_tests.helpers.qgis_iface_stub import StubQgisInterface

ensure_qgis_app()
iface = StubQgisInterface()
class_factory = load_public_api("", "classFactory")
plugin = class_factory(iface)
plugin.initGui()

load_m, load_p, _, _ = resolve_core_io()
m_list, fields, _ = load_m(Path({str(m_csv)!r}))
p_list = load_p(Path({str(p_csv)!r}))
res = invoke_merge(m_list, p_list, fields)
assert len(res.records) == 13 and res.diagnostics.unresolved_count == 0

cv = invoke_cross_validator(p_list, holdout_modes=["loocv"])
assert cv.best_median_error_m < 20.0

_, _, export_chart, _ = resolve_charts_api()
export_chart(res, Path({str(svg_out)!r}), kind="timeseries", field_name="pm 2.5 (ug/m3)", fmt="svg")

plugin.unload()
iface.teardown()
for b in ("scipy", "matplotlib", "networkx", "shapely", "pyproj"):
    assert b not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"Stock-QGIS full smoke failed:\n{proc.stderr}\n{proc.stdout}"
    verify_svg(svg_out, min_primitives=5)
