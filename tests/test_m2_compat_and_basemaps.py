# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""M2 Unit & Integration Tests: QGIS 3.28-4.x Compatibility, Layer Liveness & Basemaps (F11, F13)."""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import sqlite3
import stat
import sys

from osgeo import gdal
import pytest
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsMapRendererSequentialJob,
    QgsMapSettings,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
    QgsVectorLayer,
)
from qgis.PyQt import sip
from qgis.PyQt.QtCore import QMetaType, QSize, QVariant
from qgis.PyQt.QtGui import QAction as GuiQAction, QColor

from environmental_data_interpolator.cartography import (
    BASEMAP_PRESETS,
    BasemapManager,
    QAction,
    add_or_activate_basemap,
    coerce_qgs_attribute,
    get_basemap_attribution,
    is_layer_alive,
    is_project_alive,
    make_qgs_field,
    normalize_field_kind,
    resolve_safe_export_dir,
    save_layer_default_style,
)
from environmental_data_interpolator.cartography import compat as compat_mod

PKG_ROOT = Path(__file__).resolve().parents[1] / "environmental_data_interpolator"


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


def test_make_qgs_field_cross_version_and_type_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    assert QAction is GuiQAction

    # Builtin types (bool MUST precede int!) and string aliases
    assert normalize_field_kind(bool) == "bool"
    assert normalize_field_kind(int) == "int"
    assert normalize_field_kind(float) == "double"
    assert normalize_field_kind(str) == "string"
    assert normalize_field_kind("BIGINT") == "longlong"
    assert normalize_field_kind("Float64") == "double"
    assert normalize_field_kind("VARCHAR") == "string"
    assert normalize_field_kind("boolean") == "bool"
    assert normalize_field_kind(QVariant.Double) == "double"
    assert normalize_field_kind(QMetaType.Type.LongLong) == "longlong"

    # Live QGIS 3.34.4 (< 33800) constructor path
    f_str = make_qgs_field("station_name", "string")
    f_int = make_qgs_field("confidence_score", "int")
    f_i64 = make_qgs_field("epoch_ns", "longlong")
    f_dbl = make_qgs_field("pm 2.5 (ug/m3)", "double")
    f_bol = make_qgs_field("is_outlier", bool)

    assert f_str.name() == "station_name" and not f_str.isNumeric()
    assert f_int.isNumeric()
    assert f_i64.isNumeric()
    assert f_dbl.isNumeric() and f_dbl.type() == QVariant.Double
    assert f_bol.type() == QVariant.Bool

    # Verify >= 33800 QMetaType.Type branch is invoked cleanly when QGIS_VERSION_INT >= 33800
    captured_calls: list[tuple[str, object]] = []

    def _fake_qgs_field(fname: str, qtype: object) -> object:
        captured_calls.append((fname, qtype))
        return ("mock_field", fname, qtype)

    monkeypatch.setattr(Qgis, "QGIS_VERSION_INT", 33800)
    monkeypatch.setattr(compat_mod, "QgsField", _fake_qgs_field)
    res_dbl = compat_mod.make_qgs_field("no2_ppb", "double")
    res_str = compat_mod.make_qgs_field("regime", "string")
    assert res_dbl == ("mock_field", "no2_ppb", QMetaType.Type.Double)
    assert res_str == ("mock_field", "regime", QMetaType.Type.QString)
    assert len(captured_calls) == 2

    with pytest.raises(ValueError, match="non-empty"):
        compat_mod.make_qgs_field("", "string")
    with pytest.raises(ValueError, match="non-empty"):
        compat_mod.make_qgs_field("   ", "string")
    assert normalize_field_kind("complex128") == "string"
    assert normalize_field_kind(None) == "string"


def test_make_qgs_field_unknown_and_none_kind_fallback_to_string(monkeypatch: pytest.MonkeyPatch) -> None:
    logged_messages: list[tuple[str, str, int]] = []

    def _on_msg(message: str, tag: str, level: int) -> None:
        logged_messages.append((message, tag, int(level)))

    msg_log = QgsApplication.messageLog()
    msg_log.messageReceived.connect(_on_msg)
    try:
        f_unknown = make_qgs_field("probe_col", "unknown_custom_type")
        f_none = make_qgs_field("probe_none", None)
        f_obj = make_qgs_field("probe_obj", object())

        assert f_unknown.name() == "probe_col"
        assert f_unknown.type() == QVariant.String
        assert not f_unknown.isNumeric()
        assert f_none.type() == QVariant.String
        assert f_obj.type() == QVariant.String
        assert any("falling back to 'string'" in m[0] for m in logged_messages)

        # Also verify >= 33800 QMetaType.Type.QString fallback
        captured: list[tuple[str, object]] = []

        def _capture_field(fname: str, qtype: object) -> object:
            captured.append((fname, qtype))
            return ("qmt_fallback", fname, qtype)

        monkeypatch.setattr(Qgis, "QGIS_VERSION_INT", 33800)
        monkeypatch.setattr(compat_mod, "QgsField", _capture_field)
        assert compat_mod.make_qgs_field("custom_col", "unrecognized_sql_type") == (
            "qmt_fallback",
            "custom_col",
            QMetaType.Type.QString,
        )
        assert compat_mod.make_qgs_field("null_kind_col", None) == (
            "qmt_fallback",
            "null_kind_col",
            QMetaType.Type.QString,
        )

        with pytest.raises(ValueError, match="non-empty"):
            compat_mod.make_qgs_field(None, "string")  # type: ignore[arg-type]
    finally:
        msg_log.messageReceived.disconnect(_on_msg)


def test_is_layer_alive_deleted_cpp_wrapper_and_project_checks() -> None:
    proj_a = QgsProject()
    proj_b = QgsProject()
    try:
        assert is_layer_alive(None) is False
        assert is_layer_alive(True) is False
        assert is_layer_alive("not_a_layer") is False

        invalid_lyr = QgsVectorLayer("InvalidProviderURI", "bad", "ogr")
        assert is_layer_alive(invalid_lyr) is False

        mem_lyr = QgsVectorLayer("Point?crs=EPSG:4326", "pts", "memory")
        assert is_layer_alive(mem_lyr) is True
        assert is_layer_alive(mem_lyr, proj_a) is False

        proj_a.addMapLayer(mem_lyr)
        assert is_layer_alive(mem_lyr, proj_a) is True
        assert is_layer_alive(mem_lyr, proj_b) is False

        # Removing from project immediately deletes the C++ QgsVectorLayer object
        proj_a.removeMapLayer(mem_lyr.id())
        assert sip.isdeleted(mem_lyr) is True
        assert is_layer_alive(mem_lyr) is False
        assert is_layer_alive(mem_lyr, proj_a) is False
    finally:
        proj_a.clear()
        proj_b.clear()


def test_resolve_safe_export_dir_blocks_plugin_dir_and_symlinks(tmp_path: Path) -> None:
    fake_plugin = tmp_path / "installed_plugin"
    (fake_plugin / "sample").mkdir(parents=True)
    sample_csv = fake_plugin / "sample" / "measures.csv"
    sample_csv.write_text("ts,pm25\n1,12.5\n", encoding="utf-8")

    user_out = tmp_path / "user_exports"
    user_out.mkdir()
    proj_home = tmp_path / "qgis_project_home"
    proj_home.mkdir()

    # Symlink outside plugin_dir pointing INSIDE plugin_dir/sample (V9 bypass attempt)
    sneaky_link = tmp_path / "sneaky_sample_link"
    sneaky_link.symlink_to(fake_plugin / "sample", target_is_directory=True)

    proj = QgsProject()
    try:
        proj.setPresetHomePath(str(proj_home))

        # Valid external file & directory paths pass through
        assert resolve_safe_export_dir(user_out / "map.pdf", fake_plugin, proj) == user_out.resolve()
        assert resolve_safe_export_dir(user_out, fake_plugin, proj) == user_out.resolve()

        # Paths inside plugin_dir (raw or symlinked) redirect to project.homePath()
        assert resolve_safe_export_dir(sample_csv, fake_plugin, proj) == proj_home.resolve()
        assert resolve_safe_export_dir(fake_plugin, fake_plugin, proj) == proj_home.resolve()
        assert resolve_safe_export_dir(sneaky_link / "out.gpkg", fake_plugin, proj) == proj_home.resolve()
        assert resolve_safe_export_dir("", fake_plugin, proj) == proj_home.resolve()
        assert resolve_safe_export_dir("TEMPORARY_OUTPUT", fake_plugin, proj) == proj_home.resolve()

        # If project.homePath() itself points inside plugin_dir, fall back to Path.home()
        proj.setPresetHomePath(str(fake_plugin / "sample"))
        safe_fallback = resolve_safe_export_dir(sample_csv, fake_plugin, proj)
        assert safe_fallback == Path.home().resolve()
        assert not safe_fallback.is_relative_to(fake_plugin.resolve())
    finally:
        proj.clear()


def test_coerce_qgs_attribute_preserves_float_precision_and_handles_nulls() -> None:
    assert coerce_qgs_attribute(14.875, "double") == pytest.approx(14.875)
    assert coerce_qgs_attribute("14.875", "double") == pytest.approx(14.875)
    assert coerce_qgs_attribute(math.nan, "double") is None
    assert coerce_qgs_attribute(math.inf, "double") is None
    assert coerce_qgs_attribute("", "double") is None
    assert coerce_qgs_attribute(True, "double") is None

    assert coerce_qgs_attribute("42", "int") == 42
    assert coerce_qgs_attribute(5_000_000_000, "longlong") == 5_000_000_000
    assert coerce_qgs_attribute("true", "bool") is True
    assert coerce_qgs_attribute("0", "bool") is False
    assert coerce_qgs_attribute(None, "string") is None
    assert coerce_qgs_attribute("", "string") == ""


def test_basemap_presets_compliance_layer_tree_and_raster_pipe_filters(tmp_path: Path) -> None:
    assert len(BASEMAP_PRESETS) == 9
    assert BASEMAP_PRESETS[0] == "Positron Light (OSM Street-Level)"
    assert BASEMAP_PRESETS[1] == "Dark Matter (OSM Street-Level Dark)"
    assert BASEMAP_PRESETS[-1] == "Offline Clean Graticule"

    basemaps_src = (PKG_ROOT / "cartography" / "basemaps.py").read_text(encoding="utf-8")
    for forbidden in ("mt1.google.com", "cartocdn.com", "zmax=22"):
        assert forbidden not in basemaps_src

    proj = QgsProject()
    try:
        # Pre-populate a trajectory group so we verify Basemaps is placed at the BOTTOM
        top_grp = proj.layerTreeRoot().insertGroup(0, "Environmental Trajectory")
        mem_pts = QgsVectorLayer("Point?crs=EPSG:4326", "Sensor Measurements", "memory")
        proj.addMapLayer(mem_pts, False)
        top_grp.addLayer(mem_pts)

        # Offline mode creates zero raster layers and performs zero network I/O
        offline_rl = add_or_activate_basemap(proj, "Offline Clean Graticule")
        assert offline_rl is None
        assert len([lyr for lyr in proj.mapLayers().values() if isinstance(lyr, QgsRasterLayer)]) == 0
        assert "Offline" in get_basemap_attribution("Offline Clean Graticule")

        # Activate Positron Light via class & instance methods
        mgr = BasemapManager()
        rl_pos = mgr.add_or_activate_basemap(proj, "Positron Light (OSM Street-Level)")
        assert rl_pos is not None and rl_pos.isValid()
        assert "zmax=19" in rl_pos.source()

        # Verify bottom group placement
        root_names = [child.name() for child in proj.layerTreeRoot().children()]
        assert root_names == ["Environmental Trajectory", "Basemaps"]

        # Verify Positron raster-pipe filters
        hs_pos = rl_pos.pipe().hueSaturationFilter()
        bc_pos = rl_pos.pipe().brightnessFilter()
        assert hs_pos.invertColors() is False
        assert hs_pos.saturation() == -85
        assert bc_pos.brightness() == 38
        assert bc_pos.contrast() == -12

        # Verify cross-version attribution storage & lookup
        expected_osm = "© OpenStreetMap contributors (ODbL)"
        assert rl_pos.customProperty("attribution") == expected_osm
        assert expected_osm in rl_pos.metadata().rights()
        assert BasemapManager.get_active_basemap_attribution(proj) == expected_osm

        # Re-activating the same preset reuses the exact layer without duplication
        rl_pos_again = BasemapManager.add_or_activate_basemap(proj, "Positron Light")
        assert rl_pos_again is rl_pos

        # Switch to Dark Matter -> Positron unchecked, Dark Matter checked
        rl_dark = add_or_activate_basemap(proj, "Dark Matter (OSM Street-Level Dark)")
        assert rl_dark is not None and rl_dark.isValid() and rl_dark is not rl_pos
        hs_dark = rl_dark.pipe().hueSaturationFilter()
        assert hs_dark.invertColors() is True
        assert hs_dark.colorizeOn() is True
        assert hs_dark.saturation() == -78

        bgroup = proj.layerTreeRoot().findGroup("Basemaps")
        vis_map = {n.layer().name(): n.isVisible() for n in bgroup.findLayers()}
        assert vis_map["Positron Light (OSM Street-Level)"] is False
        assert vis_map["Dark Matter (OSM Street-Level Dark)"] is True

        # Verify remaining 6 web presets initialize validly with compliant zmax <= 19
        for preset in BASEMAP_PRESETS[2:-1]:
            rl = BasemapManager.add_or_activate_basemap(proj, preset)
            assert rl is not None and rl.isValid()
            assert "zmax=22" not in rl.source()
            assert len(get_basemap_attribution(preset)) > 10

        # Switching back to Offline Clean Graticule unchecks all basemaps cleanly
        assert BasemapManager.add_or_activate_basemap(proj, "offline") is None
        assert bgroup.isVisible() is False

        with pytest.raises(ValueError, match="Unknown basemap preset"):
            BasemapManager.add_or_activate_basemap(proj, "Google Scraped Tiles")

        # Render a local GeoTIFF swatch through the exact Positron & Dark Matter filters
        tif_path = tmp_path / "osm_swatch.tif"
        drv = gdal.GetDriverByName("GTiff")
        ds = drv.Create(str(tif_path), 16, 16, 3, gdal.GDT_Byte)
        ds.SetGeoTransform((7.68, 0.001, 0.0, 45.08, 0.0, -0.001))
        ds.SetProjection(QgsCoordinateReferenceSystem.fromEpsgId(4326).toWkt())
        # Typical OSM highway peach-orange (#f9b29c)
        for band_idx, val in ((1, 249), (2, 178), (3, 156)):
            ds.GetRasterBand(band_idx).Fill(val)
        ds.FlushCache()
        ds = None

        swatch_pos = QgsRasterLayer(str(tif_path), "swatch_pos", "gdal")
        swatch_pos.pipe().hueSaturationFilter().setSaturation(-85)
        swatch_pos.pipe().brightnessFilter().setBrightness(38)
        swatch_pos.pipe().brightnessFilter().setContrast(-12)

        swatch_dark = QgsRasterLayer(str(tif_path), "swatch_dark", "gdal")
        swatch_dark.pipe().hueSaturationFilter().setInvertColors(True)
        swatch_dark.pipe().hueSaturationFilter().setColorizeOn(True)
        swatch_dark.pipe().hueSaturationFilter().setColorizeColor(QColor("#1e293b"))
        swatch_dark.pipe().hueSaturationFilter().setColorizeStrength(22)
        swatch_dark.pipe().hueSaturationFilter().setSaturation(-78)
        swatch_dark.pipe().brightnessFilter().setBrightness(10)
        swatch_dark.pipe().brightnessFilter().setContrast(-8)

        def _render_center_luma(r_lyr: QgsRasterLayer) -> float:
            ms = QgsMapSettings()
            ms.setLayers([r_lyr])
            ms.setDestinationCrs(QgsCoordinateReferenceSystem.fromEpsgId(4326))
            ms.setExtent(QgsRectangle(7.68, 45.064, 7.696, 45.08))
            ms.setOutputSize(QSize(32, 32))
            job = QgsMapRendererSequentialJob(ms)
            job.start()
            job.waitForFinished()
            img = job.renderedImage()
            c = img.pixelColor(16, 16)
            return 0.2126 * c.red() + 0.7152 * c.green() + 0.0722 * c.blue()

        assert _render_center_luma(swatch_pos) > 205.0
        assert _render_center_luma(swatch_dark) < 75.0
    finally:
        proj.clear()


def test_save_layer_default_style_resets_wal_to_delete_and_reloads_ogr_handles(tmp_path: Path) -> None:
    from qgis.core import QgsCoordinateTransformContext, QgsFeature, QgsGeometry, QgsPointXY, QgsVectorFileWriter

    gpkg_path = tmp_path / "wal_check.gpkg"
    mem_a = QgsVectorLayer("Point?crs=EPSG:4326", "Layer A", "memory")
    mem_a.dataProvider().addAttributes([make_qgs_field("val", "double")])
    mem_a.updateFields()
    fa = QgsFeature(mem_a.fields())
    fa.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(7.68, 45.07)))
    fa.setAttributes([12.5])
    mem_a.dataProvider().addFeatures([fa])

    mem_b = QgsVectorLayer("Point?crs=EPSG:4326", "Layer B", "memory")
    mem_b.dataProvider().addAttributes([make_qgs_field("val", "double")])
    mem_b.updateFields()
    fb = QgsFeature(mem_b.fields())
    fb.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(7.69, 45.08)))
    fb.setAttributes([24.0])
    mem_b.dataProvider().addFeatures([fb])

    ctx = QgsCoordinateTransformContext()
    for idx, (tname, mlyr) in enumerate((("layer_a", mem_a), ("layer_b", mem_b))):
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = "GPKG"
        opts.layerName = tname
        opts.actionOnExistingFile = (
            QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteFile
            if idx == 0
            else QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteLayer
        )
        err, msg, *_ = QgsVectorFileWriter.writeAsVectorFormatV3(mlyr, str(gpkg_path), ctx, opts)
        assert err == QgsVectorFileWriter.WriterError.NoError, msg

    proj_inst = QgsProject.instance()
    ogr_a = QgsVectorLayer(f"{gpkg_path}|layername=layer_a", "Layer A", "ogr")
    ogr_b = QgsVectorLayer(f"{gpkg_path}|layername=layer_b", "Layer B", "ogr")
    proj_inst.addMapLayer(ogr_a)
    proj_inst.addMapLayer(ogr_b)
    try:
        assert save_layer_default_style(ogr_a) is True
        assert len(list(ogr_a.getFeatures())) == 1
        assert len(list(ogr_b.getFeatures())) == 1

        conn = sqlite3.connect(str(gpkg_path))
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            conn.close()
        assert str(mode).lower() == "delete"
        assert not Path(f"{gpkg_path}-wal").exists()
    finally:
        proj_inst.removeMapLayers([ogr_a.id(), ogr_b.id()])


def test_is_project_alive_guards_across_compat_and_basemaps(tmp_path: Path) -> None:
    fake_plugin = tmp_path / "plugin_pkg"
    (fake_plugin / "sample").mkdir(parents=True)
    mem_lyr = QgsVectorLayer("Point?crs=EPSG:4326", "not_a_project", "memory")

    live_proj = QgsProject()
    assert is_project_alive(live_proj) is True
    live_proj.clear()

    dead_proj = QgsProject()
    sip.delete(dead_proj)
    assert is_project_alive(dead_proj) is False

    invalid_projects: list[object] = [
        None,
        False,
        True,
        0,
        "str",
        object(),
        mem_lyr,
        dead_proj,
    ]
    try:
        for bad_proj in invalid_projects:
            assert is_project_alive(bad_proj) is False
            expected_layer_alive = bad_proj is None
            assert is_layer_alive(mem_lyr, bad_proj) is expected_layer_alive  # type: ignore[arg-type]

            safe_dir = resolve_safe_export_dir(
                fake_plugin / "sample" / "out.pdf",
                fake_plugin,
                project=bad_proj,  # type: ignore[arg-type]
            )
            assert isinstance(safe_dir, Path)
            assert not safe_dir.is_relative_to(fake_plugin.resolve())

            rl_pos = add_or_activate_basemap(
                bad_proj,  # type: ignore[arg-type]
                "Positron Light (OSM Street-Level)",
            )
            assert rl_pos is not None and rl_pos.isValid()

            assert add_or_activate_basemap(
                bad_proj,  # type: ignore[arg-type]
                "Offline Clean Graticule",
            ) is None

            attr = BasemapManager.get_active_basemap_attribution(bad_proj)  # type: ignore[arg-type]
            assert "Offline" in attr
    finally:
        QgsProject.instance().clear()


def test_cartography_bandit_74_and_qt_hygiene_zero_violations() -> None:
    forbidden_imports: dict[str, str] = {
        "urllib.request": "B310",
        "six.moves.urllib": "B310",
        "random": "B311",
        "telnetlib": "B401",
        "ftplib": "B402",
        "pickle": "B403",
        "cPickle": "B403",
        "dill": "B403",
        "shelve": "B403",
        "marshal": "B302",
        "xml.etree": "B405",
        "xml.sax": "B406",
        "xml.dom": "B407",
        "xml.expat": "B405",
        "lxml": "B320",
        "subprocess": "B603",
        "commands": "B605",
        "popen2": "B605",
        "Crypto": "B413",
        "Cryptodome": "B413",
        "mako": "B702",
        "scipy": "STOCK_QGIS_NO_SCIPY",
        "matplotlib": "STOCK_QGIS_NO_MPL",
        "PyQt5": "QT6_COMPAT_NO_PYQT5",
        "PyQt6": "QT6_COMPAT_USE_QGIS_PYQT",
    }
    forbidden_calls: dict[str, str] = {
        "eval": "B307",
        "exec": "B102",
        "urlopen": "B310",
        "urlretrieve": "B310",
        "URLopener": "B310",
        "FancyURLopener": "B310",
        "mktemp": "B306",
        "mark_safe": "B308",
        "Markup": "B704",
        "extractall": "B202",
        "setRequestPreprocessor": "SIP_SEGFAULT_GUARD",
    }
    secret_tokens = ("password", "passwd", "secret", "api_key", "auth_token", "access_token")
    bidi_chars = frozenset(
        {"\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2066", "\u2067", "\u2068", "\u2069"}
    )
    tmp_prefixes = ("/" + "tmp", "/var/" + "tmp", "/" + "dev/shm")

    def _scan_source(raw_text: str, label: str) -> list[str]:
        issues: list[str] = []
        for idx, ch in enumerate(raw_text):
            if ch in bidi_chars:
                issues.append(f"{label}:char {idx}: B613 bidi control char")

        tree = ast.parse(raw_text, filename=label)
        for node in ast.walk(tree):
            lineno = getattr(node, "lineno", 0)
            if isinstance(node, ast.Assert):
                issues.append(f"{label}:{lineno}: B101 assert statement")

            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    issues.append(f"{label}:{lineno}: B110 bare except")
                non_doc = [
                    stmt
                    for stmt in node.body
                    if not (
                        isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)
                    )
                ]
                if len(non_doc) == 1 and isinstance(non_doc[0], ast.Pass):
                    issues.append(f"{label}:{lineno}: B110 try_except_pass")
                if len(non_doc) == 1 and isinstance(non_doc[0], ast.Continue):
                    issues.append(f"{label}:{lineno}: B112 try_except_continue")

            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix, code in forbidden_imports.items():
                        if alias.name == prefix or alias.name.startswith(prefix + "."):
                            issues.append(f"{label}:{lineno}: {code} import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for prefix, code in forbidden_imports.items():
                    if mod == prefix or mod.startswith(prefix + "."):
                        issues.append(f"{label}:{lineno}: {code} from-import '{mod}'")
                if mod == "qgis.PyQt.QtWidgets":
                    for alias in node.names:
                        if alias.name == "QAction":
                            issues.append(f"{label}:{lineno}: QT6 QAction from QtWidgets")

            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                sval = node.value
                for tpref in tmp_prefixes:
                    if sval == tpref or sval.startswith(tpref + "/"):
                        issues.append(f"{label}:{lineno}: B108 hardcoded temp path {sval!r}")
                if sval == "0.0.0.0":
                    issues.append(f"{label}:{lineno}: B104 bind all interfaces")

            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and node.value.value != ""
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and any(t in tgt.id.lower() for t in secret_tokens):
                        issues.append(f"{label}:{lineno}: B105 hardcoded secret '{tgt.id}'")

            if isinstance(node, ast.Call):
                fname = ""
                owner = ""
                if isinstance(node.func, ast.Name):
                    fname = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    fname = node.func.attr
                    if isinstance(node.func.value, ast.Name):
                        owner = node.func.value.id
                if fname in forbidden_calls:
                    issues.append(f"{label}:{lineno}: {forbidden_calls[fname]} call '{fname}'")
                if owner == "hashlib" and fname in {"md5", "sha1"}:
                    issues.append(f"{label}:{lineno}: B324 weak hash '{fname}'")
                if owner == "os" and (fname in {"system", "popen"} or fname.startswith(("spawn", "exec"))):
                    issues.append(f"{label}:{lineno}: B605 os.{fname}")
                if owner == "ssl" and fname == "_create_unverified_context":
                    issues.append(f"{label}:{lineno}: B323 unverified SSL")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        issues.append(f"{label}:{lineno}: B602 shell=True")
                    if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        issues.append(f"{label}:{lineno}: B501 verify=False")
        return issues

    # Counterfactual verification: prove scanner catches B101/B108/B110/B112/B310/B405/Qt6 issues
    assert any("B101" in v for v in _scan_source("assert 1 == 1\n", "cf_b101"))
    assert any("B108" in v for v in _scan_source("p = '/' + 'tmp'\nq = '/" + "tmp/a'\n", "cf_b108"))
    assert any("B110" in v for v in _scan_source("try:\n    f()\nexcept ValueError:\n    pass\n", "cf_b110"))
    b112_src = "for _ in x:\n    try:\n        f()\n    except QgsCsException:\n        continue\n"
    assert any("B112" in v for v in _scan_source(b112_src, "cf_b112"))
    assert any("B310" in v for v in _scan_source("import urllib.request\n", "cf_b310"))
    assert any("B405" in v for v in _scan_source("from xml.etree import ElementTree\n", "cf_b405"))
    assert any("QT6" in v for v in _scan_source("from qgis.PyQt.QtWidgets import QAction\n", "cf_qt6"))

    cart_dir = PKG_ROOT / "cartography"
    assert stat.S_IMODE(cart_dir.stat().st_mode) == 0o755
    py_files = sorted(cart_dir.glob("*.py"))
    assert [p.name for p in py_files] == [
        "__init__.py",
        "basemaps.py",
        "compat.py",
        "layers.py",
        "print_layout.py",
        "symbology.py",
    ]

    all_violations: list[str] = []
    for py_path in py_files:
        assert stat.S_IMODE(py_path.stat().st_mode) == 0o644, f"Expected 0644 on {py_path}"
        all_violations.extend(_scan_source(py_path.read_text(encoding="utf-8"), str(py_path)))
    assert all_violations == []
