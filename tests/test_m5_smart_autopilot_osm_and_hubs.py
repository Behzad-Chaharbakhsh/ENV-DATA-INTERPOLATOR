# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""M5 Tests: Smart AutoPilot, Auto OpenStreetMap Street Routing, Auto Regional CRS & Dwell Hubs."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading

import pytest
from qgis.core import (
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsGraduatedSymbolRenderer,
    QgsLayoutItemLabel,
    QgsLayoutItemMap,
    QgsProject,
)
from qgis.PyQt.QtCore import QSettings

from environmental_data_interpolator.cartography import (
    PrintLayoutComposer,
    build_trajectory_layers,
    summarize_stationary_hubs,
)
from environmental_data_interpolator.core import (
    EngineOptions,
    MeasureRecord,
    MergeEngine,
    OverpassStreetFetcher,
    PositionRecord,
    load_measures_csv,
    load_positions_file,
)
from environmental_data_interpolator.core import osm_fetcher as osm_mod
from environmental_data_interpolator.gui.dock_widget import EnvDataInterpolatorDock

PKG_ROOT = Path(__file__).resolve().parents[1] / "environmental_data_interpolator"
SAMPLE_DIR = PKG_ROOT / "sample"


def _ensure_qgis() -> QgsApplication:
    app = QgsApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        QgsApplication.setPrefixPath("/usr", True)
        app = QgsApplication([], True)
        app.initQgis()
        setattr(sys, "_edi_qgs_app", app)
    return app


_QGS = _ensure_qgis()


def test_auto_osm_overpass_street_routing_avoids_buildings_and_uses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "osm_cache"
    monkeypatch.setattr(osm_mod, "default_osm_cache_dir", lambda: cache_dir)
    request_counter = {"hits": 0}

    overpass_payload = {
        "version": 0.6,
        "elements": [
            {
                "type": "way",
                "id": 1001,
                "tags": {"highway": "residential", "name": "Via Roma"},
                "geometry": [
                    {"lon": 7.6800, "lat": 45.0700},
                    {"lon": 7.6800, "lat": 45.0720},
                ],
            },
            {
                "type": "way",
                "id": 1002,
                "tags": {"highway": "footway", "name": "Via Po"},
                "geometry": [
                    {"lon": 7.6800, "lat": 45.0720},
                    {"lon": 7.6830, "lat": 45.0720},
                ],
            },
        ],
    }
    encoded_body = json.dumps(overpass_payload).encode("utf-8")

    class _MockOverpassHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            request_counter["hits"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded_body)))
            self.end_headers()
            self.wfile.write(encoded_body)

        def log_message(self, _fmt: str, *_args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOverpassHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    base_t = 1_771_500_000.0
    positions = [
        PositionRecord(1, base_t, "2026-02-19 10:00:00", 45.0700, 7.6800, accuracy_m=4.0),
        PositionRecord(2, base_t + 240.0, "2026-02-19 10:04:00", 45.0720, 7.6830, accuracy_m=4.0),
    ]
    measures = [
        MeasureRecord(
            source_row=idx + 1,
            timestamp=base_t + idx * 30.0,
            datetime_utc=f"2026-02-19 10:{(idx * 30) // 60:02d}:{(idx * 30) % 60:02d}",
            values={"NO2 (ppb)": f"{20 + idx}"},
            numeric_values={"NO2 (ppb)": float(20 + idx)},
        )
        for idx in range(9)
    ]

    opts = EngineOptions(
        interpolation_method="auto_hybrid",
        smart_autopilot=True,
        auto_fetch_osm_streets=True,
        prefer_network=True,
        overpass_url=f"http://127.0.0.1:{port}/api/interpreter",
    )

    try:
        res1 = MergeEngine.merge(measures, positions, ["NO2 (ppb)"], options=opts)
    finally:
        server.shutdown()
        server.server_close()

    assert request_counter["hits"] == 1
    assert res1.diagnostics.resolved_count == 9
    assert res1.diagnostics.method_counts.get("hmm_local_network", 0) >= 6
    assert any("Downloaded OpenStreetMap" in m for m in res1.diagnostics.messages)

    # Every interpolated point MUST lie on Via Roma (lon=7.6800) or Via Po (lat=45.0720),
    # never cutting diagonally through the building block around (7.6815, 45.0710)!
    for rec in res1.records:
        assert rec.latitude is not None and rec.longitude is not None
        on_west_street = abs(float(rec.longitude) - 7.6800) < 1.5e-4
        on_north_street = abs(float(rec.latitude) - 45.0720) < 1.5e-4
        assert on_west_street or on_north_street, (
            f"Point ({rec.longitude}, {rec.latitude}) cut through building interior!"
        )

    # Second run with server shut down MUST hit persistent cache cleanly with 0 network calls
    assert OverpassStreetFetcher is not None
    res2 = MergeEngine.merge(measures, positions, ["NO2 (ppb)"], options=opts)
    assert res2.diagnostics.resolved_count == 9
    assert any("cached OpenStreetMap" in m for m in res2.diagnostics.messages)


def test_smart_autopilot_recovers_turin_extended_stays_and_stationary_hub_badges(
    tmp_path: Path,
) -> None:
    QgsProject.instance().clear()
    QgsProject.instance().setCrs(QgsCoordinateReferenceSystem.fromEpsgId(4326))
    settings = QSettings(str(tmp_path / "smart_v2.ini"), QSettings.Format.IniFormat)
    settings.setFallbacksEnabled(False)
    dock = EnvDataInterpolatorDock(object(), settings=settings)

    try:
        # Verify new v1.1.0 defaults: Smart AutoPilot ON, Auto OSM ON, Auto Regional CRS ON
        assert dock.merge_panel.smart_autopilot_check.isChecked() is True
        assert dock.merge_panel.manual_thresholds_widget.isVisible() is False
        assert dock.merge_panel.routing_combo.currentText() == (
            "Auto OpenStreetMap Streets (Recommended)"
        )
        assert dock.map_panel.set_project_crs_check.isChecked() is True

        # Disable live internet Overpass lookup in offline test sandbox
        dock.merge_panel.routing_combo.setCurrentText("Disabled")

        assert dock._load_sample_data() is True
        # Auto Regional CRS MUST immediately configure Turin UTM Zone 32N (EPSG:32632)!
        assert QgsProject.instance().crs().authid() == "EPSG:32632"

        measures, fields, _ = load_measures_csv(
            SAMPLE_DIR / "user_measures_20260219_20260226_1.csv"
        )
        positions = load_positions_file(SAMPLE_DIR / "user_positions_20260219_20260226_1.csv")
        opts = dock.build_engine_options()
        assert opts.smart_autopilot is True

        res = MergeEngine.merge(measures, positions, fields, options=opts)
        # Smart AutoPilot resolves ~5,226 records (vs. 1,854 previously) while keeping
        # genuine 18h / 6 km city-wide phone-off relocations honestly unresolved!
        assert res.diagnostics.resolved_count >= 5150
        assert res.diagnostics.unresolved_count >= 1800
        assert any(r.notes == "extended_stationary_dwell" for r in res.records)

        hubs = summarize_stationary_hubs(res, "NO2 (ppb)")
        assert len(hubs) >= 2
        assert hubs[0].record_count >= 2500

        bundle = build_trajectory_layers(
            result=res,
            project=QgsProject.instance(),
            surface_mode="dwell_hubs",
            target_field="NO2 (ppb)",
            cell_size_m=40.0,
        )
        assert bundle.points_layer is not None
        assert bundle.surface_layer is not None
        assert bundle.surface_layer.featureCount() >= len(hubs)
        assert isinstance(bundle.points_layer.renderer(), QgsGraduatedSymbolRenderer)
        assert bundle.points_layer.renderer().orderByEnabled() is True
        assert bundle.points_layer.labelsEnabled() is True
        assert int(bundle.points_layer.customProperty("edi/stationary_hub_count")) == len(hubs)

        layout = PrintLayoutComposer.build_publication_layout(
            project=QgsProject.instance(),
            bundle=bundle,
            result=res,
            field_name="NO2 (ppb)",
            page_size="A4",
            orientation="landscape",
        )
        maps = [it for it in layout.items() if isinstance(it, QgsLayoutItemMap)]
        labels = [it for it in layout.items() if isinstance(it, QgsLayoutItemLabel)]
        assert maps[0].crs().authid() == "EPSG:32632"
        label_blob = "\n".join(lbl.text() for lbl in labels)
        assert "Map CRS: EPSG:32632" in label_blob
        assert "UTM zone 32N" in label_blob
    finally:
        dock.cleanup()
        dock.deleteLater()
        QgsProject.instance().clear()


def test_zero_premature_meteotracker_mentions_in_user_facing_plugin_files() -> None:
    targets = [
        PKG_ROOT / "metadata.txt",
        PKG_ROOT / "README.md",
        PKG_ROOT / "gui" / "tabs" / "input_tab.py",
        PKG_ROOT / "gui" / "tabs" / "info_tab.py",
    ]
    for fpath in targets:
        txt = fpath.read_text(encoding="utf-8").lower()
        assert "meteotracker" not in txt, f"Found premature 'meteotracker' mention in {fpath}"


def test_uncertainty_layer_kept_but_hidden_by_default_and_clean_in_layout(
    tmp_path: Path,
) -> None:
    from environmental_data_interpolator.cartography import export_publication_map

    QgsProject.instance().clear()
    settings = QSettings(str(tmp_path / "unc_toggle.ini"), QSettings.Format.IniFormat)
    dock = EnvDataInterpolatorDock(object(), settings=settings)

    try:
        assert dock.layers_panel.show_uncertainty_check.isChecked() is False

        measures, fields, _ = load_measures_csv(
            SAMPLE_DIR / "user_measures_20260219_20260226_1.csv"
        )
        positions = load_positions_file(SAMPLE_DIR / "user_positions_20260219_20260226_1.csv")
        res = MergeEngine.merge(
            measures,
            positions,
            fields,
            options=EngineOptions(smart_autopilot=True, auto_fetch_osm_streets=False),
        )
        dock.merge_result = res

        bundle = dock.layers_panel.build_layers_bundle(surface_mode="dwell_hubs")
        assert bundle is not None
        assert bundle.uncertainty_layer is not None
        assert bundle.uncertainty_layer.featureCount() > 0

        # Layer MUST exist in QGIS Layer Tree, unchecked (hidden) by default
        unc_node = QgsProject.instance().layerTreeRoot().findLayer(bundle.uncertainty_layer.id())
        assert unc_node is not None
        assert unc_node.isVisible() is False

        svg_default = export_publication_map(
            project=QgsProject.instance(),
            bundle=bundle,
            result=res,
            output_path=tmp_path / "clean_default_no_ellipses.svg",
            fmt="svg",
            field_name="NO2 (ppb)",
            page_size="A4",
            orientation="landscape",
            dpi=150,
        )
        svg_default_txt = svg_default.read_text(encoding="utf-8")
        assert "95% Positional Uncertainty Ellipses" not in svg_default_txt

        # Toggling checkbox ON immediately checks the layer in QGIS and restores it to layout
        dock.layers_panel.show_uncertainty_check.setChecked(True)
        assert unc_node.isVisible() is True

        svg_shown = export_publication_map(
            project=QgsProject.instance(),
            bundle=bundle,
            result=res,
            output_path=tmp_path / "opt_in_with_ellipses.svg",
            fmt="svg",
            field_name="NO2 (ppb)",
            page_size="A4",
            orientation="landscape",
            dpi=150,
        )
        svg_shown_txt = svg_shown.read_text(encoding="utf-8")
        assert "95% Positional Uncertainty Ellipses" in svg_shown_txt
    finally:
        dock.cleanup()
        dock.deleteLater()
        QgsProject.instance().clear()


def test_dark_theme_contrast_html_summary_and_first_click_crs(tmp_path: Path) -> None:
    from qgis.PyQt.QtGui import QColor, QPalette

    QgsProject.instance().clear()
    QgsProject.instance().setCrs(QgsCoordinateReferenceSystem.fromEpsgId(4326))

    recorded_canvas_crs: list[str] = []

    class _MockCanvas:
        def setDestinationCrs(self, crs: QgsCoordinateReferenceSystem) -> None:  # noqa: N802
            recorded_canvas_crs.append(crs.authid())

        def setExtent(self, _rect: object) -> None:  # noqa: N802
            return None

        def refresh(self) -> None:
            return None

    class _MockIface:
        def __init__(self) -> None:
            self._canvas = _MockCanvas()

        def mapCanvas(self) -> _MockCanvas:  # noqa: N802
            return self._canvas

    settings = QSettings(str(tmp_path / "dark_ui.ini"), QSettings.Format.IniFormat)
    dock = EnvDataInterpolatorDock(_MockIface(), settings=settings)

    try:
        # 1. Simulate QGIS Night Mapping Dark Theme on dock & child browsers
        dark_pal = QPalette(dock.palette())
        dark_pal.setColor(QPalette.ColorRole.Window, QColor("#2b2b2b"))
        dark_pal.setColor(QPalette.ColorRole.Base, QColor("#1e1e1e"))
        dark_pal.setColor(QPalette.ColorRole.Text, QColor("#e2e8f0"))
        dock.setPalette(dark_pal)
        dock.info_panel.setPalette(dark_pal)
        dock.info_panel.about_browser.setPalette(dark_pal)
        dock.merge_panel.setPalette(dark_pal)
        dock.merge_panel.merge_summary_text.setPalette(dark_pal)
        dock.info_panel.refresh_theme_styles()
        dock.merge_panel.refresh_theme_styles()

        info_html = dock.info_panel.about_browser.toHtml().lower()
        assert "#1e293b" not in info_html
        assert "#e2e8f0" in info_html or "#2dd4bf" in info_html
        assert "#64748b" not in dock.merge_panel.osrm_privacy_label.text().lower()

        # 2. Verify GeoJSON combo displays self-explanatory labels while keeping canonical tokens
        assert dock.merge_panel.geojson_kind_combo.itemText(0) == "GeoJSON: Sensor Points"
        assert dock.merge_panel.geojson_kind_combo.itemData(0) == "points"
        assert dock.merge_panel.geojson_kind_combo.itemData(1) == "routes"
        assert dock.merge_panel.geojson_kind_combo.itemData(2) == "uncertainty"

        # 3. Verify duplicate legacy buttons are hidden and primary button is clear
        assert dock.layers_panel.build_layers_button.text() == "Add Trajectory Layers to Map"
        assert dock.layers_panel.add_points_button.isVisible() is False
        assert dock.layers_panel.add_routes_button.isVisible() is False

        # 4. Run merge on subset, verify HTML summary table & 1st-click CRS even if project was reset to 4326
        dock.merge_panel.routing_combo.setCurrentText("Disabled")
        assert dock._load_sample_data() is True
        dock.measure_records = dock.measure_records[:80]
        dock.position_records = dock.position_records[:50]
        res = dock.run_merge_sync()
        assert res is not None

        summary_html = dock.merge_panel.merge_summary_text.toHtml()
        summary_plain = dock.merge_panel.merge_summary_text.toPlainText()
        assert "<table" in summary_html.lower()
        assert "Input Data & Automatic Quality Cleaning" in summary_plain
        assert "How Sensor Locations Were Reconstructed" in summary_plain

        # Force project back to EPSG:4326 right before clicking Add Trajectory Layers to Map FIRST time
        QgsProject.instance().setCrs(QgsCoordinateReferenceSystem.fromEpsgId(4326))
        recorded_canvas_crs.clear()
        bundle = dock.layers_panel.build_layers_bundle()
        assert bundle is not None
        assert QgsProject.instance().crs().authid() == "EPSG:32632"
        assert "EPSG:32632" in recorded_canvas_crs
    finally:
        dock.cleanup()
        dock.deleteLater()
        QgsProject.instance().clear()


def test_cv_top_card_pollutant_default_status_card_and_hidpi_charts(tmp_path: Path) -> None:
    """Verify CV top card, primary pollutant default, rich Layer status card, and narrow-dock Charts."""
    from environmental_data_interpolator.gui.dock_widget import EnvDataInterpolatorDock

    QgsProject.instance().clear()
    settings = QSettings(str(tmp_path / "polish_ui.ini"), QSettings.Format.IniFormat)
    settings.setFallbacksEnabled(False)
    dock = EnvDataInterpolatorDock(object(), settings=settings)

    try:
        dock.merge_panel.routing_combo.setCurrentText("Disabled")
        assert dock._load_sample_data() is True
        dock.measure_records = dock.measure_records[:120]
        dock.position_records = dock.position_records[:70]
        res = dock.run_merge_sync()
        assert res is not None

        # 1. Target Attribute defaults to an actual pollutant (never stuck on 'confidence_score')
        active_sym_field = dock.layers_panel.symbology_combo.currentText()
        assert active_sym_field != "confidence_score"
        assert any(tok in active_sym_field.lower() for tok in ("no2", "pm", "voc"))
        assert dock.layers_panel.selected_surface_mode() == "dwell_hubs"

        # 2. Cross-Validation card renders ABOVE the Merge summary tables with plain-English note
        cv_rep = dock.run_cross_validation_sync()
        assert cv_rep is not None
        plain_summary = dock.merge_panel.merge_summary_text.toPlainText()
        cv_pos = plain_summary.find("Accuracy Check (Cross-Validation)")
        t1_pos = plain_summary.find("1. Input Data & Automatic Quality Cleaning")
        assert cv_pos != -1 and t1_pos != -1
        assert cv_pos < t1_pos

        # 3. Build layers -> duplicate KML unchecked when CSV positions present; status card populated
        bundle = dock.layers_panel.build_layers_bundle()
        assert bundle is not None
        if bundle.kml_layer is not None:
            kml_node = QgsProject.instance().layerTreeRoot().findLayer(bundle.kml_layer.id())
            assert kml_node is not None and kml_node.isVisible() is False
        status_html = dock.layers_panel.layers_log_text.toHtml()
        assert "<table" in status_html.lower()
        assert "EPSG:32632" in dock.layers_panel.layers_log_text.toPlainText()

        # 4. ChartsTab disables Pollutant combo on non-pollutant charts & renders cleanly at 420px width
        dock.charts_panel.set_chart_kind("timeseries")
        assert dock.charts_panel.chart_field_combo.isEnabled() is True
        dock.charts_panel.set_chart_kind("kinematics")
        assert dock.charts_panel.chart_field_combo.isEnabled() is False
        dock.charts_panel.refresh_chart()
        dock.charts_panel.resize(420, 560)
        assert dock.chart_view.has_data() is True
    finally:
        dock.cleanup()
        dock.deleteLater()
        QgsProject.instance().clear()
