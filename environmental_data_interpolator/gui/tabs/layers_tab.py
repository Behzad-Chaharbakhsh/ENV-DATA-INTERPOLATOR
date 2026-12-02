# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 2 ('QGIS'): 6-layer publication LayerBundle builder, GeoPackage persistence & symbology."""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsProject,
    QgsRectangle,
    QgsVectorLayer,
)
from qgis.PyQt import sip
from qgis.PyQt.QtCore import QEvent, QTimer
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ...cartography.compat import is_layer_alive, is_project_alive
from ...cartography.layers import LayerBundle, build_trajectory_layers
from ...cartography.symbology import (
    SUPPORTED_CLASSIFICATIONS,
    SUPPORTED_COLOR_RAMPS,
    apply_publication_symbology,
)
from ...core.tasks import (
    guard_gui_export_path,
    safe_qsettings_bool,
    safe_qsettings_int,
    safe_qsettings_str,
)
from ..widgets.branding import resolve_panel_theme

if TYPE_CHECKING:
    from ..dock_widget import EnvDataInterpolatorDock

SURFACE_MODE_ITEMS: tuple[tuple[str, str], ...] = (
    ("Stationary Dwell Hubs & Street Corridors", "dwell_hubs"),
    ("Spatial Hex Grid", "hex_grid"),
    ("Street Corridor Ribbon", "corridor_ribbon"),
    ("Dwell-Hub 2.5D Extruded Columns", "columns_25d"),
    ("None (No Exposure Surface)", "none"),
)

_CATEGORICAL_SYMBOLOGY_FIELDS: tuple[str, ...] = (
    "confidence_score",
    "regime",
    "location_method",
    "movement_mode",
)


def _pick_preferred_pollutant_field(numeric_fields: Sequence[str]) -> str:
    for col in numeric_fields:
        low = col.lower()
        if "aqi" not in low and any(
            k in low for k in ("pm 2.5", "pm2.5", "no2", "pm 10", "pm10", "voc", "pm 1")
        ):
            return col
    if numeric_fields:
        return numeric_fields[0]
    return "confidence_score"


class _StatusLogBrowser(QTextBrowser):
    """Theme-adaptive HTML status log browser preserving QPlainTextEdit.appendPlainText API."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self._entries: list[str] = []
        self._card_state: Optional[dict[str, object]] = None

    def set_card_state(self, state: dict[str, object]) -> None:
        self._card_state = dict(state)
        self.render_html()

    def appendPlainText(self, text: str) -> None:  # noqa: N802
        msg = str(text or "").strip()
        if msg:
            self._entries.append(msg)
            self._entries = self._entries[-6:]
        self.render_html()

    def clear(self) -> None:
        self._entries.clear()
        self._card_state = None
        super().clear()

    def render_html(self) -> None:
        if self._card_state is None and not self._entries:
            super().clear()
            return
        t = resolve_panel_theme(self, use_base_role=True)
        bdr = t["tbl_border"]
        font_stack = "'Segoe UI', Inter, Calibri, 'DejaVu Sans', sans-serif"
        parts: list[str] = [
            f"<div style=\"font-family:{font_stack}; font-size:7.8pt; "
            f"line-height:1.32; color:{t['text']};\">"
        ]
        if self._card_state is not None:
            st = self._card_state
            grp = html.escape(str(st.get("group_name", "Environmental Trajectory")))
            fld = html.escape(str(st.get("field", "")))
            ramp = html.escape(str(st.get("ramp", "Viridis")))
            crs_txt = html.escape(str(st.get("crs", "Auto Metric")))
            vis_list = [html.escape(str(x)) for x in st.get("visible_layers", [])]  # type: ignore[union-attr]
            hid_list = [html.escape(str(x)) for x in st.get("hidden_layers", [])]  # type: ignore[union-attr]
            parts.append(
                f"<div style='background-color:{t['banner_bg']}; color:{t['banner_fg']}; "
                "padding:4px 7px; border-radius:4px; margin-bottom:4px;'>"
                f"<b>&#10003; {grp}</b> &middot; "
                f"<span style='color:{t['banner_sub']};'>CRS: <b>{crs_txt}</b></span></div>"
                f"<table width='100%' cellspacing='0' cellpadding='0' style='border-collapse:collapse;'>"
                f"<tr><td style='padding:2px 5px; border:1px solid {bdr}; width:30%;'><b>Styled By</b></td>"
                f"<td style='padding:2px 5px; border:1px solid {bdr};'><b>{fld}</b> "
                f"<span style='color:{t['muted']};'>({ramp})</span></td></tr>"
                f"<tr style='background-color:{t['tbl_alt_bg']};'>"
                f"<td style='padding:2px 5px; border:1px solid {bdr};'><b>Visible ({len(vis_list)})</b></td>"
                f"<td style='padding:2px 5px; border:1px solid {bdr};'>"
                f"{', '.join(vis_list) if vis_list else 'None'}</td></tr>"
            )
            if hid_list:
                parts.append(
                    f"<tr><td style='padding:2px 5px; border:1px solid {bdr};'>"
                    f"<span style='color:{t['muted']};'>Optional Off</span></td>"
                    f"<td style='padding:2px 5px; border:1px solid {bdr}; color:{t['muted']};'>"
                    f"{', '.join(hid_list)}</td></tr>"
                )
            parts.append("</table>")
        if self._entries:
            recent = "<br/>".join(f"&bull; {html.escape(e)}" for e in reversed(self._entries[-3:]))
            parts.append(
                f"<div style='margin-top:4px; color:{t['muted']}; font-size:7.3pt;'>{recent}</div>"
            )
        parts.append("</div>")
        self.setHtml("".join(parts))


class LayersTab(QWidget):
    """Modular QGIS tab building the 6-layer hierarchy, GeoPackage styles, and color ramps."""

    def __init__(
        self,
        dock: "EnvDataInterpolatorDock",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.dock = dock
        self._user_selected_symbology_field: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        build_group = QGroupBox("QGIS Map Layers && GeoPackage Export", self)
        b_form = QFormLayout(build_group)
        b_form.setSpacing(7)

        self.surface_mode_combo = QComboBox(build_group)
        for label, code in SURFACE_MODE_ITEMS:
            self.surface_mode_combo.addItem(label, code)

        self.cell_size_spin = QDoubleSpinBox(build_group)
        self.cell_size_spin.setRange(10.0, 500.0)
        self.cell_size_spin.setDecimals(1)
        self.cell_size_spin.setSingleStep(5.0)
        self.cell_size_spin.setSuffix(" m")
        self.cell_size_spin.setValue(40.0)

        self.show_uncertainty_check = QCheckBox(
            "Show 95% uncertainty ellipses on map", build_group
        )
        self.show_uncertainty_check.setChecked(False)
        self.show_uncertainty_check.toggled.connect(self._on_uncertainty_visibility_toggled)

        self.gpkg_persist_check = QCheckBox(
            "Save layers && styles in GeoPackage (.gpkg)", build_group
        )
        self.gpkg_persist_check.setChecked(False)

        gpkg_row = QHBoxLayout()
        self.gpkg_path_edit = QLineEdit(build_group)
        self.gpkg_path_edit.setPlaceholderText("Optional output .gpkg path...")
        self.gpkg_browse_button = QPushButton("Browse", build_group)
        self.gpkg_browse_button.clicked.connect(self.browse_gpkg_path)
        gpkg_row.addWidget(self.gpkg_path_edit, 1)
        gpkg_row.addWidget(self.gpkg_browse_button, 0)

        b_form.addRow("Exposure Surface:", self.surface_mode_combo)
        b_form.addRow("Surface Cell / Width:", self.cell_size_spin)
        b_form.addRow("", self.show_uncertainty_check)
        b_form.addRow("", self.gpkg_persist_check)
        b_form.addRow("GeoPackage Path:", gpkg_row)

        self.build_layers_button = QPushButton("Add Trajectory Layers to Map", build_group)
        self.build_layers_button.setToolTip(
            "Adds the styled trajectory layer group (Sensor Measurements, GPS Anchors, "
            "Street Routes, Exposure Surface, and optional Uncertainty Ellipses) to QGIS "
            "and sets the regional metric CRS immediately."
        )
        self.create_columns_button = QPushButton("2.5D Columns", build_group)
        self.create_columns_button.setToolTip(
            "Switches Exposure Surface to 2.5D Extruded Columns and adds the layer group to QGIS."
        )
        self.add_points_button = QPushButton("Add Points Layer", build_group)
        self.add_points_button.setVisible(False)
        self.add_routes_button = QPushButton("Add Routes Layer", build_group)
        self.add_routes_button.setVisible(False)

        self.build_layers_button.clicked.connect(
            lambda _checked=False: self.build_layers_bundle()
        )
        self.create_columns_button.clicked.connect(
            lambda _checked=False: self.create_columns_layer()
        )
        self.add_points_button.clicked.connect(lambda _checked=False: self.add_points_layer())
        self.add_routes_button.clicked.connect(lambda _checked=False: self.add_routes_layer())
        b_form.addRow("Map Layers:", self.build_layers_button)

        btn_row2 = QHBoxLayout()
        self.export_gpkg_button = QPushButton("Export GeoPackage (.gpkg)", build_group)
        self.export_gpkg_button.setToolTip(
            "Save all trajectory layers and embedded QGIS styles into a single portable .gpkg file."
        )
        self.export_gpkg_button.clicked.connect(self.export_gpkg)
        btn_row2.addWidget(self.create_columns_button)
        btn_row2.addWidget(self.export_gpkg_button, 1)
        b_form.addRow("3D & Save:", btn_row2)

        layout.addWidget(build_group)

        sym_group = QGroupBox("Publication Symbology && Health Thresholds", self)
        s_form = QFormLayout(sym_group)
        s_form.setSpacing(7)

        self.symbology_combo = QComboBox(sym_group)
        self.symbology_combo.addItems(list(_CATEGORICAL_SYMBOLOGY_FIELDS))
        self.symbology_combo.activated.connect(self._on_user_symbology_selected)

        self.color_ramp_combo = QComboBox(sym_group)
        self.color_ramp_combo.addItems(list(SUPPORTED_COLOR_RAMPS))

        self.classification_combo = QComboBox(sym_group)
        self.classification_combo.addItems(list(SUPPORTED_CLASSIFICATIONS))

        self.class_count_spin = QSpinBox(sym_group)
        self.class_count_spin.setRange(3, 10)
        self.class_count_spin.setValue(7)

        self.who_bands_check = QCheckBox(
            "Use WHO 2021 / EU AQI health bands", sym_group
        )
        self.who_bands_check.setChecked(False)

        self.apply_symbology_button = QPushButton("Apply Symbology", sym_group)
        self.apply_symbology_button.setEnabled(False)
        self.apply_symbology_button.clicked.connect(lambda _checked=False: self.apply_symbology())

        s_form.addRow("Target Attribute:", self.symbology_combo)
        s_form.addRow("Color Ramp:", self.color_ramp_combo)
        s_form.addRow("Classification:", self.classification_combo)
        s_form.addRow("Class Count:", self.class_count_spin)
        s_form.addRow("", self.who_bands_check)
        s_form.addRow("", self.apply_symbology_button)
        layout.addWidget(sym_group)

        log_group = QGroupBox("Cartography && Layer Status", self)
        log_layout = QVBoxLayout(log_group)
        self.layers_log_text = _StatusLogBrowser(log_group)
        self.layers_log_text.setMinimumHeight(110)
        self.layers_log_text.setPlaceholderText(
            "Click 'Add Trajectory Layers to Map' after running Merge to view active map layers, "
            "CRS, and pollutant color styling here."
        )
        log_layout.addWidget(self.layers_log_text)
        layout.addWidget(log_group, 1)

    def _on_user_symbology_selected(self, _idx: int = 0) -> None:
        self._user_selected_symbology_field = True

    def changeEvent(self, event: Optional[QEvent]) -> None:  # noqa: N802
        """Re-render status card when QGIS UI palette changes."""
        super().changeEvent(event)
        if event is not None and event.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.StyleChange,
        ):
            self.layers_log_text.render_html()

    def selected_surface_mode(self) -> str:
        """Return canonical surface mode token."""
        data = self.surface_mode_combo.currentData()
        return str(data) if isinstance(data, str) and data else "dwell_hubs"

    def set_surface_mode(self, mode: str) -> None:
        """Select surface mode by canonical token or label."""
        norm = str(mode or "dwell_hubs").strip()
        idx = self.surface_mode_combo.findData(norm)
        if idx >= 0:
            self.surface_mode_combo.setCurrentIndex(idx)
            return
        t_idx = self.surface_mode_combo.findText(norm)
        if t_idx >= 0:
            self.surface_mode_combo.setCurrentIndex(t_idx)

    def populate_symbology_fields(self, numeric_fields: Sequence[str]) -> None:
        """Populate symbology_combo with environmental pollutants first, auto-selecting primary pollutant."""
        prev = self.symbology_combo.currentText().strip()
        self.symbology_combo.blockSignals(True)
        self.symbology_combo.clear()
        items: list[str] = []
        for nf in numeric_fields:
            if nf and nf not in items:
                items.append(nf)
        for cat in _CATEGORICAL_SYMBOLOGY_FIELDS:
            if cat not in items:
                items.append(cat)
        self.symbology_combo.addItems(items)
        preferred = _pick_preferred_pollutant_field(numeric_fields)
        if self._user_selected_symbology_field and prev and prev in items:
            self.symbology_combo.setCurrentText(prev)
        elif preferred in items:
            self.symbology_combo.setCurrentText(preferred)
        self.symbology_combo.blockSignals(False)

    def browse_gpkg_path(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Prompt for or assign output GeoPackage file path."""
        if path is None or isinstance(path, bool):
            default_p = str(
                Path(self.dock._default_export_dir()) / "environmental_trajectory.gpkg"
            )
            selected, _ = QFileDialog.getSaveFileName(
                self, "Save Trajectory GeoPackage", default_p, "GeoPackage (*.gpkg)"
            )
            if not selected:
                return None
            out = Path(selected)
        else:
            out = Path(path)
        self.gpkg_path_edit.setText(str(out))
        return out

    def _zoom_canvas_to_layer(self, layer: Optional[QgsVectorLayer]) -> None:
        """Zoom iface.mapCanvas() safely using the active project/detected metric CRS."""
        project = QgsProject.instance()
        if not is_layer_alive(layer, project) or not isinstance(layer, QgsVectorLayer):
            return
        canvas_fn = getattr(self.dock.iface, "mapCanvas", None)
        canvas = canvas_fn() if callable(canvas_fn) else None
        if canvas is None or not callable(getattr(canvas, "setExtent", None)):
            return
        ext = layer.extent()
        if ext.isNull() or ext.isEmpty():
            return
        padded = QgsRectangle(ext)
        padded.scale(1.12)

        target_crs = project.crs()
        if not target_crs.isValid():
            dest_crs_fn = getattr(canvas, "mapSettings", None)
            if callable(dest_crs_fn):
                ms = dest_crs_fn()
                if ms is not None:
                    target_crs = ms.destinationCrs()
        if callable(getattr(canvas, "setDestinationCrs", None)) and target_crs.isValid():
            canvas.setDestinationCrs(target_crs)
        if target_crs.isValid() and layer.crs().isValid() and target_crs != layer.crs():
            xform = QgsCoordinateTransform(layer.crs(), target_crs, project)
            padded = xform.transformBoundingBox(padded)
        canvas.setExtent(padded)
        if callable(getattr(canvas, "refresh", None)):
            canvas.refresh()

    def _refresh_status_card(
        self,
        bundle: Optional[LayerBundle],
        target_field: str = "",
    ) -> None:
        project = QgsProject.instance()
        if bundle is None or not is_project_alive(project):
            return
        root = project.layerTreeRoot()
        vis_layers: list[str] = []
        hid_layers: list[str] = []
        for lyr in bundle.all_layers():
            if not is_layer_alive(lyr, project):
                continue
            node = root.findLayer(lyr.id())
            if node is not None and not node.isVisible():
                hid_layers.append(lyr.name())
            else:
                vis_layers.append(lyr.name())
        crs_auth = project.crs().authid() if project.crs().isValid() else "Auto Metric"
        eff_field = (
            target_field
            or self.symbology_combo.currentText().strip()
            or "confidence_score"
        )
        ramp_txt = self.color_ramp_combo.currentText().strip() or "Viridis"
        cls_txt = self.classification_combo.currentText().strip() or "Quantile"
        if self.who_bands_check.isChecked():
            ramp_label = f"{ramp_txt} · WHO/EU Bands"
        else:
            ramp_label = f"{ramp_txt} · {cls_txt}"
        self.layers_log_text.set_card_state(
            {
                "group_name": bundle.group_name,
                "crs": crs_auth,
                "field": eff_field,
                "ramp": ramp_label,
                "visible_layers": vis_layers,
                "hidden_layers": hid_layers,
            }
        )

    def _on_uncertainty_visibility_toggled(self, checked: bool) -> None:
        """Toggle live visibility of 95% Positional Uncertainty Ellipses in QgsProject."""
        project = QgsProject.instance()
        bundle = self.dock.layer_bundle
        if (
            not is_project_alive(project)
            or bundle is None
            or not is_layer_alive(bundle.uncertainty_layer, project)
        ):
            return
        node = project.layerTreeRoot().findLayer(bundle.uncertainty_layer.id())
        if node is not None:
            node.setItemVisibilityChecked(bool(checked))
        self._refresh_status_card(bundle)
        canvas_fn = getattr(self.dock.iface, "mapCanvas", None)
        canvas = canvas_fn() if callable(canvas_fn) else None
        if canvas is not None and callable(getattr(canvas, "refresh", None)):
            canvas.refresh()

    def build_layers_bundle(
        self,
        gpkg_path: Optional[str | Path] = None,
        surface_mode: Optional[str] = None,
    ) -> Optional[LayerBundle]:
        """Build 6-layer publication bundle in QgsProject.instance() and apply active symbology."""
        explicit_gpkg = gpkg_path is not None and not isinstance(gpkg_path, bool)
        eff_gpkg: Optional[Path] = None
        if explicit_gpkg:
            eff_gpkg = guard_gui_export_path(
                self.dock, Path(gpkg_path), "GeoPackage", explicit=True  # type: ignore[arg-type]
            )
        elif self.gpkg_persist_check.isChecked() and self.gpkg_path_edit.text().strip():
            eff_gpkg = guard_gui_export_path(
                self.dock,
                Path(self.gpkg_path_edit.text().strip()),
                "GeoPackage",
                explicit=False,
            )
            if eff_gpkg is None:
                return None

        if self.dock.merge_result is None:
            self.dock._notify_warning("Run Merge before building QGIS trajectory layers.")
            return None
        project = QgsProject.instance()
        if not is_project_alive(project):
            self.dock._notify_error("QgsProject.instance() is unavailable.")
            return None

        # Set regional metric CRS BEFORE adding the first EPSG:4326 layer so an empty
        # QGIS project never adopts EPSG:4326 from the first inserted layer on 1st click!
        epsg = self.dock.merge_result.diagnostics.detected_projected_epsg
        if epsg is not None and (
            self.dock.detected_crs is None or not self.dock.detected_crs.isValid()
        ):
            crs_cand = QgsCoordinateReferenceSystem.fromEpsgId(int(epsg))
            if crs_cand.isValid():
                self.dock.detected_crs = crs_cand
        self.dock.map_panel.apply_detected_crs()

        kml_txt = self.dock.input_panel.kml_path_edit.text().strip()
        pos_txt = self.dock.input_panel.positions_path_edit.text().strip()
        eff_kml = Path(kml_txt) if (kml_txt and Path(kml_txt).is_file()) else None
        eff_surface = (
            surface_mode
            if (isinstance(surface_mode, str) and surface_mode)
            else self.selected_surface_mode()
        )
        target_field = (
            self.symbology_combo.currentText().strip()
            or _pick_preferred_pollutant_field(self.dock.merge_result.numeric_fields)
        )

        if self.dock.map_panel.auto_add_basemap_check.isChecked():
            self.dock.map_panel.add_or_activate_basemap()

        bundle = build_trajectory_layers(
            result=self.dock.merge_result,
            project=project,
            gpkg_path=eff_gpkg,
            kml_path=eff_kml,
            surface_mode=eff_surface,
            target_field=target_field,
            cell_size_m=float(self.cell_size_spin.value()),
            show_uncertainty=bool(self.show_uncertainty_check.isChecked()),
        )
        # When primary positions CSV/GPX is already loaded, keep duplicate auxiliary KML
        # unchecked by default in the Layer Tree so orange markers don't clutter the map
        if (
            pos_txt
            and bundle.kml_layer is not None
            and is_layer_alive(bundle.kml_layer, project)
        ):
            kml_node = project.layerTreeRoot().findLayer(bundle.kml_layer.id())
            if kml_node is not None:
                kml_node.setItemVisibilityChecked(False)

        self.dock.layer_bundle = bundle
        self.dock.merged_layer = bundle.points_layer
        self.dock.route_layer = bundle.routes_layer
        self.dock.columns_layer = bundle.surface_layer

        apply_publication_symbology(
            bundle=bundle,
            result=self.dock.merge_result,
            field_name=target_field,
            ramp_name=self.color_ramp_combo.currentText().strip() or "Viridis",
            classification=self.classification_combo.currentText().strip() or "Quantile",
            classes=int(self.class_count_spin.value()),
            use_who_bands=bool(self.who_bands_check.isChecked()),
        )

        # Re-assert detected CRS AFTER layer insertion + 0ms event-loop guard
        self.dock.map_panel.apply_detected_crs()
        self.apply_symbology_button.setEnabled(self.dock.merged_layer is not None)
        self._zoom_canvas_to_layer(bundle.points_layer)

        pts_ref = bundle.points_layer
        t_guard = QTimer(self)
        t_guard.setSingleShot(True)

        def _deferred_crs_and_zoom() -> None:
            if sip.isdeleted(self) or sip.isdeleted(self.dock):
                return
            if self.dock.map_panel.apply_detected_crs():
                self._zoom_canvas_to_layer(pts_ref)

        t_guard.timeout.connect(_deferred_crs_and_zoom)
        self.dock._owned_timers.append(t_guard)
        t_guard.start(0)

        live_names = [lyr.name() for lyr in bundle.all_layers()]
        self._refresh_status_card(bundle, target_field=target_field)
        self.layers_log_text.appendPlainText(
            f"Added {len(live_names)} layers styled by '{target_field}'."
        )
        return bundle

    def add_points_layer(self) -> Optional[QgsVectorLayer]:
        """Build/refresh trajectory layer bundle and return Sensor Measurements points layer."""
        bundle = self.build_layers_bundle()
        return bundle.points_layer if bundle is not None else None

    def add_routes_layer(self) -> Optional[QgsVectorLayer]:
        """Build/refresh trajectory layer bundle and return Directional Trajectory Segments layer."""
        bundle = self.build_layers_bundle()
        return bundle.routes_layer if bundle is not None else None

    def create_columns_layer(self) -> Optional[QgsVectorLayer]:
        """Select 2.5D Dwell-Hub Extruded Columns surface mode, build bundle, and return surface."""
        self.set_surface_mode("columns_25d")
        bundle = self.build_layers_bundle(surface_mode="columns_25d")
        return bundle.surface_layer if bundle is not None else None

    def apply_symbology(self) -> bool:
        """Apply publication symbology safely to live LayerBundle (guarding deleted layers)."""
        if self.dock.merge_result is None:
            self.dock._notify_warning("Run Merge before applying symbology.")
            return False
        project = QgsProject.instance()
        bundle = self.dock.layer_bundle
        if bundle is None or not bundle.all_layers() or self.dock.merged_layer is None:
            self.apply_symbology_button.setEnabled(False)
            self.dock._notify_warning(
                "No live trajectory layers found in QgsProject; rebuild layers first."
            )
            return False
        if not is_project_alive(project):
            return False

        target_field = self.symbology_combo.currentText().strip() or "confidence_score"
        ramp_name = self.color_ramp_combo.currentText().strip() or "Viridis"
        classification = self.classification_combo.currentText().strip() or "Quantile"
        classes = int(self.class_count_spin.value())
        who_bands = bool(self.who_bands_check.isChecked())

        apply_publication_symbology(
            bundle=bundle,
            result=self.dock.merge_result,
            field_name=target_field,
            ramp_name=ramp_name,
            classification=classification,
            classes=classes,
            use_who_bands=who_bands,
        )
        self._refresh_status_card(bundle, target_field=target_field)
        self.layers_log_text.appendPlainText(
            f"Updated style: '{target_field}' ({ramp_name}, {classification}, {classes} classes)."
        )
        return True

    def export_gpkg(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Export multi-layer GeoPackage with embedded QGIS default styles."""
        explicit = path is not None and not isinstance(path, bool)
        if explicit:
            checked = guard_gui_export_path(
                self.dock, Path(path), "GeoPackage", explicit=True  # type: ignore[arg-type]
            )
        else:
            checked = None
        if self.dock.merge_result is None:
            self.dock._notify_warning("Run Merge before exporting GeoPackage.")
            return None
        if not explicit:
            typed = self.gpkg_path_edit.text().strip()
            if typed:
                raw_out = Path(typed)
            else:
                default_p = str(
                    Path(self.dock._default_export_dir()) / "environmental_trajectory.gpkg"
                )
                selected, _ = QFileDialog.getSaveFileName(
                    self, "Export Multi-Layer GeoPackage", default_p, "GeoPackage (*.gpkg)"
                )
                if not selected:
                    return None
                raw_out = Path(selected)
            checked = guard_gui_export_path(self.dock, raw_out, "GeoPackage", explicit=False)
        if checked is None:
            return None

        bundle = self.build_layers_bundle(gpkg_path=checked)
        if bundle is None:
            return None
        self.layers_log_text.appendPlainText(f"Saved GeoPackage: {checked.name}")
        return checked

    def restore_settings(self, s: object, p: str) -> None:
        """Restore LayersTab symbology and surface mode preferences safely."""
        ramp = safe_qsettings_str(
            s.value(f"{p}/color_ramp", "Viridis"), "Viridis"  # type: ignore[attr-defined]
        )
        if ramp in SUPPORTED_COLOR_RAMPS:
            self.color_ramp_combo.setCurrentText(ramp)
        cls_m = safe_qsettings_str(
            s.value(f"{p}/classification_method", "Quantile"), "Quantile"  # type: ignore[attr-defined]
        )
        if cls_m in SUPPORTED_CLASSIFICATIONS:
            self.classification_combo.setCurrentText(cls_m)
        self.class_count_spin.setValue(
            safe_qsettings_int(
                s.value(f"{p}/class_count", 7), 7, min_val=3, max_val=10  # type: ignore[attr-defined]
            )
        )
        self.set_surface_mode(
            safe_qsettings_str(s.value(f"{p}/surface_mode", "dwell_hubs"), "dwell_hubs")  # type: ignore[attr-defined]
        )
        self.show_uncertainty_check.setChecked(
            safe_qsettings_bool(s.value(f"{p}/show_uncertainty", False), False)  # type: ignore[attr-defined]
        )
        self.who_bands_check.setChecked(
            safe_qsettings_bool(s.value(f"{p}/use_who_bands", False), False)  # type: ignore[attr-defined]
        )

    def save_settings(self, s: object, p: str) -> None:
        """Persist LayersTab symbology and surface mode preferences."""
        sv = s.setValue  # type: ignore[attr-defined]
        sv(f"{p}/color_ramp", self.color_ramp_combo.currentText())
        sv(f"{p}/classification_method", self.classification_combo.currentText())
        sv(f"{p}/class_count", int(self.class_count_spin.value()))
        sv(f"{p}/surface_mode", self.selected_surface_mode())
        sv(f"{p}/show_uncertainty", self.show_uncertainty_check.isChecked())
        sv(f"{p}/use_who_bands", self.who_bands_check.isChecked())

    def connect_settings_signals(self, callback: object) -> None:
        """Connect LayersTab controls to dock _save_settings slot."""
        self.color_ramp_combo.currentIndexChanged.connect(callback)  # type: ignore[arg-type]
        self.classification_combo.currentIndexChanged.connect(callback)  # type: ignore[arg-type]
        self.surface_mode_combo.currentIndexChanged.connect(callback)  # type: ignore[arg-type]
        self.class_count_spin.valueChanged.connect(callback)  # type: ignore[arg-type]
        self.show_uncertainty_check.toggled.connect(callback)  # type: ignore[arg-type]
        self.who_bands_check.toggled.connect(callback)  # type: ignore[arg-type]
