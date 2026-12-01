# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 2 ('QGIS'): 6-layer publication LayerBundle builder, GeoPackage persistence & symbology."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from qgis.core import (
    QgsCoordinateTransform,
    QgsProject,
    QgsRectangle,
    QgsVectorLayer,
)
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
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

if TYPE_CHECKING:
    from ..dock_widget import EnvDataInterpolatorDock

SURFACE_MODE_ITEMS: tuple[tuple[str, str], ...] = (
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


class LayersTab(QWidget):
    """Modular QGIS tab building the 6-layer hierarchy, GeoPackage styles, and color ramps."""

    def __init__(
        self,
        dock: "EnvDataInterpolatorDock",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.dock = dock

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        build_group = QGroupBox("6-Layer Trajectory Hierarchy && GeoPackage Persistence", self)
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

        self.gpkg_persist_check = QCheckBox(
            "Persist layers && embedded styles in GeoPackage (.gpkg)", build_group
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
        b_form.addRow("", self.gpkg_persist_check)
        b_form.addRow("GeoPackage Path:", gpkg_row)

        btn_row1 = QHBoxLayout()
        self.build_layers_button = QPushButton("Build 6-Layer Group", build_group)
        self.add_points_button = QPushButton("Add Points Layer", build_group)
        self.add_routes_button = QPushButton("Add Routes Layer", build_group)
        self.build_layers_button.clicked.connect(
            lambda _checked=False: self.build_layers_bundle()
        )
        self.add_points_button.clicked.connect(lambda _checked=False: self.add_points_layer())
        self.add_routes_button.clicked.connect(lambda _checked=False: self.add_routes_layer())
        btn_row1.addWidget(self.build_layers_button)
        btn_row1.addWidget(self.add_points_button)
        btn_row1.addWidget(self.add_routes_button)
        b_form.addRow("Layer Actions:", btn_row1)

        btn_row2 = QHBoxLayout()
        self.create_columns_button = QPushButton("Create 2.5D Columns", build_group)
        self.export_gpkg_button = QPushButton("Export GeoPackage (.gpkg)", build_group)
        self.create_columns_button.clicked.connect(
            lambda _checked=False: self.create_columns_layer()
        )
        self.export_gpkg_button.clicked.connect(self.export_gpkg)
        btn_row2.addWidget(self.create_columns_button)
        btn_row2.addWidget(self.export_gpkg_button)
        b_form.addRow("Surface && GPKG:", btn_row2)

        layout.addWidget(build_group)

        sym_group = QGroupBox("Publication Symbology && Health Thresholds", self)
        s_form = QFormLayout(sym_group)
        s_form.setSpacing(7)

        self.symbology_combo = QComboBox(sym_group)
        self.symbology_combo.addItems(list(_CATEGORICAL_SYMBOLOGY_FIELDS))

        self.color_ramp_combo = QComboBox(sym_group)
        self.color_ramp_combo.addItems(list(SUPPORTED_COLOR_RAMPS))

        self.classification_combo = QComboBox(sym_group)
        self.classification_combo.addItems(list(SUPPORTED_CLASSIFICATIONS))

        self.class_count_spin = QSpinBox(sym_group)
        self.class_count_spin.setRange(3, 10)
        self.class_count_spin.setValue(7)

        self.who_bands_check = QCheckBox(
            "Use WHO 2021 / EU AQI health thresholds when available", sym_group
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

        log_group = QGroupBox("Cartography && Layer Status Log", self)
        log_layout = QVBoxLayout(log_group)
        self.layers_log_text = QPlainTextEdit(log_group)
        self.layers_log_text.setReadOnly(True)
        self.layers_log_text.setMinimumHeight(110)
        log_layout.addWidget(self.layers_log_text)
        layout.addWidget(log_group, 1)

    def selected_surface_mode(self) -> str:
        """Return canonical surface mode token."""
        data = self.surface_mode_combo.currentData()
        return str(data) if isinstance(data, str) and data else "hex_grid"

    def set_surface_mode(self, mode: str) -> None:
        """Select surface mode by canonical token or label."""
        norm = str(mode or "hex_grid").strip()
        idx = self.surface_mode_combo.findData(norm)
        if idx >= 0:
            self.surface_mode_combo.setCurrentIndex(idx)
            return
        t_idx = self.surface_mode_combo.findText(norm)
        if t_idx >= 0:
            self.surface_mode_combo.setCurrentIndex(t_idx)

    def populate_symbology_fields(self, numeric_fields: Sequence[str]) -> None:
        """Refresh symbology_combo preserving user choice or preferring first pollutant field."""
        prev = self.symbology_combo.currentText().strip()
        self.symbology_combo.blockSignals(True)
        self.symbology_combo.clear()
        items = list(_CATEGORICAL_SYMBOLOGY_FIELDS)
        for nf in numeric_fields:
            if nf not in items:
                items.append(nf)
        self.symbology_combo.addItems(items)
        if prev and prev in items:
            self.symbology_combo.setCurrentText(prev)
        elif numeric_fields:
            self.symbology_combo.setCurrentText(numeric_fields[0])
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
        """Zoom iface.mapCanvas() safely when available and layer has a finite extent."""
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
        dest_crs_fn = getattr(canvas, "mapSettings", None)
        if callable(dest_crs_fn):
            ms = dest_crs_fn()
            dest_crs = ms.destinationCrs() if ms is not None else layer.crs()
            if dest_crs.isValid() and layer.crs().isValid() and dest_crs != layer.crs():
                xform = QgsCoordinateTransform(layer.crs(), dest_crs, project)
                padded = xform.transformBoundingBox(padded)
        canvas.setExtent(padded)
        if callable(getattr(canvas, "refresh", None)):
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

        kml_txt = self.dock.input_panel.kml_path_edit.text().strip()
        eff_kml = Path(kml_txt) if (kml_txt and Path(kml_txt).is_file()) else None
        eff_surface = (
            surface_mode
            if (isinstance(surface_mode, str) and surface_mode)
            else self.selected_surface_mode()
        )
        target_field = self.symbology_combo.currentText().strip() or "confidence_score"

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
        )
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

        if (
            self.dock.map_panel.set_project_crs_check.isChecked()
            and self.dock.detected_crs is not None
            and self.dock.detected_crs.isValid()
        ):
            project.setCrs(self.dock.detected_crs)

        self.apply_symbology_button.setEnabled(self.dock.merged_layer is not None)
        self._zoom_canvas_to_layer(bundle.points_layer)

        live_names = [lyr.name() for lyr in bundle.all_layers()]
        self.layers_log_text.appendPlainText(
            f"Built '{bundle.group_name}' ({len(live_names)} layers: {', '.join(live_names)}) "
            f"styled by '{target_field}'."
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
        self.layers_log_text.appendPlainText(
            f"Applied symbology: field='{target_field}', ramp='{ramp_name}', "
            f"mode='{classification}', classes={classes}, WHO={who_bands}."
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
        self.layers_log_text.appendPlainText(f"Exported GeoPackage: {checked}")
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
            safe_qsettings_str(s.value(f"{p}/surface_mode", "hex_grid"), "hex_grid")  # type: ignore[attr-defined]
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
        sv(f"{p}/use_who_bands", self.who_bands_check.isChecked())

    def connect_settings_signals(self, callback: object) -> None:
        """Connect LayersTab controls to dock _save_settings slot."""
        self.color_ramp_combo.currentIndexChanged.connect(callback)  # type: ignore[arg-type]
        self.classification_combo.currentIndexChanged.connect(callback)  # type: ignore[arg-type]
        self.surface_mode_combo.currentIndexChanged.connect(callback)  # type: ignore[arg-type]
        self.class_count_spin.valueChanged.connect(callback)  # type: ignore[arg-type]
        self.who_bands_check.toggled.connect(callback)  # type: ignore[arg-type]
