# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 1 ('Merge'): Trajectory reconstruction controls, road network picker, QgsTask & CV runner."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from qgis.core import Qgis, QgsProject, QgsVectorLayer, QgsWkbTypes
from qgis.PyQt import sip
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...cartography.compat import is_layer_alive, is_project_alive
from ...core.io_handlers import write_merged_csv, write_merged_geojson
from ...core.models import EngineOptions, MergeResult, ValidationReport
from ...core.tasks import (
    guard_gui_export_path,
    safe_qsettings_bool,
    safe_qsettings_float,
    safe_qsettings_str,
)
from ..widgets.branding import BrandedProgressBar

if TYPE_CHECKING:
    from ..dock_widget import EnvDataInterpolatorDock

INTERPOLATION_METHOD_ITEMS: tuple[tuple[str, str], ...] = (
    ("Auto Hybrid (Recommended)", "auto_hybrid"),
    ("Offline QGIS Road Network (HMM Viterbi)", "offline_hmm_network"),
    ("Online Multi-Profile OSRM (Opt-In)", "online_osrm_network"),
    ("Turn-Damped Monotone Hermite (PCHIP)", "turn_damped_pchip"),
    ("Adaptive Kalman-RTS Smoother", "kalman_rts"),
    ("Urban Rapid-Transit Corridor", "corridor_metro"),
    ("Metric Linear Baseline", "linear_baseline"),
)

_GENERATED_GROUP_MARKERS: tuple[str, ...] = (
    "observed gps anchors",
    "sensor measurements",
    "directional trajectory segments",
    "95% positional uncertainty",
    "urban exposure surface",
    "reference kml/gpx trajectory",
)


class MergeTab(QWidget):
    """Modular Merge tab exposing mathematical parameters, road layers, CV, and typed exports."""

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

        engine_group = QGroupBox("Spatio-Temporal Reconstruction Parameters", self)
        form = QFormLayout(engine_group)
        form.setSpacing(7)

        self.interpolation_method_combo = QComboBox(engine_group)
        for label, code in INTERPOLATION_METHOD_ITEMS:
            self.interpolation_method_combo.addItem(label, code)

        road_row = QHBoxLayout()
        self.road_layer_combo = QComboBox(engine_group)
        self.refresh_road_layers_button = QPushButton("Refresh", engine_group)
        self.refresh_road_layers_button.clicked.connect(
            lambda _checked=False: self.refresh_road_layers()
        )
        road_row.addWidget(self.road_layer_combo, 1)
        road_row.addWidget(self.refresh_road_layers_button, 0)

        self.exact_match_seconds_spin = QDoubleSpinBox(engine_group)
        self.exact_match_seconds_spin.setRange(0.5, 3600.0)
        self.exact_match_seconds_spin.setDecimals(1)
        self.exact_match_seconds_spin.setSingleStep(1.0)
        self.exact_match_seconds_spin.setSuffix(" s")
        self.exact_match_seconds_spin.setValue(5.0)
        self.nearest_seconds_spin = self.exact_match_seconds_spin

        self.dwell_radius_spin = QDoubleSpinBox(engine_group)
        self.dwell_radius_spin.setRange(5.0, 500.0)
        self.dwell_radius_spin.setDecimals(1)
        self.dwell_radius_spin.setSingleStep(5.0)
        self.dwell_radius_spin.setSuffix(" m")
        self.dwell_radius_spin.setValue(30.0)
        self.stationary_radius_spin = self.dwell_radius_spin

        self.dwell_min_seconds_spin = QDoubleSpinBox(engine_group)
        self.dwell_min_seconds_spin.setRange(10.0, 14400.0)
        self.dwell_min_seconds_spin.setDecimals(1)
        self.dwell_min_seconds_spin.setSingleStep(30.0)
        self.dwell_min_seconds_spin.setSuffix(" s")
        self.dwell_min_seconds_spin.setValue(180.0)
        self.stationary_minutes_spin = self.dwell_min_seconds_spin

        self.max_dwell_gap_seconds_spin = QDoubleSpinBox(engine_group)
        self.max_dwell_gap_seconds_spin.setRange(60.0, 86400.0)
        self.max_dwell_gap_seconds_spin.setDecimals(0)
        self.max_dwell_gap_seconds_spin.setSingleStep(300.0)
        self.max_dwell_gap_seconds_spin.setSuffix(" s")
        self.max_dwell_gap_seconds_spin.setValue(3600.0)

        self.max_interpolation_gap_seconds_spin = QDoubleSpinBox(engine_group)
        self.max_interpolation_gap_seconds_spin.setRange(30.0, 14400.0)
        self.max_interpolation_gap_seconds_spin.setDecimals(0)
        self.max_interpolation_gap_seconds_spin.setSingleStep(60.0)
        self.max_interpolation_gap_seconds_spin.setSuffix(" s")
        self.max_interpolation_gap_seconds_spin.setValue(1800.0)
        self.max_gap_minutes_spin = self.max_interpolation_gap_seconds_spin

        self.enable_spike_filter_check = QCheckBox(
            "Enable iterative GNSS multipath && cell ping-pong spike filter", engine_group
        )
        self.enable_spike_filter_check.setChecked(True)

        self.mask_sentinel_zeros_check = QCheckBox(
            "Mask sensor firmware sentinel AQI=0 on missing PM rows", engine_group
        )
        self.mask_sentinel_zeros_check.setChecked(True)

        form.addRow("Reconstruction Method:", self.interpolation_method_combo)
        form.addRow("Local Road Network:", road_row)
        form.addRow("Exact Match Window:", self.exact_match_seconds_spin)
        form.addRow("Stay-Point Radius:", self.dwell_radius_spin)
        form.addRow("Min Stay Duration:", self.dwell_min_seconds_spin)
        form.addRow("Max Dwell Hold Gap:", self.max_dwell_gap_seconds_spin)
        form.addRow("Max Transit Interp Gap:", self.max_interpolation_gap_seconds_spin)
        form.addRow("", self.enable_spike_filter_check)
        form.addRow("", self.mask_sentinel_zeros_check)
        layout.addWidget(engine_group)

        routing_group = QGroupBox("Network Routing && Long-Gap Behavior", self)
        r_form = QFormLayout(routing_group)
        self.routing_combo = QComboBox(routing_group)
        self.routing_combo.addItems(
            ["Disabled", "Local QGIS Road Layer", "Online OSRM Service"]
        )
        self.osrm_url_edit = QLineEdit(routing_group)
        self.osrm_url_edit.setPlaceholderText("https://routing.openstreetmap.de (opt-in)")
        self.linear_fallback_check = QCheckBox(
            "Allow coarse anchor hold across unbridgeable long gaps", routing_group
        )
        self.linear_fallback_check.setChecked(False)
        self.osrm_privacy_label = QLabel(
            "<small style='color:#64748b;'>Privacy note: Online OSRM sends trajectory anchor "
            "coordinates to the configured server. Use <b>Local QGIS Road Layer</b> for 100% "
            "offline local processing.</small>",
            routing_group,
        )
        self.osrm_privacy_label.setWordWrap(True)
        r_form.addRow("Routing Mode:", self.routing_combo)
        r_form.addRow("OSRM Endpoint:", self.osrm_url_edit)
        r_form.addRow("", self.osrm_privacy_label)
        r_form.addRow("", self.linear_fallback_check)
        layout.addWidget(routing_group)

        run_group = QGroupBox("Execution, Cross-Validation && Data Export", self)
        run_layout = QVBoxLayout(run_group)

        exec_row = QHBoxLayout()
        self.run_merge_button = QPushButton("Run Merge", run_group)
        self.cancel_task_button = QPushButton("Cancel", run_group)
        self.cancel_task_button.setEnabled(False)
        self.run_cv_button = QPushButton("Run Cross-Validation", run_group)
        self.run_merge_button.clicked.connect(lambda _checked=False: self.dock._run_merge())
        self.cancel_task_button.clicked.connect(
            lambda _checked=False: self.dock.cancel_active_task()
        )
        self.run_cv_button.clicked.connect(
            lambda _checked=False: self.dock._run_cross_validation()
        )
        exec_row.addWidget(self.run_merge_button)
        exec_row.addWidget(self.cancel_task_button)
        exec_row.addWidget(self.run_cv_button)
        run_layout.addLayout(exec_row)

        exp_row = QHBoxLayout()
        self.export_csv_button = QPushButton("Export CSV", run_group)
        self.export_csv_button.setEnabled(False)
        self.geojson_kind_combo = QComboBox(run_group)
        self.geojson_kind_combo.addItems(["points", "routes", "uncertainty"])
        self.export_geojson_button = QPushButton("Export GeoJSON", run_group)
        self.export_geojson_button.setEnabled(False)
        self.export_csv_button.clicked.connect(self.export_csv)
        self.export_geojson_button.clicked.connect(self.export_geojson)
        exp_row.addWidget(self.export_csv_button)
        exp_row.addWidget(self.geojson_kind_combo)
        exp_row.addWidget(self.export_geojson_button)
        run_layout.addLayout(exp_row)

        self.merge_progress_bar = BrandedProgressBar(self.dock.plugin_dir, run_group)
        self.merge_status_label = QLabel("Ready to reconstruct trajectory.", run_group)
        self.merge_status_label.setWordWrap(True)
        self.merge_summary_text = QPlainTextEdit(run_group)
        self.merge_summary_text.setReadOnly(True)
        self.merge_summary_text.setMinimumHeight(155)
        self.merge_summary_text.setPlaceholderText(
            "Diagnostics, regime/method counts, conformal 95% uncertainty quantiles, and "
            "holdout cross-validation benchmarks appear here."
        )
        run_layout.addWidget(self.merge_progress_bar)
        run_layout.addWidget(self.merge_status_label)
        run_layout.addWidget(self.merge_summary_text, 1)
        layout.addWidget(run_group, 1)

        self._custom_road_layer: Optional[QgsVectorLayer] = None
        self.refresh_road_layers()

    def refresh_road_layers(self, exclude_id: Optional[str] = None) -> None:
        """Populate road_layer_combo with live Line QgsVectorLayer instances in QgsProject."""
        prev_id = self.road_layer_combo.currentData()
        self.road_layer_combo.blockSignals(True)
        self.road_layer_combo.clear()
        self.road_layer_combo.addItem("None (No local road layer)", None)

        project = QgsProject.instance()
        if is_project_alive(project):
            for lyr_id, lyr in project.mapLayers().items():
                if exclude_id and lyr_id == exclude_id:
                    continue
                if not is_layer_alive(lyr, project) or not isinstance(lyr, QgsVectorLayer):
                    continue
                if QgsWkbTypes.geometryType(lyr.wkbType()) != Qgis.GeometryType.Line:
                    continue
                low_name = lyr.name().strip().lower()
                if any(marker in low_name for marker in _GENERATED_GROUP_MARKERS):
                    continue
                self.road_layer_combo.addItem(f"{lyr.name()} ({lyr.featureCount()})", lyr_id)

        if self._custom_road_layer is not None and is_layer_alive(self._custom_road_layer):
            cid = self._custom_road_layer.id()
            if cid != exclude_id and self.road_layer_combo.findData(cid) < 0:
                self.road_layer_combo.addItem(
                    f"{self._custom_road_layer.name()} (detached)", cid
                )
        elif exclude_id and self._custom_road_layer is not None:
            self._custom_road_layer = None

        if prev_id is not None and prev_id != exclude_id:
            idx = self.road_layer_combo.findData(prev_id)
            if idx >= 0:
                self.road_layer_combo.setCurrentIndex(idx)
        self.road_layer_combo.blockSignals(False)

    def set_road_layer(self, layer: Optional[QgsVectorLayer]) -> None:
        """Select a specific road QgsVectorLayer (including standalone memory layers)."""
        if layer is None or not is_layer_alive(layer):
            self._custom_road_layer = None
            self.road_layer_combo.setCurrentIndex(0)
            return
        self._custom_road_layer = layer
        self.refresh_road_layers()
        idx = self.road_layer_combo.findData(layer.id())
        if idx >= 0:
            self.road_layer_combo.setCurrentIndex(idx)

    def selected_road_layer(self) -> Optional[QgsVectorLayer]:
        """Return currently selected live Line QgsVectorLayer, or None if deleted/unselected."""
        lyr_id = self.road_layer_combo.currentData()
        if not lyr_id:
            return None
        project = QgsProject.instance()
        if is_project_alive(project):
            cand = project.mapLayer(str(lyr_id))
            if is_layer_alive(cand, project) and isinstance(cand, QgsVectorLayer):
                return cand
        if (
            self._custom_road_layer is not None
            and is_layer_alive(self._custom_road_layer)
            and self._custom_road_layer.id() == str(lyr_id)
        ):
            return self._custom_road_layer
        return None

    def selected_interpolation_method(self) -> str:
        """Return canonical interpolation method identifier from combo box."""
        data = self.interpolation_method_combo.currentData()
        if isinstance(data, str) and data:
            return data
        raw_txt = self.interpolation_method_combo.currentText().strip()
        for label, code in INTERPOLATION_METHOD_ITEMS:
            if raw_txt in (label, code):
                return code
        return "auto_hybrid"

    def set_interpolation_method(self, method: str) -> None:
        """Select interpolation method by canonical code or display label."""
        norm = str(method or "auto_hybrid").strip()
        idx = self.interpolation_method_combo.findData(norm)
        if idx >= 0:
            self.interpolation_method_combo.setCurrentIndex(idx)
            return
        txt_idx = self.interpolation_method_combo.findText(norm)
        if txt_idx >= 0:
            self.interpolation_method_combo.setCurrentIndex(txt_idx)

    def build_engine_options(self) -> EngineOptions:
        """Build EngineOptions from current MergeTab controls with strict OSRM opt-in hygiene."""
        method = self.selected_interpolation_method()
        road_lyr = self.selected_road_layer()
        routing_mode = self.routing_combo.currentText().strip()
        raw_osrm = self.osrm_url_edit.text().strip()
        if "project-osrm.org" in raw_osrm.lower():
            raw_osrm = ""

        osrm_enabled = (method == "online_osrm_network") or (
            routing_mode == "Online OSRM Service" and bool(raw_osrm)
        )
        effective_osrm = raw_osrm if osrm_enabled else ""
        if method == "online_osrm_network" and not effective_osrm:
            effective_osrm = "https://routing.openstreetmap.de"

        prefer_network = bool(
            road_lyr is not None
            or method in {"offline_hmm_network", "online_osrm_network"}
            or (routing_mode == "Local QGIS Road Layer" and road_lyr is not None)
            or bool(effective_osrm)
        )
        return EngineOptions(
            interpolation_method=method,
            exact_match_seconds=float(self.exact_match_seconds_spin.value()),
            dwell_radius_m=float(self.dwell_radius_spin.value()),
            dwell_min_seconds=float(self.dwell_min_seconds_spin.value()),
            max_dwell_gap_seconds=float(self.max_dwell_gap_seconds_spin.value()),
            max_interpolation_gap_seconds=float(self.max_interpolation_gap_seconds_spin.value()),
            allow_coarse_long_gap_hold=bool(self.linear_fallback_check.isChecked()),
            enable_spike_filter=bool(self.enable_spike_filter_check.isChecked()),
            mask_sentinel_zeros=bool(self.mask_sentinel_zeros_check.isChecked()),
            deduplicate_measures=True,
            prefer_network=prefer_network,
            osrm_base_url=effective_osrm,
        )

    def set_busy_state(self, busy: bool, status_text: str = "") -> None:
        """Toggle Run / Cancel button enablement while a background QgsTask is active."""
        if sip.isdeleted(self) or sip.isdeleted(self.run_merge_button):
            return
        self.run_merge_button.setEnabled(not busy)
        if not sip.isdeleted(self.run_cv_button):
            self.run_cv_button.setEnabled(not busy)
        if not sip.isdeleted(self.cancel_task_button):
            self.cancel_task_button.setEnabled(busy)
        if status_text and not sip.isdeleted(self.merge_status_label):
            self.merge_status_label.setText(status_text)

    def format_diagnostics_summary(
        self,
        result: Optional[MergeResult],
        cv_report: Optional[ValidationReport],
    ) -> str:
        """Render concise human-readable diagnostics && cross-validation summary text."""
        parts: list[str] = []
        if result is not None:
            d = result.diagnostics
            parts.extend(
                [
                    f"Total Measures (dedup): {d.total_measures_dedup:,} "
                    f"(raw: {d.total_measures_raw:,}, sentinel masked: {d.sentinel_zeros_masked:,})",
                    f"GNSS Anchors: {d.clean_positions_used:,} clean / {d.total_positions_raw:,} raw "
                    f"({d.multipath_outliers_flagged:,} multipath spikes filtered, "
                    f"{d.dwell_clusters_found:,} stay-point clusters)",
                    f"Trajectory Resolution: {d.resolved_count:,} resolved "
                    f"({d.interpolated_count:,} transit-interpolated), "
                    f"{d.unresolved_count:,} unresolved long-gap rows",
                    f"Segments Built: {len(result.segments):,}",
                    "Regimes: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(d.regime_counts.items())),
                    "Methods: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(d.method_counts.items())),
                ]
            )
            if d.detected_projected_epsg is not None:
                parts.append(f"Metric Projection: EPSG:{d.detected_projected_epsg}")
        if cv_report is not None:
            parts.append("")
            parts.append("--- Spatial Cross-Validation Benchmark ---")
            parts.append(cv_report.summary_text)
        return "\n".join(parts)

    def export_csv(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Export reconstructed MergeResult records to a typed UTF-8 CSV file."""
        explicit = path is not None and not isinstance(path, bool)
        if explicit:
            checked = guard_gui_export_path(self.dock, Path(path), "CSV", explicit=True)  # type: ignore[arg-type]
        else:
            checked = None
        if self.dock.merge_result is None:
            self.dock._notify_warning("Run Merge before exporting CSV.")
            return None
        if not explicit:
            default_p = str(Path(self.dock._default_export_dir()) / "merged_environmental_data.csv")
            selected, _ = QFileDialog.getSaveFileName(
                self, "Export Merged CSV", default_p, "CSV files (*.csv)"
            )
            if not selected:
                return None
            checked = guard_gui_export_path(self.dock, Path(selected), "CSV", explicit=False)
        if checked is None:
            return None
        rows = write_merged_csv(checked, self.dock.merge_result)
        self.merge_status_label.setText(f"Exported {rows:,} rows to {checked.name}.")
        return checked

    def export_geojson(
        self,
        path: Optional[str | Path] = None,
        layer_kind: Optional[str] = None,
    ) -> Optional[Path]:
        """Export reconstructed points, routes, or 95% uncertainty ellipses to RFC 7946 GeoJSON."""
        explicit = path is not None and not isinstance(path, bool)
        if explicit:
            checked = guard_gui_export_path(
                self.dock, Path(path), "GeoJSON", explicit=True  # type: ignore[arg-type]
            )
        else:
            checked = None
        if self.dock.merge_result is None:
            self.dock._notify_warning("Run Merge before exporting GeoJSON.")
            return None
        kind = (
            layer_kind
            if (isinstance(layer_kind, str) and layer_kind)
            else self.geojson_kind_combo.currentText().strip() or "points"
        )
        if not explicit:
            default_p = str(
                Path(self.dock._default_export_dir()) / f"trajectory_{kind}.geojson"
            )
            selected, _ = QFileDialog.getSaveFileName(
                self, "Export RFC 7946 GeoJSON", default_p, "GeoJSON files (*.geojson *.json)"
            )
            if not selected:
                return None
            checked = guard_gui_export_path(self.dock, Path(selected), "GeoJSON", explicit=False)
        if checked is None:
            return None
        count = write_merged_geojson(checked, self.dock.merge_result, layer_kind=kind)
        self.merge_status_label.setText(
            f"Exported {count:,} {kind} features to {checked.name}."
        )
        return checked

    def restore_settings(self, s: object, p: str) -> None:
        """Restore MergeTab routing and spatio-temporal reconstruction settings safely."""
        r_prov = safe_qsettings_str(
            s.value(f"{p}/routing_provider", "Disabled"), "Disabled"  # type: ignore[attr-defined]
        )
        if self.routing_combo.findText(r_prov) >= 0:
            self.routing_combo.setCurrentText(r_prov)
        raw_url = safe_qsettings_str(
            s.value(f"{p}/routing_url", ""), ""  # type: ignore[attr-defined]
        ).strip()
        if "project-osrm.org" in raw_url.lower():
            raw_url = ""
            if callable(getattr(s, "setValue", None)):
                s.setValue(f"{p}/routing_url", "")  # type: ignore[attr-defined]
        self.osrm_url_edit.setText(raw_url)
        self.linear_fallback_check.setChecked(
            safe_qsettings_bool(
                s.value(f"{p}/routing_linear_fallback", False), False  # type: ignore[attr-defined]
            )
        )
        self.exact_match_seconds_spin.setValue(
            safe_qsettings_float(
                s.value(f"{p}/exact_match_seconds", 5.0),  # type: ignore[attr-defined]
                5.0,
                min_val=0.5,
                max_val=3600.0,
            )
        )
        self.dwell_radius_spin.setValue(
            safe_qsettings_float(
                s.value(f"{p}/dwell_radius_m", 30.0),  # type: ignore[attr-defined]
                30.0,
                min_val=5.0,
                max_val=500.0,
            )
        )
        self.dwell_min_seconds_spin.setValue(
            safe_qsettings_float(
                s.value(f"{p}/dwell_min_seconds", 180.0),  # type: ignore[attr-defined]
                180.0,
                min_val=10.0,
                max_val=14400.0,
            )
        )
        self.max_dwell_gap_seconds_spin.setValue(
            safe_qsettings_float(
                s.value(f"{p}/max_dwell_gap_seconds", 3600.0),  # type: ignore[attr-defined]
                3600.0,
                min_val=60.0,
                max_val=86400.0,
            )
        )
        self.max_interpolation_gap_seconds_spin.setValue(
            safe_qsettings_float(
                s.value(f"{p}/max_interpolation_gap_seconds", 1800.0),  # type: ignore[attr-defined]
                1800.0,
                min_val=30.0,
                max_val=14400.0,
            )
        )
        self.set_interpolation_method(
            safe_qsettings_str(
                s.value(f"{p}/interpolation_method", "auto_hybrid"),  # type: ignore[attr-defined]
                "auto_hybrid",
            )
        )
        self.enable_spike_filter_check.setChecked(
            safe_qsettings_bool(
                s.value(f"{p}/enable_spike_filter", True), True  # type: ignore[attr-defined]
            )
        )
        self.mask_sentinel_zeros_check.setChecked(
            safe_qsettings_bool(
                s.value(f"{p}/mask_sentinel_zeros", True), True  # type: ignore[attr-defined]
            )
        )

    def save_settings(self, s: object, p: str) -> None:
        """Persist MergeTab routing and spatio-temporal reconstruction settings."""
        sv = s.setValue  # type: ignore[attr-defined]
        sv(f"{p}/routing_provider", self.routing_combo.currentText())
        sv(f"{p}/routing_url", self.osrm_url_edit.text())
        sv(f"{p}/routing_linear_fallback", self.linear_fallback_check.isChecked())
        sv(f"{p}/exact_match_seconds", float(self.exact_match_seconds_spin.value()))
        sv(f"{p}/dwell_radius_m", float(self.dwell_radius_spin.value()))
        sv(f"{p}/dwell_min_seconds", float(self.dwell_min_seconds_spin.value()))
        sv(f"{p}/max_dwell_gap_seconds", float(self.max_dwell_gap_seconds_spin.value()))
        sv(f"{p}/max_interpolation_gap_seconds", float(self.max_interpolation_gap_seconds_spin.value()))
        sv(f"{p}/interpolation_method", self.selected_interpolation_method())
        sv(f"{p}/enable_spike_filter", self.enable_spike_filter_check.isChecked())
        sv(f"{p}/mask_sentinel_zeros", self.mask_sentinel_zeros_check.isChecked())

    def connect_settings_signals(self, callback: object) -> None:
        """Connect MergeTab controls to dock _save_settings slot."""
        for chk in (
            self.linear_fallback_check,
            self.enable_spike_filter_check,
            self.mask_sentinel_zeros_check,
        ):
            chk.toggled.connect(callback)  # type: ignore[arg-type]
        self.osrm_url_edit.textChanged.connect(callback)  # type: ignore[arg-type]
        self.interpolation_method_combo.currentIndexChanged.connect(callback)  # type: ignore[arg-type]
        self.routing_combo.currentIndexChanged.connect(callback)  # type: ignore[arg-type]
        for spn in (
            self.exact_match_seconds_spin,
            self.dwell_radius_spin,
            self.dwell_min_seconds_spin,
            self.max_dwell_gap_seconds_spin,
            self.max_interpolation_gap_seconds_spin,
        ):
            spn.valueChanged.connect(callback)  # type: ignore[arg-type]
