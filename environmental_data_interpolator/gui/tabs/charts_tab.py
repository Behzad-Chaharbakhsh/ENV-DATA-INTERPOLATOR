# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 3 ('Charts'): 6 diagnostic chart kinds, 6 themes, dual-backend preview & HTML5 report."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...analytics.charts import CHART_THEMES, ChartEngine
from ...analytics.html_report import generate_html_report
from ...core.tasks import guard_gui_export_path, safe_qsettings_bool, safe_qsettings_str
from ..widgets.chart_canvas import ChartCanvasWidget

if TYPE_CHECKING:
    from ..dock_widget import EnvDataInterpolatorDock

CHART_KIND_ITEMS: tuple[tuple[str, str], ...] = (
    ("Gap-Aware Pollutant Time Series", "timeseries"),
    ("Positional Uncertainty & GNSS Gaps", "uncertainty_gaps"),
    ("Speed & Movement Mode Kinematics", "kinematics"),
    ("Spatial Regime Distribution", "regime_distribution"),
    ("Cross-Validation Holdout Benchmark", "cv_benchmark"),
    ("Multi-Pollutant Normalized Summary", "multi_pollutant"),
)


class ChartsTab(QWidget):
    """Modular Charts tab providing interactive/SVG diagnostics and PNG/SVG/PDF/ZIP/HTML5 exports."""

    def __init__(
        self,
        dock: "EnvDataInterpolatorDock",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.dock = dock

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        cfg_group = QGroupBox("Diagnostic Chart Configuration", content)
        form = QFormLayout(cfg_group)
        form.setSpacing(7)

        self.chart_kind_combo = QComboBox(cfg_group)
        for label, code in CHART_KIND_ITEMS:
            self.chart_kind_combo.addItem(label, code)

        self.chart_field_combo = QComboBox(cfg_group)
        self.chart_style_combo = QComboBox(cfg_group)
        self.chart_style_combo.addItems(list(CHART_THEMES))
        self.chart_style_combo.setCurrentText("Scientific")

        form.addRow("Chart Kind:", self.chart_kind_combo)
        form.addRow("Pollutant / Field:", self.chart_field_combo)
        form.addRow("Visual Theme:", self.chart_style_combo)
        layout.addWidget(cfg_group)

        wm_group = QGroupBox("Attribution Footer && Branding", content)
        wm_form = QFormLayout(wm_group)
        self.chart_watermark_check = QCheckBox("Include attribution watermark", wm_group)
        self.chart_watermark_check.setChecked(True)
        self.chart_watermark_text_edit = QLineEdit("Behzad Chaharbakhsh", wm_group)
        self.chart_watermark_plume_check = QCheckBox(
            "Include BCH emblem && Flow 2 sensor note", wm_group
        )
        self.chart_watermark_plume_check.setChecked(True)
        wm_form.addRow("", self.chart_watermark_check)
        wm_form.addRow("Watermark Text:", self.chart_watermark_text_edit)
        wm_form.addRow("", self.chart_watermark_plume_check)
        layout.addWidget(wm_group)

        self.chart_view = ChartCanvasWidget(content)
        layout.addWidget(self.chart_view, 1)

        exp_group = QGroupBox("Chart && Standalone HTML5 Report Exports", content)
        exp_layout = QVBoxLayout(exp_group)

        row1 = QHBoxLayout()
        self.refresh_chart_button = QPushButton("Refresh Chart", exp_group)
        self.export_chart_button = QPushButton("Export Chart PNG", exp_group)
        self.export_chart_svg_button = QPushButton("Export Chart SVG", exp_group)
        self.export_chart_pdf_button = QPushButton("Export Chart PDF", exp_group)
        self.refresh_chart_button.clicked.connect(lambda _checked=False: self.refresh_chart())
        self.export_chart_button.clicked.connect(self.export_chart_png)
        self.export_chart_svg_button.clicked.connect(self.export_chart_svg)
        self.export_chart_pdf_button.clicked.connect(self.export_chart_pdf)
        row1.addWidget(self.refresh_chart_button)
        row1.addWidget(self.export_chart_button)
        row1.addWidget(self.export_chart_svg_button)
        row1.addWidget(self.export_chart_pdf_button)
        exp_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.export_all_charts_button = QPushButton("Export All Charts ZIP", exp_group)
        self.export_html_report_button = QPushButton("Export HTML5 Report", exp_group)
        self.export_all_charts_button.clicked.connect(self.export_all_charts_zip)
        self.export_html_report_button.clicked.connect(self.export_html_report)
        row2.addWidget(self.export_all_charts_button)
        row2.addWidget(self.export_html_report_button)
        exp_layout.addLayout(row2)

        layout.addWidget(exp_group)
        scroll.setWidget(content)
        outer.addWidget(scroll)

        self.chart_kind_combo.currentIndexChanged.connect(
            lambda _idx=0: self._on_chart_control_changed()
        )
        self.chart_field_combo.currentIndexChanged.connect(
            lambda _idx=0: self._on_chart_control_changed()
        )
        self.chart_style_combo.currentIndexChanged.connect(
            lambda _idx=0: self._on_chart_control_changed()
        )

    def _on_chart_control_changed(self) -> None:
        if self.dock._restoring_settings:
            return
        self.dock._save_settings()
        if self.dock.merge_result is not None:
            self.refresh_chart()

    def selected_chart_kind(self) -> str:
        """Return canonical chart kind token."""
        data = self.chart_kind_combo.currentData()
        return str(data) if isinstance(data, str) and data else "timeseries"

    def set_chart_kind(self, kind: str) -> None:
        """Select chart kind by canonical code or display text."""
        norm = str(kind or "timeseries").strip()
        idx = self.chart_kind_combo.findData(norm)
        if idx >= 0:
            self.chart_kind_combo.setCurrentIndex(idx)
            return
        t_idx = self.chart_kind_combo.findText(norm)
        if t_idx >= 0:
            self.chart_kind_combo.setCurrentIndex(t_idx)

    def populate_chart_fields(self, numeric_fields: Sequence[str]) -> None:
        """Populate numeric sensor field selector preserving current selection when possible."""
        prev = self.chart_field_combo.currentText().strip()
        self.chart_field_combo.blockSignals(True)
        self.chart_field_combo.clear()
        if numeric_fields:
            self.chart_field_combo.addItems(list(numeric_fields))
            if prev and prev in numeric_fields:
                self.chart_field_combo.setCurrentText(prev)
        self.chart_field_combo.blockSignals(False)

    def effective_watermark_text(self) -> str:
        """Resolve active watermark text based on checkbox state."""
        if not self.chart_watermark_check.isChecked():
            return ""
        base = self.chart_watermark_text_edit.text().strip()
        if self.chart_watermark_plume_check.isChecked() and base:
            return f"{base} • Flow 2 Sensor Analytics"
        return base

    def refresh_chart(self) -> None:
        """Render active chart into embedded ChartCanvasWidget."""
        if self.dock.merge_result is None or not self.dock.merge_result.records:
            self.chart_view.clear_chart()
            return
        self.chart_view.render_chart(
            result=self.dock.merge_result,
            kind=self.selected_chart_kind(),
            field_name=self.chart_field_combo.currentText().strip(),
            theme=self.chart_style_combo.currentText().strip() or "Scientific",
            cv_report=self.dock.cv_report,
            watermark_text=self.effective_watermark_text(),
            include_logo=bool(self.chart_watermark_plume_check.isChecked()),
        )

    def _export_single_chart(
        self,
        fmt: str,
        path: Optional[str | Path] = None,
    ) -> Optional[Path]:
        explicit = path is not None and not isinstance(path, bool)
        if explicit:
            checked = guard_gui_export_path(
                self.dock,
                Path(path),  # type: ignore[arg-type]
                f"Chart ({fmt.upper()})",
                explicit=True,
            )
        else:
            checked = None
        if self.dock.merge_result is None:
            self.dock._notify_warning("Run Merge before exporting charts.")
            return None
        kind = self.selected_chart_kind()
        if not explicit:
            default_p = str(
                Path(self.dock._default_export_dir()) / f"chart_{kind}.{fmt}"
            )
            selected, _ = QFileDialog.getSaveFileName(
                self,
                f"Export Diagnostic Chart ({fmt.upper()})",
                default_p,
                f"{fmt.upper()} files (*.{fmt})",
            )
            if not selected:
                return None
            checked = guard_gui_export_path(
                self.dock, Path(selected), f"Chart ({fmt.upper()})", explicit=False
            )
        if checked is None:
            return None

        return ChartEngine.export_chart(
            result=self.dock.merge_result,
            output_path=checked,
            kind=kind,
            field_name=self.chart_field_combo.currentText().strip(),
            theme=self.chart_style_combo.currentText().strip() or "Scientific",
            fmt=fmt,
            dpi=300,
            cv_report=self.dock.cv_report,
            watermark_text=self.effective_watermark_text(),
            include_logo=bool(self.chart_watermark_plume_check.isChecked()),
        )

    def export_chart_png(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Export active diagnostic chart as a 300-DPI PNG."""
        return self._export_single_chart("png", path)

    def export_chart_svg(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Export active diagnostic chart as a vector SVG."""
        return self._export_single_chart("svg", path)

    def export_chart_pdf(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Export active diagnostic chart as a vector PDF."""
        return self._export_single_chart("pdf", path)

    def export_all_charts_zip_to_path(self, zip_path: str | Path) -> int:
        """Export full chart suite into zip_path; always returns int >= 0 (never None)."""
        checked = guard_gui_export_path(self.dock, Path(zip_path), "Charts ZIP", explicit=True)
        if checked is None or self.dock.merge_result is None:
            return 0
        return int(
            ChartEngine.export_all_charts_zip(
                result=self.dock.merge_result,
                zip_path=checked,
                theme=self.chart_style_combo.currentText().strip() or "Scientific",
                cv_report=self.dock.cv_report,
                watermark_text=self.effective_watermark_text(),
                include_logo=bool(self.chart_watermark_plume_check.isChecked()),
            )
        )

    def export_all_charts_zip(self, zip_path: Optional[str | Path] = None) -> int:
        """Export all pollutant timeseries and diagnostic charts into a ZIP archive."""
        explicit = zip_path is not None and not isinstance(zip_path, bool)
        if explicit:
            checked = guard_gui_export_path(
                self.dock, Path(zip_path), "Charts ZIP", explicit=True  # type: ignore[arg-type]
            )
        else:
            checked = None
        if self.dock.merge_result is None:
            self.dock._notify_warning("Run Merge before exporting all charts.")
            return 0
        if not explicit:
            default_p = str(
                Path(self.dock._default_export_dir()) / "all_diagnostic_charts.zip"
            )
            selected, _ = QFileDialog.getSaveFileName(
                self, "Export All Diagnostic Charts ZIP", default_p, "ZIP archive (*.zip)"
            )
            if not selected:
                return 0
            checked = guard_gui_export_path(
                self.dock, Path(selected), "Charts ZIP", explicit=False
            )
        if checked is None:
            return 0
        return self.export_all_charts_zip_to_path(checked)

    def export_html_report(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Export standalone offline HTML5 report with inline vector SVG charts."""
        explicit = path is not None and not isinstance(path, bool)
        if explicit:
            checked = guard_gui_export_path(
                self.dock, Path(path), "HTML5 Report", explicit=True  # type: ignore[arg-type]
            )
        else:
            checked = None
        if self.dock.merge_result is None:
            self.dock._notify_warning("Run Merge before exporting the HTML5 report.")
            return None
        if not explicit:
            default_p = str(
                Path(self.dock._default_export_dir()) / "trajectory_report.html"
            )
            selected, _ = QFileDialog.getSaveFileName(
                self, "Export Standalone HTML5 Report", default_p, "HTML files (*.html *.htm)"
            )
            if not selected:
                return None
            checked = guard_gui_export_path(
                self.dock, Path(selected), "HTML5 Report", explicit=False
            )
        if checked is None:
            return None
        return generate_html_report(
            result=self.dock.merge_result,
            output_path=checked,
            cv_report=self.dock.cv_report,
            theme=self.chart_style_combo.currentText().strip() or "Scientific",
        )

    def restore_settings(self, s: object, p: str) -> None:
        """Restore ChartsTab watermark, theme, and chart kind settings safely."""
        self.chart_watermark_text_edit.setText(
            safe_qsettings_str(
                s.value(f"{p}/chart_watermark_text", "Behzad Chaharbakhsh"),  # type: ignore[attr-defined]
                "Behzad Chaharbakhsh",
            )
        )
        self.chart_watermark_check.setChecked(
            safe_qsettings_bool(
                s.value(f"{p}/chart_watermark_enabled", True), True  # type: ignore[attr-defined]
            )
        )
        self.chart_watermark_plume_check.setChecked(
            safe_qsettings_bool(
                s.value(f"{p}/chart_watermark_plume", True), True  # type: ignore[attr-defined]
            )
        )
        style_val = safe_qsettings_str(
            s.value(f"{p}/chart_style", "Scientific"), "Scientific"  # type: ignore[attr-defined]
        )
        if style_val in CHART_THEMES:
            self.chart_style_combo.setCurrentText(style_val)
        self.set_chart_kind(
            safe_qsettings_str(
                s.value(f"{p}/chart_kind", "timeseries"), "timeseries"  # type: ignore[attr-defined]
            )
        )

    def save_settings(self, s: object, p: str) -> None:
        """Persist ChartsTab watermark, theme, and chart kind settings."""
        sv = s.setValue  # type: ignore[attr-defined]
        sv(f"{p}/chart_watermark_text", self.chart_watermark_text_edit.text())
        sv(f"{p}/chart_watermark_enabled", self.chart_watermark_check.isChecked())
        sv(f"{p}/chart_watermark_plume", self.chart_watermark_plume_check.isChecked())
        sv(f"{p}/chart_style", self.chart_style_combo.currentText())
        sv(f"{p}/chart_kind", self.selected_chart_kind())

    def connect_settings_signals(self, callback: object) -> None:
        """Connect ChartsTab watermark controls to dock _save_settings slot."""
        self.chart_watermark_check.toggled.connect(callback)  # type: ignore[arg-type]
        self.chart_watermark_plume_check.toggled.connect(callback)  # type: ignore[arg-type]
        self.chart_watermark_text_edit.textChanged.connect(callback)  # type: ignore[arg-type]
