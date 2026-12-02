# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 0 ('Input'): Sensor CSV, GNSS CSV/GPX/GeoJSON, and KML/GPX loader & validator."""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from qgis.core import QgsCoordinateReferenceSystem
from qgis.PyQt.QtCore import QEvent
from qgis.PyQt.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ...core.geodesy import detect_projected_epsg
from ...core.io_handlers import format_utc, load_measures_csv, load_positions_file
from ...core.models import LonLat, PositionRecord
from ..widgets.branding import resolve_panel_theme

if TYPE_CHECKING:
    from ..dock_widget import EnvDataInterpolatorDock


class InputTab(QWidget):
    """Modular Input tab handling file selection, folder scanning, sample data, and ingestion."""

    def __init__(
        self,
        dock: "EnvDataInterpolatorDock",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.dock = dock
        self._last_summary_payload: Optional[dict[str, object]] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        files_group = QGroupBox("Source Environmental && Trajectory Files", self)
        form = QFormLayout(files_group)
        form.setSpacing(8)

        self.measures_path_edit = QLineEdit(files_group)
        self.measures_path_edit.setPlaceholderText(
            "Select environmental measurements CSV (Plume Labs Flow / Flow 2 or generic AQ CSV)..."
        )
        self.measures_browse_button = QPushButton("Browse", files_group)
        self.measures_browse_button.clicked.connect(self.browse_measures_csv)
        m_row = QHBoxLayout()
        m_row.addWidget(self.measures_path_edit, 1)
        m_row.addWidget(self.measures_browse_button, 0)
        form.addRow("Measures CSV:", m_row)

        self.positions_path_edit = QLineEdit(files_group)
        self.positions_path_edit.setPlaceholderText(
            "Select GNSS positions file (.csv, .gpx, .kml, .kmz, .geojson)..."
        )
        self.positions_browse_button = QPushButton("Browse", files_group)
        self.positions_browse_button.clicked.connect(self.browse_positions_csv)
        p_row = QHBoxLayout()
        p_row.addWidget(self.positions_path_edit, 1)
        p_row.addWidget(self.positions_browse_button, 0)
        form.addRow("Positions File:", p_row)

        self.kml_path_edit = QLineEdit(files_group)
        self.kml_path_edit.setPlaceholderText(
            "Optional reference or fallback KML / KMZ / GPX trajectory..."
        )
        self.kml_browse_button = QPushButton("Browse", files_group)
        self.kml_browse_button.clicked.connect(self.browse_kml_file)
        k_row = QHBoxLayout()
        k_row.addWidget(self.kml_path_edit, 1)
        k_row.addWidget(self.kml_browse_button, 0)
        form.addRow("KML / GPX Track:", k_row)

        actions_row = QHBoxLayout()
        self.import_folder_button = QPushButton("Import Folder", files_group)
        self.sample_button = QPushButton("Load Sample Data", files_group)
        self.preview_button = QPushButton("Load Files Now", files_group)
        self.import_folder_button.clicked.connect(self.import_from_folder)
        self.sample_button.clicked.connect(self.load_sample_data)
        self.preview_button.clicked.connect(lambda _checked=False: self.load_input_files(False))
        actions_row.addWidget(self.import_folder_button)
        actions_row.addWidget(self.sample_button)
        actions_row.addWidget(self.preview_button)
        form.addRow("Quick Actions:", actions_row)

        layout.addWidget(files_group)

        summary_group = QGroupBox("Loaded Data Overview && Quality Check", self)
        sum_layout = QVBoxLayout(summary_group)
        self.input_status_label = QLabel("No files loaded yet.", summary_group)
        self.input_status_label.setWordWrap(True)
        self.input_summary_text = QTextBrowser(summary_group)
        self.input_summary_text.setReadOnly(True)
        self.input_summary_text.setMinimumHeight(175)
        self.input_summary_text.setPlaceholderText(
            "Load your sensor CSV and GPS positions (or click 'Load Sample Data') to preview "
            "detected columns, time range, cleaned rows, and automatic regional map CRS."
        )
        sum_layout.addWidget(self.input_status_label)
        sum_layout.addWidget(self.input_summary_text, 1)
        layout.addWidget(summary_group, 1)

    def browse_measures_csv(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Prompt for or assign environmental measurements CSV file."""
        if path is None or isinstance(path, bool):
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Select Environmental Measurements CSV",
                self.dock._default_export_dir(),
                "CSV files (*.csv *.tsv *.txt);;All files (*.*)",
            )
            if not selected:
                return None
            chosen = Path(selected)
        else:
            chosen = Path(path)
        self.measures_path_edit.setText(str(chosen))
        self.try_auto_load_inputs()
        return chosen

    def browse_positions_csv(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Prompt for or assign GNSS positions CSV/GPX/KML/GeoJSON file."""
        if path is None or isinstance(path, bool):
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Select GNSS Positions File",
                self.dock._default_export_dir(),
                "Position files (*.csv *.tsv *.gpx *.kml *.kmz *.geojson *.json);;All files (*.*)",
            )
            if not selected:
                return None
            chosen = Path(selected)
        else:
            chosen = Path(path)
        self.positions_path_edit.setText(str(chosen))
        self.try_auto_load_inputs()
        return chosen

    def browse_kml_file(self, path: Optional[str | Path] = None) -> Optional[Path]:
        """Prompt for or assign auxiliary KML/KMZ/GPX trajectory file."""
        if path is None or isinstance(path, bool):
            selected, _ = QFileDialog.getOpenFileName(
                self,
                "Select Auxiliary KML / GPX Trajectory",
                self.dock._default_export_dir(),
                "Track files (*.kml *.kmz *.gpx);;All files (*.*)",
            )
            if not selected:
                return None
            chosen = Path(selected)
        else:
            chosen = Path(path)
        self.kml_path_edit.setText(str(chosen))
        self.try_auto_load_inputs()
        return chosen

    def import_from_folder(self, folder: Optional[str | Path] = None) -> bool:
        """Select a directory and auto-discover measurement CSV, position CSV/GPX, and KML."""
        if folder is None or isinstance(folder, bool):
            chosen = QFileDialog.getExistingDirectory(
                self,
                "Select Sensor Export Folder",
                self.dock._default_export_dir(),
            )
            if not chosen:
                return False
            folder_str = chosen
        else:
            folder_str = str(folder)
        return self.load_from_folder_path(folder_str)

    def load_from_folder_path(self, folder: str | Path) -> bool:
        """Scan folder for measures CSV, positions file, and KML/GPX track and load them."""
        folder_path = Path(folder).expanduser()
        if not folder_path.is_dir():
            self.dock._notify_warning(f"Folder does not exist: {folder_path}")
            return False

        measures_cand: Optional[Path] = None
        positions_cand: Optional[Path] = None
        kml_cand: Optional[Path] = None

        files = sorted(p for p in folder_path.iterdir() if p.is_file())
        for fp in files:
            low = fp.name.lower()
            suf = fp.suffix.lower()
            if measures_cand is None and suf in {".csv", ".tsv"} and (
                "measure" in low or "sensor" in low or "flow" in low or "pollut" in low
            ):
                measures_cand = fp
            elif positions_cand is None and suf in {".csv", ".tsv", ".gpx", ".geojson"} and (
                "position" in low or "gps" in low or "gnss" in low or "track" in low or "loc" in low
            ):
                positions_cand = fp
            elif kml_cand is None and suf in {".kml", ".kmz", ".gpx"} and fp != positions_cand:
                kml_cand = fp

        if measures_cand is None:
            csvs = [p for p in files if p.suffix.lower() in {".csv", ".tsv"}]
            if csvs:
                measures_cand = csvs[0]
                if positions_cand is None and len(csvs) >= 2:
                    positions_cand = csvs[1]

        if measures_cand is not None:
            self.measures_path_edit.setText(str(measures_cand))
        if positions_cand is not None:
            self.positions_path_edit.setText(str(positions_cand))
        if kml_cand is not None:
            self.kml_path_edit.setText(str(kml_cand))

        return self.load_input_files(silent=False)

    def load_sample_data(self) -> bool:
        """Load the bundled Turin metropolitan dataset from <plugin_dir>/sample/."""
        sample_dir = Path(self.dock.plugin_dir) / "sample"
        m_file = sample_dir / "user_measures_20260219_20260226_1.csv"
        p_file = sample_dir / "user_positions_20260219_20260226_1.csv"
        k_file = sample_dir / "user_positions.kml"
        if not m_file.is_file() or not p_file.is_file():
            self.dock._notify_warning(f"Bundled sample data missing under {sample_dir}")
            return False
        self.measures_path_edit.setText(str(m_file))
        self.positions_path_edit.setText(str(p_file))
        self.kml_path_edit.setText(str(k_file) if k_file.is_file() else "")
        return self.load_input_files(silent=False)

    def try_auto_load_inputs(self) -> bool:
        """Silently load inputs when valid measures + position/KML paths are both populated."""
        m_txt = self.measures_path_edit.text().strip()
        p_txt = self.positions_path_edit.text().strip()
        k_txt = self.kml_path_edit.text().strip()
        if not m_txt or not Path(m_txt).is_file():
            return False
        has_pos = bool(p_txt and Path(p_txt).is_file())
        has_kml = bool(k_txt and Path(k_txt).is_file())
        if not (has_pos or has_kml):
            return False
        return self.load_input_files(silent=True)

    def load_input_files(self, silent: bool = False) -> bool:
        """Parse and sanitize measurement CSV and position/KML tracks into dock session state."""
        m_txt = self.measures_path_edit.text().strip()
        p_txt = self.positions_path_edit.text().strip()
        k_txt = self.kml_path_edit.text().strip()

        if not m_txt:
            if not silent:
                self.dock._notify_warning("Please select an environmental measurements CSV file.")
            return False
        if not p_txt and not k_txt:
            if not silent:
                self.dock._notify_warning(
                    "Please select a GNSS positions file or a KML/GPX trajectory file."
                )
            return False

        mask_sentinel = self.dock.merge_panel.mask_sentinel_zeros_check.isChecked()
        try:
            measures, measure_fields, stats = load_measures_csv(
                m_txt,
                mask_sentinel_zeros=mask_sentinel,
                deduplicate=True,
            )
            primary_pos: list[PositionRecord] = []
            aux_pos: list[PositionRecord] = []
            if p_txt:
                primary_pos = load_positions_file(p_txt)
            if k_txt and Path(k_txt).is_file():
                aux_pos = load_positions_file(k_txt)

            combined = primary_pos + aux_pos
            timestamped = [p for p in combined if p.raw.get("_untimestamped") != "true"]
            positions = timestamped if timestamped else (primary_pos if primary_pos else aux_pos)
        except (FileNotFoundError, OSError, ValueError) as exc:
            self.input_status_label.setText(f"Input load failed: {exc}")
            if not silent:
                self.dock._notify_error(f"Failed loading input files: {exc}")
            return False

        self.dock.measure_records = measures
        self.dock.measure_fields = measure_fields
        self.dock.ingest_stats = dict(stats)
        self.dock.position_records = positions
        self.dock.kml_records = aux_pos

        epsg = detect_projected_epsg([LonLat(p.longitude, p.latitude) for p in positions])
        if epsg is not None:
            crs = QgsCoordinateReferenceSystem.fromEpsgId(int(epsg))
            self.dock.detected_crs = crs if crs.isValid() else None
        else:
            self.dock.detected_crs = None

        crs_label = (
            f"EPSG:{epsg} ({self.dock.detected_crs.description()})"
            if (epsg is not None and self.dock.detected_crs is not None)
            else "Auto local Transverse Mercator"
        )
        self.dock.map_panel.update_detected_crs_display(crs_label)
        self.dock.map_panel.apply_detected_crs()

        m_span = (
            f"{format_utc(measures[0].timestamp)} -> {format_utc(measures[-1].timestamp)}"
            if measures
            else "empty"
        )
        p_span = (
            f"{format_utc(positions[0].timestamp)} -> {format_utc(positions[-1].timestamp)}"
            if positions
            else "empty"
        )
        status_msg = (
            f"Loaded {len(measures):,} deduplicated measures and {len(positions):,} position fixes."
        )
        self.input_status_label.setText(status_msg)

        self._last_summary_payload = {
            "n_meas": len(measures),
            "n_raw": int(stats.get("total_measures_raw", len(measures))),
            "n_dups": int(stats.get("duplicates_removed", 0)),
            "n_sent": int(stats.get("sentinel_zeros_masked", 0)),
            "fields": list(measure_fields),
            "m_span": m_span,
            "n_pos": len(positions),
            "n_aux": len(aux_pos),
            "p_span": p_span,
            "crs_label": crs_label,
        }
        self._render_input_summary_html()
        return True

    def _render_input_summary_html(self) -> None:
        if self._last_summary_payload is None:
            self.input_summary_text.clear()
            return
        p = self._last_summary_payload
        t = resolve_panel_theme(self.input_summary_text, use_base_role=True)
        bdr = t["tbl_border"]
        font_stack = "'Segoe UI', Inter, Calibri, 'DejaVu Sans', sans-serif"
        td_k = f"padding:3px 6px; border:1px solid {bdr}; font-weight:bold; width:30%; font-size:8pt;"
        td_v = f"padding:3px 6px; border:1px solid {bdr}; font-size:8pt;"
        flds = list(p["fields"])  # type: ignore[arg-type]
        fld_txt = html.escape(", ".join(flds[:12]) + (" ..." if len(flds) > 12 else ""))
        n_aux_val = int(p["n_aux"])  # type: ignore[call-overload]
        aux_txt = f" (+ {n_aux_val:,} reference KML/GPX pts)" if n_aux_val > 0 else ""
        self.input_summary_text.setHtml(
            f"<div style=\"font-family:{font_stack}; font-size:8pt; "
            f"line-height:1.32; color:{t['text']};\">"
            f"<div style='background-color:{t['banner_bg']}; color:{t['banner_fg']}; "
            "padding:5px 8px; border-radius:5px; margin-bottom:6px;'>"
            f"<b style='font-size:8.5pt;'>&#10003; Ready: {p['n_meas']:,} Sensor Readings &amp; "
            f"{p['n_pos']:,} GPS Points Loaded</b></div>"
            "<table width='100%' cellspacing='0' cellpadding='0' style='border-collapse:collapse;'>"
            f"<tr><td style='{td_k}'>Sensor CSV</td>"
            f"<td style='{td_v}'><b>{p['n_meas']:,}</b> valid rows "
            f"<span style='color:{t['muted']};'>(from {p['n_raw']:,}; "
            f"{p['n_dups']:,} dupes &amp; {p['n_sent']:,} warm-up <code>AQI=0</code> cleaned)</span></td></tr>"
            f"<tr style='background-color:{t['tbl_alt_bg']};'>"
            f"<td style='{td_k}'>Columns ({len(flds)})</td>"
            f"<td style='{td_v}'>{fld_txt}</td></tr>"
            f"<tr><td style='{td_k}'>Sensor Window</td>"
            f"<td style='{td_v}'>{html.escape(str(p['m_span']))} "
            f"<span style='color:{t['muted']};'>(UTC)</span></td></tr>"
            f"<tr style='background-color:{t['tbl_alt_bg']};'>"
            f"<td style='{td_k}'>GPS Stream</td>"
            f"<td style='{td_v}'><b>{p['n_pos']:,}</b> fixes{html.escape(aux_txt)}<br/>"
            f"<span style='color:{t['muted']}; font-size:7.5pt;'>{html.escape(str(p['p_span']))} (UTC)</span></td></tr>"
            f"<tr><td style='{td_k}'>Regional CRS</td>"
            f"<td style='{td_v}'><b>{html.escape(str(p['crs_label']))}</b></td></tr>"
            "</table>"
            f"<div style='margin-top:5px; font-size:7.8pt; color:{t['h3']};'>"
            "<b>Next:</b> Open <b>Merge</b> tab &rarr; click <b>Run Merge</b>.</div></div>"
        )

    def changeEvent(self, event: Optional[QEvent]) -> None:  # noqa: N802
        """Re-style InputTab summary table when QGIS UI theme changes."""
        super().changeEvent(event)
        if event is not None and event.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.StyleChange,
        ):
            self._render_input_summary_html()

    def reset_inputs(self) -> None:
        """Clear transient path inputs and reset summary widgets."""
        self._last_summary_payload = None
        self.measures_path_edit.clear()
        self.positions_path_edit.clear()
        self.kml_path_edit.clear()
        self.input_status_label.setText("No files loaded yet.")
        self.input_summary_text.clear()

    def restore_settings(self, settings: object, prefix: str) -> None:
        """Purge transient file path keys from QSettings and clear path inputs."""
        for transient in ("measures_path", "positions_path", "kml_path"):
            settings.remove(f"{prefix}/{transient}")  # type: ignore[attr-defined]
        self.reset_inputs()

    def save_settings(self, settings: object, prefix: str) -> None:
        """Input paths are intentionally session-transient and never persisted."""
        _ = (settings, prefix)

    def connect_settings_signals(self, callback: object) -> None:
        """No persistent QSettings signals on InputTab."""
        _ = callback
