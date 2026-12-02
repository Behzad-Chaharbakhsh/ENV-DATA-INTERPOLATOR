# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 5 ('Info'): Author identity, scientific overview, citation request & GPL-3.0-or-later."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from qgis.PyQt.QtCore import QEvent
from qgis.PyQt.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..widgets.branding import (
    OWNER_GITHUB_URL,
    PLUGIN_GITHUB_URL,
    ClickableImageLabel,
    resolve_panel_theme,
)

if TYPE_CHECKING:
    from ..dock_widget import EnvDataInterpolatorDock


def _build_info_overview_html(widget: Optional[QWidget] = None) -> str:
    t = resolve_panel_theme(widget, use_base_role=True)
    c_style = (
        f"background-color:{t['code_bg']}; color:{t['code_fg']}; "
        "padding:1px 4px; border-radius:3px;"
    )
    a_style = f"color:{t['link']};"
    return f"""
<div style="font-family: sans-serif; line-height: 1.55; color: {t['text']};">
  <h3 style="margin-top: 0; color: {t['h3']};">
    Environmental Data Interpolator by BCH — v1.1.0
  </h3>
  <p>
    Smart, publication-grade spatio-temporal trajectory reconstruction, street-network map-matching,
    uncertainty quantification, spatial cross-validation, and cartographic visualization for urban
    mobile environmental sensor campaigns in QGIS 3.28+ (Qt5 &amp; Qt6 compatible, zero external
    <code style="{c_style}">pip</code> packages required).
  </p>

  <h4 style="color: {t['h4']};">What This Plugin Does For You</h4>
  <ul>
    <li><b>Smart AutoPilot &amp; Data Cleaning:</b> Automatically loads Plume Labs Flow / Flow 2 and
        generic air-quality CSVs alongside GPS tracks (CSV, KML/KMZ, GPX, GeoJSON), removes duplicate
        timestamps, cleans sensor warm-up <code style="{c_style}">AQI = 0</code> errors, and filters
        out noisy building-bounce GPS spikes.</li>
    <li><b>Street-Smart Location Reconstruction:</b> Automatically downloads and caches OpenStreetMap
        streets for your study area so missing locations between GPS points follow real streets
        instead of cutting through buildings, and sets the regional metric CRS (such as
        <code style="{c_style}">EPSG:32632</code> for Turin) so maps never look tilted or stretched.</li>
    <li><b>Stationary Stay Hubs &amp; Clean Cartography:</b> Summarizes multi-hour indoor/desk stays
        with clean callout badges (stay duration, sample count, average &amp; peak values) while
        keeping 95% uncertainty ellipses available as an optional layer (hidden by default).</li>
    <li><b>Charts, Cross-Validation &amp; Publication Exports:</b> Exports multi-layer GeoPackages,
        high-DPI vector PDF/SVG/PNG maps, diagnostic charts, standalone HTML5 reports, and native
        QGIS Processing Toolbox algorithms (<code style="{c_style}">env_data_interpolator</code>).</li>
  </ul>

  <h4 style="color: {t['h4']};">Academic Citation &amp; Official QGIS Repository</h4>
  <p>
    Behzad Chaharbakhsh. <i>Environmental Data Interpolator by BCH</i>. Version 1.1.0. 2026.
    Official QGIS Plugin <a style="{a_style}"
    href="https://plugins.qgis.org/plugins/environmental_data_interpolator/">#7223</a> &middot;
    GitHub: <a style="{a_style}" href="{PLUGIN_GITHUB_URL}">{PLUGIN_GITHUB_URL}</a>.
    <br/>
    <span style="color: {t['muted']};"><i>Machine-readable metadata is bundled in
    <code style="{c_style}">CITATION.cff</code>. Citation is a request and is not an additional
    condition of the GNU GPL.</i></span>
  </p>

  <h4 style="color: {t['h4']};">Institutional Disclaimer &amp; License</h4>
  <p>
    This is an independent open-source software project developed solely by Behzad Chaharbakhsh
    in a personal capacity, without institutional affiliation, sponsorship, or endorsement.
    Licensed under the <b>GNU General Public License v3.0 or later
    (<code style="{c_style}">GPL-3.0-or-later</code>)</b>; see bundled
    <code style="{c_style}">LICENSE</code> for complete terms.
  </p>
</div>
"""


class InfoTab(QWidget):
    """Modular Info tab presenting author credentials, methodology overview, and license."""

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

        author_group = QGroupBox("Developer && Contact", self)
        a_row = QHBoxLayout(author_group)
        a_row.setSpacing(14)

        svg_path = Path(self.dock.plugin_dir) / "assets" / "bch_icon.svg"
        self.bch_brand_label = ClickableImageLabel(
            url=PLUGIN_GITHUB_URL,
            svg_path=svg_path,
            parent=author_group,
        )
        self.bch_brand_label.setFixedSize(82, 82)
        a_row.addWidget(self.bch_brand_label, 0)

        self.bio_label = QLabel(author_group)
        self.bio_label.setWordWrap(True)
        self.bio_label.setOpenExternalLinks(True)
        a_row.addWidget(self.bio_label, 1)
        layout.addWidget(author_group)

        self.about_browser = QTextBrowser(self)
        self.about_browser.setOpenExternalLinks(True)
        self.about_browser.setMinimumHeight(280)
        layout.addWidget(self.about_browser, 1)
        self.refresh_theme_styles()

    def refresh_theme_styles(self) -> None:
        """Re-render InfoTab HTML using high-contrast colors matching the active QGIS theme."""
        win_t = resolve_panel_theme(self, use_base_role=False)
        link_col = "#60a5fa" if win_t["hint_accent"] == "#5eead4" else "#1d4ed8"
        self.bio_label.setText(
            f"<span style='color:{win_t['hint_fg']};'>"
            "<b>Behzad Chaharbakhsh</b><br/>"
            "Independent Researcher &amp; Geospatial Software Developer<br/>"
            f"Email: <a style='color:{link_col};' href='mailto:b.chaharbakhsh@studenti.polito.it'>"
            "b.chaharbakhsh@studenti.polito.it</a> &nbsp;|&nbsp; "
            f"GitHub: <a style='color:{link_col};' href='{OWNER_GITHUB_URL}'>"
            "Behzad-Chaharbakhsh</a></span>"
        )
        self.about_browser.setHtml(_build_info_overview_html(self.about_browser))

    def changeEvent(self, event: Optional[QEvent]) -> None:  # noqa: N802
        """Automatically adapt text contrast when the user changes QGIS UI theme."""
        super().changeEvent(event)
        if event is not None and event.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.StyleChange,
        ):
            self.refresh_theme_styles()

    def restore_settings(self, settings: object, prefix: str) -> None:
        """No persistent QSettings state on InfoTab."""
        _ = (settings, prefix)

    def save_settings(self, settings: object, prefix: str) -> None:
        """No persistent QSettings state on InfoTab."""
        _ = (settings, prefix)

    def connect_settings_signals(self, callback: object) -> None:
        """No persistent QSettings signals on InfoTab."""
        _ = callback
