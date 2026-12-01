# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tab 5 ('Info'): Author identity, scientific overview, citation request & GPL-3.0-or-later."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from qgis.PyQt.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..widgets.branding import OWNER_GITHUB_URL, PLUGIN_GITHUB_URL, ClickableImageLabel

if TYPE_CHECKING:
    from ..dock_widget import EnvDataInterpolatorDock

_INFO_OVERVIEW_HTML = f"""
<div style="font-family: sans-serif; line-height: 1.5; color: #1e293b;">
  <h3 style="margin-top: 0; color: #0f766e;">
    Environmental Data Interpolator by BCH — v1.0.0
  </h3>
  <p>
    Publication-grade spatio-temporal trajectory reconstruction, uncertainty quantification,
    spatial cross-validation, and cartographic visualization for urban mobile environmental
    sensor campaigns in QGIS 3.28+ (Qt5 &amp; Qt6 compatible, zero external <code>pip</code>
    packages required).
  </p>

  <h4 style="color: #155e75;">Core Mathematical &amp; Geospatial Capabilities</h4>
  <ul>
    <li><b>Adaptive Ingestion &amp; Hygiene:</b> Plume Labs Flow 2, Meteotracker, generic AQ CSV,
        KML/KMZ, GPX, and GeoJSON parsing with duplicate removal, inverse-variance co-timestamp
        fusion, and firmware sentinel <code>AQI = 0</code> masking.</li>
    <li><b>Ellipsoidal Geodesy &amp; Spike Filtering:</b> Exact WGS84 <code>QgsDistanceArea</code>
        geodesics, antimeridian/polar-safe metric projections, and iterative kinematic/angle
        multipath outlier gating.</li>
    <li><b>5-Regime Space-Time Prism &amp; Kinematic Reconstructors:</b> Huber M-estimator
        Stay-Point clustering, Turn-Damped Monotone Cubic Hermite (<code>PCHIP</code>),
        Adaptive Rauch-Tung-Striebel (<code>RTS</code>) Kalman smoothing, and Global HMM Viterbi
        map-matching over offline PyQGIS road layers or opt-in multi-profile OSRM.</li>
    <li><b>Conformal 95% Uncertainty &amp; Cross-Validation:</b> Anisotropic Brownian-Bridge
        ellipses calibrated via finite-sample conformal quantiles plus automated LOOCV and
        60s / 180s / 300s block-holdout benchmarks.</li>
    <li><b>Publication Outputs &amp; Processing Toolbox:</b> 6-layer GeoPackage cartography,
        WHO 2021 / EU AQI bands, vector PDF/SVG/PNG print layouts, 6 diagnostic chart types,
        standalone HTML5 report, and native Processing provider
        (<code>env_data_interpolator</code>).</li>
  </ul>

  <h4 style="color: #155e75;">Academic Citation</h4>
  <p>
    Behzad Chaharbakhsh. <i>Environmental Data Interpolator by BCH</i>. Version 1.0.0. 2026.
    Repository: <a href="{PLUGIN_GITHUB_URL}">{PLUGIN_GITHUB_URL}</a>.
    <br/>
    <i>Machine-readable metadata is bundled in <code>CITATION.cff</code>.
    Citation is a request and is not an additional condition of the GNU GPL.</i>
  </p>

  <h4 style="color: #155e75;">Institutional Disclaimer &amp; License</h4>
  <p>
    This is an independent open-source software project developed solely by Behzad Chaharbakhsh
    in a personal capacity, without institutional affiliation, sponsorship, or endorsement.
    Licensed under the <b>GNU General Public License v3.0 or later (<code>GPL-3.0-or-later</code>)</b>;
    see bundled <code>LICENSE</code> for complete terms.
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

        bio_label = QLabel(
            "<b>Behzad Chaharbakhsh</b><br/>"
            "Independent Researcher &amp; Geospatial Software Developer<br/>"
            "Email: <a href='mailto:b.chaharbakhsh@studenti.polito.it'>"
            "b.chaharbakhsh@studenti.polito.it</a> &nbsp;|&nbsp; "
            f"GitHub: <a href='{OWNER_GITHUB_URL}'>Behzad-Chaharbakhsh</a>",
            author_group,
        )
        bio_label.setWordWrap(True)
        bio_label.setOpenExternalLinks(True)
        a_row.addWidget(bio_label, 1)
        layout.addWidget(author_group)

        self.about_browser = QTextBrowser(self)
        self.about_browser.setOpenExternalLinks(True)
        self.about_browser.setHtml(_INFO_OVERVIEW_HTML)
        self.about_browser.setMinimumHeight(280)
        layout.addWidget(self.about_browser, 1)

    def restore_settings(self, settings: object, prefix: str) -> None:
        """No persistent QSettings state on InfoTab."""
        _ = (settings, prefix)

    def save_settings(self, settings: object, prefix: str) -> None:
        """No persistent QSettings state on InfoTab."""
        _ = (settings, prefix)

    def connect_settings_signals(self, callback: object) -> None:
        """No persistent QSettings signals on InfoTab."""
        _ = callback
