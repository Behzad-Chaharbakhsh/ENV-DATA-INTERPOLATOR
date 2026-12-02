# Changelog

All notable changes to **Environmental Data Interpolator by BCH** (`environmental_data_interpolator`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.1.0] — 2026-12-02

### Added
- **Smart AutoPilot Mode (`Merge` Tab & `MergeEngine`):** Automatically infers environmental sensor cadence, holds multi-hour/multi-day indoor or desk stays when smartphone GNSS sleeps, and simplifies configuration by hiding manual threshold spinboxes unless unchecked.
- **Automatic OpenStreetMap Street Routing (`core/osm_fetcher.py`):** Downloads and locally caches walkable/drivable OpenStreetMap street ways for the campaign bounding box via `QgsNetworkAccessManager` (with automatic offline fallback), preventing reconstructed outdoor trajectories from cutting across building blocks.
- **Automatic Regional Metric CRS Configuration:** Detects and applies the appropriate metric projection (e.g., `EPSG:32632` for Turin) immediately on input ingestion and prior to first-click layer creation so maps never appear tilted or distorted in `EPSG:4326`.
- **Stationary Dwell Hub Cartography:** Summarizes stacked stationary readings into proportional bullseye markers with high-contrast callout badges displaying stay duration, reading count, and pollutant mean/maximum with explicit units, plus rich HTML Map Tips across point, route, and anchor layers.
- **Top-Positioned Cross-Validation Accuracy Card:** Displays spatial holdout benchmark metrics (`Typical Error`, `95% Zone Coverage`, and improvement vs. basic nearest-timestamp matching) with plain-language explanations at the top of the `Merge` results panel.
- **Aspect-Preserving HiDPI Interactive Chart Preview:** Renders all 6 diagnostic chart types cleanly across narrow and wide QGIS docks without font clipping or footer collisions, preserving live cursor `(UTC / Value)` inspection.

### Changed
- **Default Map Target Attribute & Exposure Surface:** Automatically selects the primary environmental pollutant (`PM2.5`, `NO2`, `PM10`, `VOC`) instead of diagnostic `confidence_score`, defaults Exposure Surface to **Stationary Dwell Hubs & Street Corridors** at `38%` translucent opacity so basemap streets remain legible, and keeps **95% Positional Uncertainty Ellipses** generated in the layer tree/GeoPackage while unchecked (`OFF`) by default.
- **Indoor GNSS Drift Clutter Suppression:** Hides short indoor Wi-Fi/GNSS bounce chords confined within major stationary hubs and automatically unchecks duplicate auxiliary `Reference KML/GPX` layers when primary position CSVs are loaded.
- **Theme-Adaptive High-DPI Dock UI:** Dynamically adapts all HTML summary tables, layer status cards, and helper hints to QGIS Light, Gray, and Night Mapping (Dark) `QPalette` themes with width-clamped vertical scrolling.
- **Official QGIS Plugin Repository Installation:** Updated `README.md` and `Info` tab to feature direct installation via the **Official QGIS Plugin Manager (`#7223`)** (`https://plugins.qgis.org/plugins/environmental_data_interpolator/`).

---

## [1.0.0] — 2026-12-01

### Added
- Initial public release of **Environmental Data Interpolator by BCH** (`QGIS 3.28+`, Qt5 & Qt6 compatible, zero external `pip` dependencies), approved on the Official QGIS Plugin Repository as Plugin `#7223`.
- Six-stage spatio-temporal pipeline: schema-adaptive CSV/GPX/KML/KMZ/GeoJSON ingestion, Karney (2013) WGS84 ellipsoidal geodesy, 5-pass multipath spike filtering, Huber IRLS stay-point clustering, 5-regime Space-Time Prism classification, Turn-Damped PCHIP / Joseph-stabilized Kalman–RTS / offline `qgis.analysis` HMM–Viterbi reconstruction, and empirically calibrated 95% uncertainty quantification with leak-free block cross-validation.
- Coordinated 6-layer GeoPackage/memory cartography, 9 policy-compliant basemap presets, A4/A3 vector PDF/SVG/300-DPI PNG print layout composer, dual-backend scientific charts, standalone HTML5 report generator, and native QGIS Processing Toolbox provider (`env_data_interpolator`).

[1.1.0]: https://github.com/Behzad-Chaharbakhsh/ENV-DATA-INTERPOLATOR/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Behzad-Chaharbakhsh/ENV-DATA-INTERPOLATOR/releases/tag/v1.0.0
