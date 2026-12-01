# Environmental Data Interpolator by BCH

**Environmental Data Interpolator by BCH** (`environmental_data_interpolator`, Version **1.0.0**) is a mathematically rigorous, publication-grade QGIS plugin (`QGIS 3.28+`, Qt5 & Qt6 compatible) for reconstructing urban mobile environmental sensor trajectories where GNSS position fixes are sparser and noisier than environmental measurement logs.

It runs **100% out-of-the-box on stock QGIS installations** across Windows, macOS, and Linux with **zero external `pip` package dependencies**.

---

## Key Capabilities

- **Schema-Adaptive Multi-Format Ingestion & Sanitization**
  - Imports Plume Labs Flow 2, Meteotracker, and generic air-quality CSVs alongside GNSS `.csv`, `.kml`/`.kmz`, `.gpx`, and `.geojson` tracks (parsed via GDAL/OGR).
  - Automatically deduplicates cloud-pagination duplicate rows, fuses co-timestamped GNSS fixes via inverse-variance weighting, and masks sensor firmware sentinel `AQI = 0` values on missing-PM rows.
- **Ellipsoidal Geodesy & Urban Multipath Filtering**
  - Uses exact WGS84 ellipsoidal geodesics (`QgsDistanceArea`) and antimeridian/Norway/Svalbard/polar-safe UTM or local Transverse Mercator metric projections.
  - Flags urban-canyon GNSS reflections and Wi-Fi/cell ping-pong spikes via an iterative kinematic & turning-angle outlier gate prior to clustering and interpolation.
- **5-Regime Space-Time Prism & Kinematic Reconstruction**
  - Classifies every timestamp into `exact_match`, `dwell_hold` (Huber M-estimator stay-point clusters), `transit_interpolated`, `boundary_hold`, or `unresolved_gap` (preventing false multi-hour/multi-kilometer stationary hotspots).
  - Reconstructs transit trajectories via **Turn-Damped Monotone Cubic Hermite (`PCHIP`)**, **Adaptive Rauch-Tung-Striebel (`RTS`) Kalman Smoothing**, or **Global Hidden Markov Model (`HMM`) Viterbi Map-Matching** (`Newson & Krumm 2009`) over **offline local QGIS road layers** (`qgis.analysis`) or **opt-in multi-profile OSRM** (`QgsNetworkAccessManager`).
- **Empirically Calibrated, Prism-Bounded 95% Uncertainty & Out-of-Fold Cross-Validation**
  - Computes anisotropic Brownian-Bridge + Space-Time Prism uncertainty (`sigma_along_m`, `sigma_cross_m`, `uncertainty_radius_95_m`, `azimuth_deg`, and `confidence_score` `0..100`) scaled with mode-stratified empirically calibrated quantiles and bounded by deterministic Space-Time Prism limits.
  - Evaluates strictly out-of-fold Leave-One-Out (`LOOCV`) and Stratified Contiguous-Block Holdouts (`60 s`, `180 s`, `300 s`) against both Linear Interpolation and Nearest-Anchor baselines.
- **Publication Cartography, Scientific Charts & HTML5 Reporting**
  - Builds a coordinated **6-layer GeoPackage/memory hierarchy** (*Sensor Measurements*, *Observed GPS Anchors*, *Directional Trajectory Segments*, *95% Positional Uncertainty*, *Urban Exposure Surface* — Hex Grid / Street Corridor / De-duplicated 2.5D Columns, and *Reference KML/GPX*) styled with perceptual `QgsStyle` color ramps and WHO 2021 / EU AQI reference thresholds.
  - Includes **9 policy-compliant basemap presets** (including street-level OSM Positron Light & Dark Matter raster pipes and an Offline Clean Graticule) and a vector **A4/A3 `QgsPrintLayout` composer** exporting PDF, SVG, 300-DPI PNG, and multi-field ZIP archives.
  - Generates **6 diagnostic chart types** across **6 visual themes** (dual-backend Matplotlib + pure-Qt `QPainter`/`QSvgGenerator` fallback) and a **self-contained offline HTML5 report** with inline vector SVGs.
- **Non-Blocking UI & Native QGIS Processing Provider**
  - Cancellable background `QgsTask` execution keeps QGIS responsive, while native Processing Toolbox algorithms (`env_data_interpolator`) support Graphical Modeler workflows, Batch Processing, and headless `qgis_process` automation.

---

## Installation

### 1. Install from Release ZIP (Recommended)
1. Download `environmental_data_interpolator.zip` (or build it via `python3 scripts/package_plugin.py`).
2. In **QGIS Desktop** (`3.28` or newer), open **Plugins → Manage and Install Plugins… → Install from ZIP**, select `environmental_data_interpolator.zip`, and click **Install Plugin**.

### 2. Official QGIS Plugin Repository (Submitted — Pending Review)
`v1.0.0` has been submitted to `plugins.qgis.org`. Once approved by QGIS repository maintainers, search for **`Environmental Data Interpolator by BCH`** under **Plugins → Manage and Install Plugins… → All**.

### 3. Development / Profile Installation
Copy the `environmental_data_interpolator/` package directory into your active QGIS profile plugins folder (`<QGIS_profile>/python/plugins/environmental_data_interpolator`), restart QGIS, and enable the plugin in **Plugins → Manage and Install Plugins**.

---

## Quick Start & Usage

### Interactive 6-Tab Workspace
Open the dock via **Vector → Environmental Data Interpolator by BCH** or the main toolbar icon:
1. **Input**: Select your environmental CSV and GNSS CSV/KML/GPX/GeoJSON files, or click **Load Sample Data** to load the bundled Turin metropolitan campaign dataset.
2. **Merge**: Choose the reconstruction method (`Auto Hybrid`, `Offline QGIS Road Network`, `Turn-Damped PCHIP`, `Adaptive Kalman-RTS`, etc.), optionally pick a local Line road layer, click **Run Merge** (or **Run Cross-Validation**), and export typed CSV or RFC 7946 GeoJSON (`points`, `routes`, `uncertainty`).
3. **QGIS**: Click **Build 6-Layer Group** to add the styled trajectory hierarchy (with optional `.gpkg` style persistence, exposure hex/corridor/2.5D surfaces, and WHO 2021 / EU AQI bands).
4. **Charts**: Preview all 6 diagnostic chart types interactively and export PNG, vector SVG, vector PDF, All-Charts ZIP, or a standalone HTML5 report.
5. **Map**: Activate a compliant basemap preset, frame the extent, and export vector PDF, vector SVG, 300-DPI PNG, or All-Field Maps ZIP layouts.
6. **Info**: Inspect methodology notes, academic citation metadata, and license terms.

### QGIS Processing Toolbox & `qgis_process` CLI
Open **Processing → Toolbox → Environmental Data Interpolator** to run:
- `env_data_interpolator:reconstruct_trajectory` — Reconstruct Environmental Trajectory
- `env_data_interpolator:cross_validate_trajectory` — Cross-Validate Trajectory Accuracy
- `env_data_interpolator:export_publication_outputs` — Export Publication Maps, Charts & HTML5 Report

---

## Citation

Citation is appreciated when the plugin contributes to a publication, thesis, technical report, or presentation:

> Behzad Chaharbakhsh. *Environmental Data Interpolator by BCH*. Version 1.0.0. 2026.

Machine-readable citation metadata is available in `CITATION.cff`. Citation is a request and is not an additional condition of the GNU GPL.

---

## Developer

- **Developer:** Behzad Chaharbakhsh (`b.chaharbakhsh@studenti.polito.it`)
- **GitHub:** https://github.com/Behzad-Chaharbakhsh

*Independent personal open-source project developed solely by Behzad Chaharbakhsh, without institutional affiliation, sponsorship, or endorsement.*

---

## License

Copyright (C) 2026 Behzad Chaharbakhsh.

The software is licensed under the GNU General Public License, version 3 or later (`GPL-3.0-or-later`). See `LICENSE` for the complete license text.
