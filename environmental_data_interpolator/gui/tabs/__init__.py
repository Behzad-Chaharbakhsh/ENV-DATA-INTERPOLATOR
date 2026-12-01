# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Modular 6-tab UI panels and backward-compatible dock method map."""

from __future__ import annotations

from .charts_tab import ChartsTab
from .info_tab import InfoTab
from .input_tab import InputTab
from .layers_tab import LayersTab
from .map_tab import MapTab
from .merge_tab import MergeTab

LEGACY_DOCK_METHOD_MAP: dict[str, tuple[str, str]] = {
    "_browse_measures_csv": ("input_panel", "browse_measures_csv"),
    "_browse_positions_csv": ("input_panel", "browse_positions_csv"),
    "_browse_kml_file": ("input_panel", "browse_kml_file"),
    "_import_from_folder": ("input_panel", "import_from_folder"),
    "_load_sample_data": ("input_panel", "load_sample_data"),
    "_load_from_folder_path": ("input_panel", "load_from_folder_path"),
    "_load_input_files": ("input_panel", "load_input_files"),
    "_try_auto_load_inputs": ("input_panel", "try_auto_load_inputs"),
    "_export_csv": ("merge_panel", "export_csv"),
    "_export_geojson": ("merge_panel", "export_geojson"),
    "_build_layers_bundle": ("layers_panel", "build_layers_bundle"),
    "_add_points_layer": ("layers_panel", "add_points_layer"),
    "_add_routes_layer": ("layers_panel", "add_routes_layer"),
    "_create_columns_layer": ("layers_panel", "create_columns_layer"),
    "_apply_symbology": ("layers_panel", "apply_symbology"),
    "_export_gpkg": ("layers_panel", "export_gpkg"),
    "_refresh_chart": ("charts_panel", "refresh_chart"),
    "_export_chart_png": ("charts_panel", "export_chart_png"),
    "_export_chart_svg": ("charts_panel", "export_chart_svg"),
    "_export_chart_pdf": ("charts_panel", "export_chart_pdf"),
    "_export_all_charts_zip": ("charts_panel", "export_all_charts_zip"),
    "_export_all_charts_zip_to_path": ("charts_panel", "export_all_charts_zip_to_path"),
    "_export_html_report": ("charts_panel", "export_html_report"),
    "_add_or_activate_basemap": ("map_panel", "add_or_activate_basemap"),
    "_start_extent_selection": ("map_panel", "start_extent_selection"),
    "_capture_extent_from_tool": ("map_panel", "capture_extent_from_tool"),
    "_use_current_canvas_extent": ("map_panel", "use_current_canvas_extent"),
    "_clear_export_extent": ("map_panel", "clear_export_extent"),
    "_export_map_png": ("map_panel", "export_map_png"),
    "_export_map_pdf": ("map_panel", "export_map_pdf"),
    "_export_map_svg": ("map_panel", "export_map_svg"),
    "_export_all_maps_zip": ("map_panel", "export_all_maps_zip"),
    "_export_all_maps_zip_to_path": ("map_panel", "export_all_maps_zip_to_path"),
}

__all__ = [
    "ChartsTab",
    "InfoTab",
    "InputTab",
    "LEGACY_DOCK_METHOD_MAP",
    "LayersTab",
    "MapTab",
    "MergeTab",
]
