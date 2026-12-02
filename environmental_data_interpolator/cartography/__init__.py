# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Public exports for the Publication Cartography, Basemaps & Print Layout Engine."""

from __future__ import annotations

from .basemaps import (
    BASEMAP_PRESETS,
    BasemapManager,
    add_or_activate_basemap,
    get_basemap_attribution,
)
from .compat import (
    QAction,
    coerce_qgs_attribute,
    is_layer_alive,
    is_project_alive,
    make_qgs_field,
    normalize_field_kind,
    resolve_safe_export_dir,
    save_layer_default_style,
)
from .layers import (
    LayerBundle,
    build_trajectory_layers,
    pick_default_target_field,
)
from .print_layout import (
    PrintLayoutComposer,
    export_all_field_maps_zip,
    export_publication_map,
)
from .symbology import (
    OKABE_ITO_PALETTE,
    SUPPORTED_CLASSIFICATIONS,
    SUPPORTED_COLOR_RAMPS,
    StationaryHubSummary,
    apply_publication_symbology,
    resolve_color_ramp,
    resolve_who_aqi_bands,
    summarize_stationary_hubs,
)

__all__ = [
    "BASEMAP_PRESETS",
    "BasemapManager",
    "LayerBundle",
    "OKABE_ITO_PALETTE",
    "PrintLayoutComposer",
    "QAction",
    "SUPPORTED_CLASSIFICATIONS",
    "SUPPORTED_COLOR_RAMPS",
    "StationaryHubSummary",
    "add_or_activate_basemap",
    "apply_publication_symbology",
    "build_trajectory_layers",
    "coerce_qgs_attribute",
    "export_all_field_maps_zip",
    "export_publication_map",
    "get_basemap_attribution",
    "is_layer_alive",
    "is_project_alive",
    "make_qgs_field",
    "normalize_field_kind",
    "pick_default_target_field",
    "resolve_color_ramp",
    "resolve_safe_export_dir",
    "resolve_who_aqi_bands",
    "save_layer_default_style",
    "summarize_stationary_hubs",
]
