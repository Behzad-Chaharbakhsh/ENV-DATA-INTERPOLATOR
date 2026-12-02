# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic spatio-temporal trajectory reconstruction orchestrator (MergeEngine)."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import replace
import inspect
import math
from typing import Callable, Optional, Sequence

import numpy as np
from qgis.core import QgsFeedback, QgsVectorLayer

from .filters import (
    DwellCluster,
    classify_measure_record,
    compute_local_anchor_modes,
    detect_stay_points,
    filter_multipath_outliers,
    is_dwell_interval,
    is_transit_interval,
    segment_sessions,
)
from .geodesy import (
    MetricProjector,
    cumulative_arc_lengths_m,
    ellipsoidal_polyline_length_m,
    safe_azimuth_deg,
)
from .interpolators import (
    RAYLEIGH_Q95_UNIT,
    HermiteSessionCurve,
    calibrate_conformal_q95_by_mode,
    compute_unnormalized_sigmas,
    scale_uncertainty_to_95,
)
from .io_handlers import (
    build_field_order,
    format_utc,
    fuse_cotimestamped_positions,
    infer_field_types,
    sanitize_measure_records,
)
from .models import (
    EngineOptions,
    LonLat,
    MeasureRecord,
    MergeDiagnostics,
    MergedRecord,
    MergeResult,
    PositionRecord,
    TrajectorySegment,
)
from .osm_fetcher import OverpassStreetFetcher
from .routing import LocalNetworkMatcher, OsrmNetworkMatcher, ParameterizedRoute, TransitRunInput

VALID_INTERPOLATION_METHODS: frozenset[str] = frozenset(
    {
        "auto_hybrid",
        "auto_osm_network",
        "offline_hmm_network",
        "online_osrm_network",
        "turn_damped_pchip",
        "kalman_rts",
        "corridor_metro",
        "linear_baseline",
    }
)


def infer_smart_engine_options(
    measures: Sequence[MeasureRecord],
    positions: Sequence[PositionRecord],
    all_en: np.ndarray,
    options: EngineOptions,
) -> EngineOptions:
    """Adapt engine thresholds to empirical sensor cadence, GNSS accuracy, and sparse app gaps."""
    m_ts = np.fromiter((float(m.timestamp) for m in measures), dtype=np.float64, count=len(measures))
    if len(m_ts) >= 2:
        m_diffs = np.diff(np.sort(m_ts))
        pos_m_diffs = m_diffs[m_diffs > 0.5]
        med_m_dt = float(np.median(pos_m_diffs)) if len(pos_m_diffs) > 0 else 60.0
    else:
        med_m_dt = 60.0

    exact_s = max(float(options.exact_match_seconds), min(20.0, max(6.0, round(0.25 * med_m_dt, 1))))

    accs = np.fromiter((float(p.accuracy_m) for p in positions), dtype=np.float64, count=len(positions))
    med_acc = float(np.median(accs)) if len(accs) > 0 else 8.0
    step_floor = 32.0
    if len(all_en) >= 3:
        steps = np.hypot(np.diff(all_en[:, 0]), np.diff(all_en[:, 1]))
        short_steps = steps[(steps >= 5.0) & (steps <= 55.0)]
        if len(short_steps) >= 5:
            step_floor = max(32.0, min(46.0, float(np.percentile(short_steps, 40.0)) * 1.15))
    dwell_rad = round(max(float(options.dwell_radius_m), min(52.0, max(step_floor, 2.5 * med_acc))), 1)

    return replace(
        options,
        exact_match_seconds=exact_s,
        dwell_radius_m=dwell_rad,
        max_dwell_gap_seconds=max(float(options.max_dwell_gap_seconds), 7200.0),
        max_interpolation_gap_seconds=max(float(options.max_interpolation_gap_seconds), 10800.0),
        extended_dwell_max_gap_seconds=max(float(options.extended_dwell_max_gap_seconds), 172800.0),
        extended_dwell_radius_m=max(float(options.extended_dwell_radius_m), max(85.0, 2.0 * dwell_rad)),
    )


def _invoke_progress_callback(
    callback: Optional[Callable[..., object]],
    message: str,
    percent: int,
) -> None:
    """Invoke either a 2-arg (message, percent) or 1-arg (percent) progress callback."""
    if callback is None:
        return
    pct = max(0, min(100, int(percent)))
    sig = None
    try:
        sig = inspect.signature(callback)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if not has_varargs and len(pos_params) == 1:
            callback(pct)
            return

    try:
        callback(str(message), pct)
    except TypeError:
        callback(pct)


class _DualMergeMethod:
    """Descriptor allowing both MergeEngine.merge(...) and MergeEngine(...).merge(...)."""

    def __init__(self, func: Callable[..., MergeResult]) -> None:
        self._func = func

    def __get__(
        self,
        instance: Optional["MergeEngine"],
        owner: Optional[type] = None,
    ) -> Callable[..., MergeResult]:
        target = instance if instance is not None else (owner() if owner is not None else MergeEngine())
        return self._func.__get__(target, owner or type(target))


def _align_untimestamped_positions(
    positions: Sequence[PositionRecord],
    t_min: float,
    t_max: float,
) -> list[PositionRecord]:
    """Map untimestamped geometry tracks proportionally by cumulative geodesic arc-length."""
    n_pos = len(positions)
    if n_pos == 0:
        return []
    coords = [LonLat(lon=float(p.longitude), lat=float(p.latitude)) for p in positions]
    cum_s = cumulative_arc_lengths_m(coords)
    total_s = float(cum_s[-1]) if len(cum_s) > 0 else 0.0
    raw_span_t = float(t_max - t_min)
    if raw_span_t > 0.0:
        span_t = raw_span_t
    elif n_pos > 1:
        span_t = max(float(n_pos - 1), total_s / 5.0)
    else:
        span_t = 0.0

    aligned: list[PositionRecord] = []
    for idx, pos in enumerate(positions):
        if total_s > 1e-6 and span_t > 0.0:
            frac = float(cum_s[idx]) / total_s
        else:
            frac = idx / float(max(1, n_pos - 1))
        ts_val = min(253402300799.0, max(0.0, float(t_min + frac * span_t)))
        raw_copy = {k: v for k, v in pos.raw.items() if k != "_untimestamped"}
        raw_copy["_arc_length_aligned"] = "true"
        aligned.append(
            PositionRecord(
                source_row=int(pos.source_row),
                timestamp=ts_val,
                datetime_utc=format_utc(ts_val),
                latitude=float(pos.latitude),
                longitude=float(pos.longitude),
                accuracy_m=max(float(pos.accuracy_m), 15.0),
                speed_mps=pos.speed_mps,
                altitude_m=pos.altitude_m,
                is_outlier=False,
                outlier_reason="",
                raw=raw_copy,
            )
        )
    return aligned


def _anchor_local_azimuth_and_speed(
    idx: int,
    clean_en: np.ndarray,
    clean_ts: np.ndarray,
    session_ids: np.ndarray,
    is_stationary: bool,
) -> tuple[float, float]:
    if is_stationary or len(clean_en) < 2:
        return 0.0, 0.0
    m_pos = len(clean_en)
    vecs: list[np.ndarray] = []
    spds: list[float] = []
    if idx + 1 < m_pos and session_ids[idx + 1] == session_ids[idx]:
        dv = clean_en[idx + 1] - clean_en[idx]
        dt = max(1e-6, float(clean_ts[idx + 1] - clean_ts[idx]))
        d = float(np.hypot(dv[0], dv[1]))
        if d > 1e-6:
            vecs.append(dv / d)
            spds.append(d / dt)
    if idx - 1 >= 0 and session_ids[idx - 1] == session_ids[idx]:
        dv = clean_en[idx] - clean_en[idx - 1]
        dt = max(1e-6, float(clean_ts[idx] - clean_ts[idx - 1]))
        d = float(np.hypot(dv[0], dv[1]))
        if d > 1e-6:
            vecs.append(dv / d)
            spds.append(d / dt)
    if not vecs:
        return 0.0, 0.0
    mean_v = np.mean(vecs, axis=0)
    az = safe_azimuth_deg(float(mean_v[0]), float(mean_v[1]))
    spd = float(sum(spds) / len(spds))
    return az, round(spd, 4)


class MergeEngine:
    """Unified spatio-temporal trajectory reconstruction and uncertainty engine."""

    def __init__(self, progress_callback: Optional[Callable[..., object]] = None) -> None:
        self.progress_callback = progress_callback

    @_DualMergeMethod
    def merge(
        self,
        measures: Sequence[MeasureRecord],
        positions: Sequence[PositionRecord],
        measure_fields: Sequence[str],
        options: EngineOptions = EngineOptions(),
        road_layer: Optional[QgsVectorLayer] = None,
        feedback: Optional[QgsFeedback] = None,
        progress_callback: Optional[Callable[..., object]] = None,
    ) -> MergeResult:
        """Reconstruct sensor trajectory, segments, conformal R95 ellipses, and diagnostics."""
        if not measures:
            raise ValueError("Cannot merge empty measurement sequence.")
        if not positions:
            raise ValueError("Cannot merge empty position sequence.")

        method_opt = (options.interpolation_method or "auto_hybrid").strip().lower()
        if method_opt not in VALID_INTERPOLATION_METHODS:
            raise ValueError(
                f"Unsupported interpolation_method {options.interpolation_method!r}; "
                f"expected one of {sorted(VALID_INTERPOLATION_METHODS)}."
            )

        active_cb = progress_callback if progress_callback is not None else self.progress_callback
        messages: list[str] = []

        def _notify(msg: str, pct: int) -> bool:
            _invoke_progress_callback(active_cb, msg, pct)
            if feedback is not None:
                feedback.setProgress(float(max(0, min(100, pct))))
                if feedback.isCanceled():
                    return False
            return True

        field_order = build_field_order(measure_fields)
        if not _notify("Sanitizing measurements and GNSS positions...", 5):
            return self._empty_canceled_result(field_order, len(measures), len(positions), messages)

        sanitized_measures, ingest_stats = sanitize_measure_records(
            measures,
            measure_fields,
            mask_sentinel_zeros=bool(options.mask_sentinel_zeros),
            deduplicate=bool(options.deduplicate_measures),
        )
        if not sanitized_measures:
            raise ValueError("No valid measurement rows remain after sanitization.")

        raw_pos_count = len(positions)
        if all(p.raw.get("_untimestamped") == "true" for p in positions):
            working_positions = _align_untimestamped_positions(
                positions,
                t_min=float(sanitized_measures[0].timestamp),
                t_max=float(sanitized_measures[-1].timestamp),
            )
            messages.append(
                "Aligned untimestamped track geometry proportionally by cumulative "
                "geodesic arc-length across measurement timespan."
            )
        else:
            working_positions = list(positions)

        fused_positions = fuse_cotimestamped_positions(working_positions)
        if not fused_positions:
            raise ValueError("No valid WGS84 position coordinates remain after sanitization.")

        projector = MetricProjector.from_positions(fused_positions)
        pos_lats = np.fromiter((p.latitude for p in fused_positions), dtype=np.float64, count=len(fused_positions))
        pos_lons = np.fromiter((p.longitude for p in fused_positions), dtype=np.float64, count=len(fused_positions))
        all_en = projector.to_metric_many(pos_lats, pos_lons)

        if bool(getattr(options, "smart_autopilot", False)):
            options = infer_smart_engine_options(sanitized_measures, fused_positions, all_en, options)
            messages.append(
                f"Smart AutoPilot: adapted dwell_radius={options.dwell_radius_m:.1f} m, "
                f"extended stationary hold <={options.extended_dwell_max_gap_seconds / 3600.0:.0f} h "
                f"(<={options.extended_dwell_radius_m:.0f} m), "
                f"transit gap <={options.max_interpolation_gap_seconds / 60.0:.0f} min."
            )

        if not _notify("Filtering GNSS multipath spikes...", 18):
            return self._empty_canceled_result(
                field_order,
                ingest_stats["total_measures_raw"],
                raw_pos_count,
                messages,
                epsg=projector.detected_epsg,
            )

        clean_positions, flagged_outliers, keep_mask = filter_multipath_outliers(
            fused_positions,
            all_en,
            options,
        )
        clean_en = all_en[keep_mask]
        m_clean = len(clean_positions)
        clean_ts = np.fromiter((p.timestamp for p in clean_positions), dtype=np.float64, count=m_clean)
        clean_sigmas = np.maximum(
            np.fromiter((p.accuracy_m for p in clean_positions), dtype=np.float64, count=m_clean),
            1.0,
        )

        if flagged_outliers:
            messages.append(f"Flagged {len(flagged_outliers)} GNSS multipath/cellular spike outliers.")

        if not _notify("Detecting Stay-Point hubs and trajectory sessions...", 30):
            return self._partial_canceled_result(
                records=[],
                segments=[],
                clean_positions=clean_positions,
                flagged_outliers=flagged_outliers,
                field_order=field_order,
                ingest_stats=ingest_stats,
                raw_pos_count=raw_pos_count,
                dwell_count=0,
                q95_map={},
                epsg=projector.detected_epsg,
                messages=messages,
            )

        cluster_ids, clusters = detect_stay_points(clean_positions, clean_en, projector, options)
        session_ids = segment_sessions(clean_en, clean_ts, cluster_ids, options)
        local_anchor_modes = compute_local_anchor_modes(
            clean_positions,
            clean_en,
            clean_ts,
            cluster_ids,
            session_ids,
            options,
        )

        # Build per-session free-space fallback curves
        if method_opt in {"kalman_rts", "turn_damped_pchip", "corridor_metro", "linear_baseline"}:
            free_space_method = method_opt
        else:
            free_space_method = "auto_hybrid"

        session_slices: dict[int, tuple[int, int, HermiteSessionCurve]] = {}
        if m_clean > 0:
            s_idx = 0
            while s_idx < m_clean:
                s_end = s_idx
                cur_sid = int(session_ids[s_idx])
                while s_end + 1 < m_clean and int(session_ids[s_end + 1]) == cur_sid:
                    s_end += 1
                curve = HermiteSessionCurve(
                    en_coords=clean_en[s_idx:s_end + 1],
                    timestamps=clean_ts[s_idx:s_end + 1],
                    sigmas=clean_sigmas[s_idx:s_end + 1],
                    cluster_ids=cluster_ids[s_idx:s_end + 1],
                    projector=projector,
                    method=free_space_method,
                )
                session_slices[cur_sid] = (s_idx, s_end, curve)
                s_idx = s_end + 1

        # Identify transit intervals & optional network map-matching
        transit_interval_modes: dict[int, str] = {}
        for k in range(max(0, m_clean - 1)):
            if session_ids[k] != session_ids[k + 1]:
                continue
            dt_k = float(clean_ts[k + 1] - clean_ts[k])
            d_k = float(np.hypot(*(clean_en[k + 1] - clean_en[k])))
            same_cl = bool(cluster_ids[k] > 0 and cluster_ids[k] == cluster_ids[k + 1])
            if is_dwell_interval(d_k, dt_k, same_cl, options):
                continue
            ok_tr, t_mode = is_transit_interval(d_k, dt_k, options)
            if ok_tr:
                transit_interval_modes[k] = t_mode

        network_routes: dict[int, ParameterizedRoute] = {}
        if not _notify("Reconstructing transit curves and map-matching...", 48):
            return self._partial_canceled_result(
                records=[],
                segments=[],
                clean_positions=clean_positions,
                flagged_outliers=flagged_outliers,
                field_order=field_order,
                ingest_stats=ingest_stats,
                raw_pos_count=raw_pos_count,
                dwell_count=len(clusters),
                q95_map={},
                epsg=projector.detected_epsg,
                messages=messages,
            )

        eff_road_layer = road_layer
        want_auto_osm = (
            eff_road_layer is None
            and bool(transit_interval_modes)
            and (
                method_opt == "auto_osm_network"
                or (
                    method_opt in {"auto_hybrid", "offline_hmm_network"}
                    and bool(getattr(options, "auto_fetch_osm_streets", False))
                )
            )
        )
        if want_auto_osm:
            _notify("Downloading / loading OpenStreetMap street network...", 52)
            osm_lyr, osm_msg = OverpassStreetFetcher.fetch_road_layer(
                positions=clean_positions,
                projector=projector,
                transit_leg_indices=sorted(transit_interval_modes.keys()),
                overpass_url=str(getattr(options, "overpass_url", "") or ""),
                feedback=feedback,
            )
            messages.append(osm_msg)
            if osm_lyr is not None:
                eff_road_layer = osm_lyr

        want_local = (method_opt in {"offline_hmm_network", "auto_osm_network"}) or (
            method_opt == "auto_hybrid" and eff_road_layer is not None
        )
        want_osrm = (not want_local or eff_road_layer is None) and (
            method_opt == "online_osrm_network"
            or (
                method_opt in {"auto_hybrid", "auto_osm_network"}
                and bool(options.prefer_network)
                and bool(options.osrm_base_url.strip())
            )
        )

        transit_runs, run_interval_indices = self._build_transit_runs(
            clean_positions=clean_positions,
            clean_en=clean_en,
            cluster_ids=cluster_ids,
            transit_interval_modes=transit_interval_modes,
        )

        if want_local and eff_road_layer is not None:
            bounds = (
                (
                    float(np.min(clean_en[:, 0])),
                    float(np.min(clean_en[:, 1])),
                    float(np.max(clean_en[:, 0])),
                    float(np.max(clean_en[:, 1])),
                )
                if m_clean > 0
                else None
            )
            local_matcher = LocalNetworkMatcher(
                road_layer=eff_road_layer,
                projector=projector,
                trajectory_bounds_metric=bounds,
                max_snap_distance_m=float(options.max_snap_distance_m),
            )
            if not local_matcher.is_ready:
                messages.append(
                    "Supplied road_layer is empty or invalid; falling back to free-space interpolation."
                )
            elif transit_runs:
                matched_by_run = local_matcher.match_runs(transit_runs, feedback=feedback)
                for r_id, leg_list in matched_by_run.items():
                    k_indices = run_interval_indices[r_id]
                    for leg_i, route_obj in enumerate(leg_list):
                        if route_obj is not None:
                            network_routes[k_indices[leg_i]] = route_obj
        elif want_local and eff_road_layer is None and not want_auto_osm and not want_osrm:
            messages.append(
                "offline_hmm_network requested without road_layer; falling back to free-space interpolation."
            )

        if not network_routes and want_osrm:
            if not options.osrm_base_url.strip():
                messages.append(
                    "online_osrm_network requested with empty osrm_base_url; falling back to free-space interpolation."
                )
            else:
                osrm_matcher = OsrmNetworkMatcher(
                    base_url=options.osrm_base_url,
                    projector=projector,
                    max_snap_distance_m=float(options.max_snap_distance_m),
                )
                if not osrm_matcher.is_ready:
                    messages.append(
                        "Invalid osrm_base_url configured; falling back to free-space interpolation."
                    )
                elif transit_runs:
                    matched_by_run = osrm_matcher.match_runs(transit_runs, feedback=feedback)
                    matched_any = False
                    for r_id, leg_list in matched_by_run.items():
                        k_indices = run_interval_indices[r_id]
                        for leg_i, route_obj in enumerate(leg_list):
                            if route_obj is not None:
                                network_routes[k_indices[leg_i]] = route_obj
                                matched_any = True
                    if not matched_any:
                        messages.append(
                            "OSRM returned zero matched legs; fell back to free-space interpolation."
                        )

        if feedback is not None and feedback.isCanceled():
            return self._partial_canceled_result(
                records=[],
                segments=[],
                clean_positions=clean_positions,
                flagged_outliers=flagged_outliers,
                field_order=field_order,
                ingest_stats=ingest_stats,
                raw_pos_count=raw_pos_count,
                dwell_count=len(clusters),
                q95_map={},
                epsg=projector.detected_epsg,
                messages=messages,
            )

        if not _notify("Calibrating conformal uncertainty quantiles...", 68):
            return self._partial_canceled_result(
                records=[],
                segments=[],
                clean_positions=clean_positions,
                flagged_outliers=flagged_outliers,
                field_order=field_order,
                ingest_stats=ingest_stats,
                raw_pos_count=raw_pos_count,
                dwell_count=len(clusters),
                q95_map={},
                epsg=projector.detected_epsg,
                messages=messages,
            )

        q95_by_mode = calibrate_conformal_q95_by_mode(
            clean_en=clean_en,
            clean_ts=clean_ts,
            clean_sigmas=clean_sigmas,
            cluster_ids=cluster_ids,
            session_ids=session_ids,
            method=method_opt,
            max_interpolation_gap_s=float(options.max_interpolation_gap_seconds),
            enable_calibration=bool(options.conformal_calibrate),
        )

        if not _notify("Assigning spatio-temporal positions to measurements...", 80):
            return self._partial_canceled_result(
                records=[],
                segments=[],
                clean_positions=clean_positions,
                flagged_outliers=flagged_outliers,
                field_order=field_order,
                ingest_stats=ingest_stats,
                raw_pos_count=raw_pos_count,
                dwell_count=len(clusters),
                q95_map=q95_by_mode,
                epsg=projector.detected_epsg,
                messages=messages,
            )

        merged_records: list[MergedRecord] = []
        n_meas = len(sanitized_measures)
        check_stride = max(50, n_meas // 10)

        for m_idx, meas in enumerate(sanitized_measures):
            if m_idx > 0 and m_idx % check_stride == 0:
                pct = 80 + int(10.0 * (m_idx / float(n_meas)))
                if not _notify("Assigning spatio-temporal positions to measurements...", pct):
                    return self._partial_canceled_result(
                        records=merged_records,
                        segments=[],
                        clean_positions=clean_positions,
                        flagged_outliers=flagged_outliers,
                        field_order=field_order,
                        ingest_stats=ingest_stats,
                        raw_pos_count=raw_pos_count,
                        dwell_count=len(clusters),
                        q95_map=q95_by_mode,
                        epsg=projector.detected_epsg,
                        messages=messages,
                    )

            m_rec = self._reconstruct_single_measure(
                meas=meas,
                clean_positions=clean_positions,
                clean_en=clean_en,
                clean_ts=clean_ts,
                clean_sigmas=clean_sigmas,
                cluster_ids=cluster_ids,
                clusters=clusters,
                session_ids=session_ids,
                local_anchor_modes=local_anchor_modes,
                session_slices=session_slices,
                network_routes=network_routes,
                q95_by_mode=q95_by_mode,
                projector=projector,
                options=options,
            )
            merged_records.append(m_rec)

        field_types, numeric_fields = infer_field_types(merged_records, field_order)

        if not _notify("Building curved trajectory segments...", 93):
            return self._partial_canceled_result(
                records=merged_records,
                segments=[],
                clean_positions=clean_positions,
                flagged_outliers=flagged_outliers,
                field_order=field_order,
                ingest_stats=ingest_stats,
                raw_pos_count=raw_pos_count,
                dwell_count=len(clusters),
                q95_map=q95_by_mode,
                epsg=projector.detected_epsg,
                messages=messages,
            )

        segments = self._build_trajectory_segments(
            clean_positions=clean_positions,
            clean_en=clean_en,
            clean_ts=clean_ts,
            clean_sigmas=clean_sigmas,
            session_ids=session_ids,
            transit_interval_modes=transit_interval_modes,
            session_slices=session_slices,
            network_routes=network_routes,
            merged_records=merged_records,
            numeric_fields=numeric_fields,
            q95_by_mode=q95_by_mode,
            options=options,
        )

        diagnostics = self._compile_diagnostics(
            merged_records=merged_records,
            clean_positions=clean_positions,
            flagged_outliers=flagged_outliers,
            ingest_stats=ingest_stats,
            raw_pos_count=raw_pos_count,
            dwell_count=len(clusters),
            q95_map=q95_by_mode,
            epsg=projector.detected_epsg,
            messages=messages,
        )

        _notify("Trajectory reconstruction complete.", 100)
        return MergeResult(
            records=merged_records,
            segments=segments,
            clean_positions=clean_positions,
            flagged_outliers=flagged_outliers,
            field_order=field_order,
            numeric_fields=numeric_fields,
            field_types=field_types,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _build_transit_runs(
        clean_positions: Sequence[PositionRecord],
        clean_en: np.ndarray,
        cluster_ids: np.ndarray,
        transit_interval_modes: dict[int, str],
    ) -> tuple[list[TransitRunInput], dict[int, list[int]]]:
        runs: list[TransitRunInput] = []
        run_intervals: dict[int, list[int]] = {}
        sorted_ks = sorted(transit_interval_modes.keys())
        if not sorted_ks:
            return runs, run_intervals

        run_id = 0
        idx = 0
        while idx < len(sorted_ks):
            k_start = sorted_ks[idx]
            mode = transit_interval_modes[k_start]
            k_end = k_start
            while (
                idx + 1 < len(sorted_ks)
                and sorted_ks[idx + 1] == k_end + 1
                and transit_interval_modes[sorted_ks[idx + 1]] == mode
            ):
                idx += 1
                k_end = sorted_ks[idx]

            pos_slice = list(clean_positions[k_start:k_end + 2])
            en_slice = clean_en[k_start:k_end + 2]
            ease_in = bool(cluster_ids[k_start] > 0)
            ease_out = bool(cluster_ids[k_end + 1] > 0)
            runs.append(
                TransitRunInput(
                    run_id=run_id,
                    positions=pos_slice,
                    metric_coords=en_slice,
                    movement_mode=mode,
                    ease_in=ease_in,
                    ease_out=ease_out,
                )
            )
            run_intervals[run_id] = list(range(k_start, k_end + 1))
            run_id += 1
            idx += 1

        return runs, run_intervals

    @staticmethod
    def _reconstruct_single_measure(
        meas: MeasureRecord,
        clean_positions: Sequence[PositionRecord],
        clean_en: np.ndarray,
        clean_ts: np.ndarray,
        clean_sigmas: np.ndarray,
        cluster_ids: np.ndarray,
        clusters: dict[int, DwellCluster],
        session_ids: np.ndarray,
        local_anchor_modes: Sequence[str],
        session_slices: dict[int, tuple[int, int, HermiteSessionCurve]],
        network_routes: dict[int, ParameterizedRoute],
        q95_by_mode: dict[str, float],
        projector: MetricProjector,
        options: EngineOptions,
    ) -> MergedRecord:
        cls = classify_measure_record(
            timestamp=meas.timestamp,
            clean_en=clean_en,
            clean_ts=clean_ts,
            cluster_ids=cluster_ids,
            session_ids=session_ids,
            local_anchor_modes=local_anchor_modes,
            options=options,
        )

        t_val = float(meas.timestamp)
        regime = cls.regime
        mode = cls.movement_mode
        notes = ""

        if regime == "unresolved_gap" and options.allow_coarse_long_gap_hold and cls.nearest_anchor_idx is not None:
            nk = cls.nearest_anchor_idx
            cid = int(cluster_ids[nk]) if cluster_ids[nk] > 0 else None
            regime = "boundary_hold"
            mode = "stationary" if cid is not None else local_anchor_modes[nk]
            notes = "coarse_long_gap_hold"
            cls_cid = cid
        else:
            cls_cid = cls.dwell_cluster_id

        if regime == "unresolved_gap":
            return MergedRecord(
                source_row=meas.source_row,
                timestamp=t_val,
                datetime_utc=meas.datetime_utc,
                latitude=None,
                longitude=None,
                values=dict(meas.values),
                numeric_values=dict(meas.numeric_values),
                regime="unresolved_gap",
                location_method="unresolved",
                movement_mode="unknown",
                confidence_score=0,
                uncertainty_radius_95_m=None,
                sigma_along_m=None,
                sigma_cross_m=None,
                azimuth_deg=0.0,
                speed_mps=None,
                gap_seconds=cls.gap_seconds,
                anchor_distance_m=cls.anchor_distance_m,
                session_id=cls.session_id,
                dwell_cluster_id=None,
                notes="",
            )

        q95_m = q95_by_mode.get(mode, RAYLEIGH_Q95_UNIT)

        if regime == "exact_match":
            nk = int(cls.nearest_anchor_idx or 0)
            anchor = clean_positions[nk]
            lat, lon = float(anchor.latitude), float(anchor.longitude)
            is_stat = mode == "stationary"
            az, spd = _anchor_local_azimuth_and_speed(nk, clean_en, clean_ts, session_ids, is_stat)
            dt_near = abs(t_val - float(clean_ts[nk]))
            sig_p0, sig_c0, stp_cap = compute_unnormalized_sigmas(
                regime="exact_match",
                movement_mode=mode,
                location_method="exact_match",
                timestamp=t_val,
                sigma_a_m=float(clean_sigmas[nk]),
                nearest_dt_s=dt_near,
                local_speed_mps=spd,
            )
            sig_a, sig_c, r95, conf = scale_uncertainty_to_95(sig_p0, sig_c0, q95_m, stp_cap)
            return MergedRecord(
                source_row=meas.source_row,
                timestamp=t_val,
                datetime_utc=meas.datetime_utc,
                latitude=lat,
                longitude=lon,
                values=dict(meas.values),
                numeric_values=dict(meas.numeric_values),
                regime="exact_match",
                location_method="exact_match",
                movement_mode=mode,
                confidence_score=conf,
                uncertainty_radius_95_m=r95,
                sigma_along_m=sig_a,
                sigma_cross_m=sig_c,
                azimuth_deg=az,
                speed_mps=spd,
                gap_seconds=cls.gap_seconds,
                anchor_distance_m=0.0,
                session_id=cls.session_id,
                dwell_cluster_id=cls_cid,
                notes=notes,
            )

        if regime == "dwell_hold":
            pk = int(cls.prev_anchor_idx or 0)
            xk = int(cls.next_anchor_idx or pk)
            if cls_cid is not None and cls_cid in clusters:
                cl = clusters[cls_cid]
                lat, lon = cl.latitude, cl.longitude
                sig_dw = cl.sigma_dwell_m
            else:
                wa = 1.0 / (float(clean_sigmas[pk]) ** 2)
                wb = 1.0 / (float(clean_sigmas[xk]) ** 2)
                mid_e = (wa * float(clean_en[pk, 0]) + wb * float(clean_en[xk, 0])) / (wa + wb)
                mid_n = (wa * float(clean_en[pk, 1]) + wb * float(clean_en[xk, 1])) / (wa + wb)
                lat, lon = projector.to_wgs84(mid_e, mid_n)
                sig_dw = max(2.5, 1.0 / math.sqrt(wa + wb))

            sig_p0, sig_c0, stp_cap = compute_unnormalized_sigmas(
                regime="dwell_hold",
                movement_mode="stationary",
                location_method="dwell_cluster",
                timestamp=t_val,
                t_a=float(clean_ts[pk]),
                t_b=float(clean_ts[xk]),
                sigma_dwell_m=sig_dw,
            )
            sig_a, sig_c, r95, conf = scale_uncertainty_to_95(sig_p0, sig_c0, q95_m, stp_cap)
            dwell_notes = (
                "extended_stationary_dwell"
                if (not notes and (cls.gap_seconds or 0.0) > 3600.0)
                else notes
            )
            return MergedRecord(
                source_row=meas.source_row,
                timestamp=t_val,
                datetime_utc=meas.datetime_utc,
                latitude=lat,
                longitude=lon,
                values=dict(meas.values),
                numeric_values=dict(meas.numeric_values),
                regime="dwell_hold",
                location_method="dwell_cluster",
                movement_mode="stationary",
                confidence_score=conf,
                uncertainty_radius_95_m=r95,
                sigma_along_m=sig_a,
                sigma_cross_m=sig_c,
                azimuth_deg=0.0,
                speed_mps=0.0,
                gap_seconds=cls.gap_seconds,
                anchor_distance_m=cls.anchor_distance_m,
                session_id=cls.session_id,
                dwell_cluster_id=cls_cid,
                notes=dwell_notes,
            )

        if regime == "transit_interpolated":
            pk = int(cls.prev_anchor_idx or 0)
            xk = int(cls.next_anchor_idx or (pk + 1))
            net_route = network_routes.get(pk)
            if net_route is not None:
                rs = net_route.evaluate(t_val)
                lat, lon = rs.latitude, rs.longitude
                az = rs.azimuth_deg
                spd = round(rs.speed_mps, 4)
                loc_m = net_route.location_method
            else:
                s_start, _, s_curve = session_slices[cls.session_id]
                fs = s_curve.evaluate_interval(pk - s_start, t_val)
                lat, lon = fs.latitude, fs.longitude
                az = fs.azimuth_deg
                spd = round(fs.speed_mps, 4)
                loc_m = fs.location_method

            chord_m = float(np.hypot(*(clean_en[xk] - clean_en[pk])))
            sig_p0, sig_c0, stp_cap = compute_unnormalized_sigmas(
                regime="transit_interpolated",
                movement_mode=mode,
                location_method=loc_m,
                timestamp=t_val,
                t_a=float(clean_ts[pk]),
                t_b=float(clean_ts[xk]),
                sigma_a_m=float(clean_sigmas[pk]),
                sigma_b_m=float(clean_sigmas[xk]),
                chord_dist_m=chord_m,
            )
            sig_a, sig_c, r95, conf = scale_uncertainty_to_95(sig_p0, sig_c0, q95_m, stp_cap)
            return MergedRecord(
                source_row=meas.source_row,
                timestamp=t_val,
                datetime_utc=meas.datetime_utc,
                latitude=lat,
                longitude=lon,
                values=dict(meas.values),
                numeric_values=dict(meas.numeric_values),
                regime="transit_interpolated",
                location_method=loc_m,
                movement_mode=mode,
                confidence_score=conf,
                uncertainty_radius_95_m=r95,
                sigma_along_m=sig_a,
                sigma_cross_m=sig_c,
                azimuth_deg=az,
                speed_mps=spd,
                gap_seconds=cls.gap_seconds,
                anchor_distance_m=cls.anchor_distance_m,
                session_id=cls.session_id,
                dwell_cluster_id=None,
                notes=notes,
            )

        # boundary_hold (including opt-in coarse_long_gap_hold)
        nk = int(cls.nearest_anchor_idx or 0)
        if cls_cid is not None and cls_cid in clusters:
            cl = clusters[cls_cid]
            lat, lon = cl.latitude, cl.longitude
            sig_anchor = cl.sigma_dwell_m
            is_stat_cl = True
        else:
            anchor = clean_positions[nk]
            lat, lon = float(anchor.latitude), float(anchor.longitude)
            sig_anchor = float(clean_sigmas[nk])
            is_stat_cl = mode == "stationary"

        az, spd = _anchor_local_azimuth_and_speed(nk, clean_en, clean_ts, session_ids, is_stat_cl)
        dt_near = abs(t_val - float(clean_ts[nk]))
        sig_p0, sig_c0, stp_cap = compute_unnormalized_sigmas(
            regime="boundary_hold",
            movement_mode=mode,
            location_method="boundary_anchor_hold",
            timestamp=t_val,
            sigma_a_m=sig_anchor,
            nearest_dt_s=dt_near,
            local_speed_mps=spd,
            is_stationary_cluster=is_stat_cl,
        )
        sig_a, sig_c, r95, conf = scale_uncertainty_to_95(sig_p0, sig_c0, q95_m, stp_cap)
        return MergedRecord(
            source_row=meas.source_row,
            timestamp=t_val,
            datetime_utc=meas.datetime_utc,
            latitude=lat,
            longitude=lon,
            values=dict(meas.values),
            numeric_values=dict(meas.numeric_values),
            regime="boundary_hold",
            location_method="boundary_anchor_hold",
            movement_mode=mode,
            confidence_score=conf,
            uncertainty_radius_95_m=r95,
            sigma_along_m=sig_a,
            sigma_cross_m=sig_c,
            azimuth_deg=az,
            speed_mps=spd,
            gap_seconds=round(float(dt_near), 4),
            anchor_distance_m=cls.anchor_distance_m if cls.anchor_distance_m is not None else 0.0,
            session_id=int(session_ids[nk]),
            dwell_cluster_id=cls_cid,
            notes=notes,
        )

    @staticmethod
    def _build_trajectory_segments(
        clean_positions: Sequence[PositionRecord],
        clean_en: np.ndarray,
        clean_ts: np.ndarray,
        clean_sigmas: np.ndarray,
        session_ids: np.ndarray,
        transit_interval_modes: dict[int, str],
        session_slices: dict[int, tuple[int, int, HermiteSessionCurve]],
        network_routes: dict[int, ParameterizedRoute],
        merged_records: Sequence[MergedRecord],
        numeric_fields: Sequence[str],
        q95_by_mode: dict[str, float],
        options: EngineOptions,
    ) -> list[TrajectorySegment]:
        resolved_recs = [r for r in merged_records if r.latitude is not None and r.longitude is not None]
        rec_ts = [float(r.timestamp) for r in resolved_recs]
        pad_s = float(options.exact_match_seconds)

        segments: list[TrajectorySegment] = []
        seg_id = 1

        for k in sorted(transit_interval_modes.keys()):
            t_start = float(clean_ts[k])
            t_end = float(clean_ts[k + 1])
            dur_s = max(1e-6, t_end - t_start)
            sess_id = int(session_ids[k])
            mode = transit_interval_modes[k]

            net_route = network_routes.get(k)
            if net_route is not None:
                coords = list(net_route.wgs84_vertices)
                loc_m = net_route.location_method
            else:
                s_start, _, s_curve = session_slices[sess_id]
                coords = s_curve.sample_segment_wgs84(k - s_start, max_step_m=12.0)
                loc_m = s_curve.interval_methods[k - s_start]

            if len(coords) < 2:
                c0 = LonLat(lon=float(clean_positions[k].longitude), lat=float(clean_positions[k].latitude))
                c1 = LonLat(
                    lon=float(clean_positions[k + 1].longitude),
                    lat=float(clean_positions[k + 1].latitude),
                )
                coords = [c0, c1]

            length_m = ellipsoidal_polyline_length_m(coords)
            mean_spd = length_m / dur_s

            lo_i = bisect_left(rec_ts, t_start - pad_s)
            hi_i = bisect_right(rec_ts, t_end + pad_s)
            seg_recs = [r for r in resolved_recs[lo_i:hi_i] if r.session_id == sess_id]

            if seg_recs:
                mean_conf = float(np.mean([r.confidence_score for r in seg_recs]))
                unc_vals = [
                    float(r.uncertainty_radius_95_m)
                    for r in seg_recs
                    if r.uncertainty_radius_95_m is not None
                ]
                mean_unc = float(np.mean(unc_vals)) if unc_vals else 10.0
            else:
                t_mid = 0.5 * (t_start + t_end)
                chord_m = float(np.hypot(*(clean_en[k + 1] - clean_en[k])))
                sp0, sc0, stp_c = compute_unnormalized_sigmas(
                    regime="transit_interpolated",
                    movement_mode=mode,
                    location_method=loc_m,
                    timestamp=t_mid,
                    t_a=t_start,
                    t_b=t_end,
                    sigma_a_m=float(clean_sigmas[k]),
                    sigma_b_m=float(clean_sigmas[k + 1]),
                    chord_dist_m=chord_m,
                )
                _, _, r95_mid, conf_mid = scale_uncertainty_to_95(
                    sp0,
                    sc0,
                    q95_by_mode.get(mode, RAYLEIGH_Q95_UNIT),
                    stp_c,
                )
                mean_conf = float(conf_mid)
                mean_unc = float(r95_mid)

            pollutant_means: dict[str, float] = {}
            pollutant_maxima: dict[str, float] = {}
            t_mid = 0.5 * (t_start + t_end)
            mid_ins = bisect_left(rec_ts, t_mid)

            for col in numeric_fields:
                in_vals = [
                    float(r.numeric_values[col])  # type: ignore[arg-type]
                    for r in seg_recs
                    if r.numeric_values.get(col) is not None
                ]
                if in_vals:
                    pollutant_means[col] = round(float(np.mean(in_vals)), 4)
                    pollutant_maxima[col] = round(float(np.max(in_vals)), 4)
                    continue

                # Bracketing same-session sensor interpolation when GPS cadence < sensor cadence (<= 180s)
                r_prev: Optional[MergedRecord] = None
                for b_i in range(mid_ins - 1, -1, -1):
                    cand = resolved_recs[b_i]
                    if cand.session_id != sess_id or (t_mid - cand.timestamp) > 180.0:
                        break
                    if cand.numeric_values.get(col) is not None:
                        r_prev = cand
                        break

                r_next: Optional[MergedRecord] = None
                for f_i in range(mid_ins, len(resolved_recs)):
                    cand = resolved_recs[f_i]
                    if cand.session_id != sess_id or (cand.timestamp - t_mid) > 180.0:
                        break
                    if cand.numeric_values.get(col) is not None:
                        r_next = cand
                        break

                if r_prev is not None and r_next is not None and (r_next.timestamp - r_prev.timestamp) <= 180.0:
                    vp = float(r_prev.numeric_values[col])  # type: ignore[arg-type]
                    vn = float(r_next.numeric_values[col])  # type: ignore[arg-type]
                    dt_r = max(1e-6, float(r_next.timestamp - r_prev.timestamp))
                    w_r = max(0.0, min(1.0, (t_mid - float(r_prev.timestamp)) / dt_r))
                    v_interp = (1.0 - w_r) * vp + w_r * vn
                    pollutant_means[col] = round(v_interp, 4)
                    pollutant_maxima[col] = round(max(vp, vn), 4)

            segments.append(
                TrajectorySegment(
                    segment_id=seg_id,
                    session_id=sess_id,
                    start_timestamp=t_start,
                    end_timestamp=t_end,
                    location_method=loc_m,
                    movement_mode=mode,
                    length_m=round(length_m, 3),
                    duration_s=round(dur_s, 3),
                    mean_speed_mps=round(mean_spd, 4),
                    mean_confidence=round(mean_conf, 2),
                    mean_uncertainty_m=round(mean_unc, 3),
                    coordinates=coords,
                    pollutant_means=pollutant_means,
                    pollutant_maxima=pollutant_maxima,
                )
            )
            seg_id += 1

        return segments

    @staticmethod
    def _compile_diagnostics(
        merged_records: Sequence[MergedRecord],
        clean_positions: Sequence[PositionRecord],
        flagged_outliers: Sequence[PositionRecord],
        ingest_stats: dict[str, int],
        raw_pos_count: int,
        dwell_count: int,
        q95_map: dict[str, float],
        epsg: Optional[int],
        messages: list[str],
    ) -> MergeDiagnostics:
        method_counts: dict[str, int] = {}
        regime_counts: dict[str, int] = {}
        mode_counts: dict[str, int] = {}
        resolved_count = 0
        interpolated_count = 0
        unresolved_count = 0

        for rec in merged_records:
            method_counts[rec.location_method] = method_counts.get(rec.location_method, 0) + 1
            regime_counts[rec.regime] = regime_counts.get(rec.regime, 0) + 1
            mode_counts[rec.movement_mode] = mode_counts.get(rec.movement_mode, 0) + 1
            if rec.latitude is not None and rec.longitude is not None:
                resolved_count += 1
            else:
                unresolved_count += 1
            if rec.regime == "transit_interpolated":
                interpolated_count += 1

        return MergeDiagnostics(
            total_measures_raw=int(ingest_stats.get("total_measures_raw", len(merged_records))),
            total_measures_dedup=len(merged_records),
            duplicates_removed=int(ingest_stats.get("duplicates_removed", 0)),
            sentinel_zeros_masked=int(ingest_stats.get("sentinel_zeros_masked", 0)),
            total_positions_raw=int(raw_pos_count),
            multipath_outliers_flagged=len(flagged_outliers),
            clean_positions_used=len(clean_positions),
            dwell_clusters_found=int(dwell_count),
            resolved_count=resolved_count,
            interpolated_count=interpolated_count,
            unresolved_count=unresolved_count,
            method_counts=method_counts,
            regime_counts=regime_counts,
            mode_counts=mode_counts,
            conformal_q95_by_mode=dict(q95_map),
            detected_projected_epsg=epsg,
            messages=list(messages),
        )

    @classmethod
    def _empty_canceled_result(
        cls,
        field_order: list[str],
        raw_meas: int,
        raw_pos: int,
        messages: list[str],
        epsg: Optional[int] = None,
    ) -> MergeResult:
        msgs = list(messages) + ["Merge canceled via QgsFeedback."]
        field_types, numeric_fields = infer_field_types([], field_order)
        diag = MergeDiagnostics(
            total_measures_raw=raw_meas,
            total_measures_dedup=0,
            total_positions_raw=raw_pos,
            detected_projected_epsg=epsg,
            messages=msgs,
        )
        return MergeResult(
            records=[],
            segments=[],
            clean_positions=[],
            flagged_outliers=[],
            field_order=field_order,
            numeric_fields=numeric_fields,
            field_types=field_types,
            diagnostics=diag,
        )

    @classmethod
    def _partial_canceled_result(
        cls,
        records: list[MergedRecord],
        segments: list[TrajectorySegment],
        clean_positions: list[PositionRecord],
        flagged_outliers: list[PositionRecord],
        field_order: list[str],
        ingest_stats: dict[str, int],
        raw_pos_count: int,
        dwell_count: int,
        q95_map: dict[str, float],
        epsg: Optional[int],
        messages: list[str],
    ) -> MergeResult:
        msgs = list(messages) + ["Merge canceled via QgsFeedback."]
        field_types, numeric_fields = infer_field_types(records, field_order)
        diag = cls._compile_diagnostics(
            merged_records=records,
            clean_positions=clean_positions,
            flagged_outliers=flagged_outliers,
            ingest_stats=ingest_stats,
            raw_pos_count=raw_pos_count,
            dwell_count=dwell_count,
            q95_map=q95_map,
            epsg=epsg,
            messages=msgs,
        )
        return MergeResult(
            records=records,
            segments=segments,
            clean_positions=clean_positions,
            flagged_outliers=flagged_outliers,
            field_order=field_order,
            numeric_fields=numeric_fields,
            field_types=field_types,
            diagnostics=diag,
        )
