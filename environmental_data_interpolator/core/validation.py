# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Quantitative spatial cross-validation engine (LOOCV & Stratified Contiguous-Block Holdout)."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from qgis.core import QgsFeedback, QgsVectorLayer

from .filters import (
    classify_transit_speed,
    detect_stay_points,
    filter_multipath_outliers,
    segment_sessions,
)
from .geodesy import MetricProjector
from .interpolators import (
    MODE_UNCERTAINTY_PARAMS,
    RAYLEIGH_Q95_UNIT,
    HermiteSessionCurve,
    compute_unnormalized_sigmas,
    conformal_quantile_95,
)
from .io_handlers import fuse_cotimestamped_positions
from .models import (
    EngineOptions,
    MethodValidationMetrics,
    PositionRecord,
    ValidationReport,
)
from .routing import LocalNetworkMatcher, OsrmNetworkMatcher, TransitRunInput

_OofFoldState = tuple[
    list[PositionRecord],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
]


def _is_canceled(feedback: object) -> bool:
    if feedback is not None and hasattr(feedback, "isCanceled"):
        return bool(feedback.isCanceled())  # type: ignore[attr-defined]
    return False


def _set_progress(feedback: object, pct: float) -> None:
    if feedback is not None and hasattr(feedback, "setProgress"):
        feedback.setProgress(float(max(0.0, min(100.0, pct))))  # type: ignore[attr-defined]


class CrossValidator:
    """Automated LOOCV and contiguous-block spatial cross-validator against legacy baselines."""

    DEFAULT_METHODS: tuple[str, ...] = (
        "auto_hybrid",
        "turn_damped_pchip",
        "kalman_rts",
        "linear_baseline",
        "legacy_nearest",
    )
    DEFAULT_HOLDOUT_MODES: tuple[str, ...] = (
        "loocv",
        "block_60s",
        "block_180s",
        "block_300s",
    )

    @classmethod
    def evaluate(
        cls,
        positions: Sequence[PositionRecord],
        options: EngineOptions = EngineOptions(),
        road_layer: object = None,
        methods: Optional[Sequence[str]] = None,
        holdout_modes: Optional[Sequence[str]] = None,
        feedback: object = None,
    ) -> ValidationReport:
        """Evaluate trajectory reconstruction methods across LOOCV and block-holdout regimes."""
        fused_raw = fuse_cotimestamped_positions(positions)
        if len(fused_raw) < 3:
            raise ValueError("At least 3 valid position records are required for cross-validation.")

        projector = MetricProjector.from_positions(fused_raw)
        raw_lats = np.fromiter((p.latitude for p in fused_raw), dtype=np.float64, count=len(fused_raw))
        raw_lons = np.fromiter((p.longitude for p in fused_raw), dtype=np.float64, count=len(fused_raw))
        raw_en = projector.to_metric_many(raw_lats, raw_lons)
        raw_ts = np.fromiter((p.timestamp for p in fused_raw), dtype=np.float64, count=len(fused_raw))

        clean_positions, _, keep_mask = filter_multipath_outliers(fused_raw, raw_en, options)
        if len(clean_positions) < 3:
            clean_positions = list(fused_raw)
            keep_mask = np.ones(len(fused_raw), dtype=bool)

        orig_indices = np.where(keep_mask)[0]
        clean_en = raw_en[keep_mask]
        m_clean = len(clean_positions)
        clean_ts = np.fromiter((p.timestamp for p in clean_positions), dtype=np.float64, count=m_clean)

        # Ground-truth validity mask: exclude residual acute distanceFilter indoor callback bounces
        gt_valid = np.ones(m_clean, dtype=bool)
        gt_valid[0] = False
        gt_valid[-1] = False
        if options.enable_spike_filter and m_clean >= 6:
            v1 = clean_en[1:-1] - clean_en[:-2]
            v2 = clean_en[2:] - clean_en[1:-1]
            d_in = np.hypot(v1[:, 0], v1[:, 1])
            d_out = np.hypot(v2[:, 0], v2[:, 1])
            d_ac = np.hypot(clean_en[2:, 0] - clean_en[:-2, 0], clean_en[2:, 1] - clean_en[:-2, 1])
            dt_ac = clean_ts[2:] - clean_ts[:-2]
            detour = d_ac / np.maximum(d_in + d_out, 1e-9)
            bounce = (
                (d_in > float(options.dwell_radius_m))
                & (d_out > float(options.dwell_radius_m))
                & (detour < float(options.spike_detour_ratio))
                & (dt_ac <= 600.0)
            )
            if int(np.sum(~bounce)) >= max(3, int(0.5 * (m_clean - 2))):
                gt_valid[1:-1] = ~bounce

        qgs_road = road_layer if isinstance(road_layer, QgsVectorLayer) else None
        qgs_fb = feedback if isinstance(feedback, QgsFeedback) else None

        local_matcher: Optional[LocalNetworkMatcher] = None
        if qgs_road is not None:
            bounds = (
                float(np.min(clean_en[:, 0])),
                float(np.min(clean_en[:, 1])),
                float(np.max(clean_en[:, 0])),
                float(np.max(clean_en[:, 1])),
            )
            cand_matcher = LocalNetworkMatcher(
                road_layer=qgs_road,
                projector=projector,
                trajectory_bounds_metric=bounds,
                max_snap_distance_m=float(options.max_snap_distance_m),
            )
            if cand_matcher.is_ready:
                local_matcher = cand_matcher

        osrm_matcher: Optional[OsrmNetworkMatcher] = None
        if options.osrm_base_url.strip():
            cand_osrm = OsrmNetworkMatcher(
                base_url=options.osrm_base_url,
                projector=projector,
                max_snap_distance_m=float(options.max_snap_distance_m),
            )
            if cand_osrm.is_ready:
                osrm_matcher = cand_osrm

        if methods is None:
            active_methods = list(cls.DEFAULT_METHODS)
            if local_matcher is not None and "offline_hmm_network" not in active_methods:
                active_methods.insert(1, "offline_hmm_network")
        else:
            active_methods = [m.strip().lower() for m in methods if m.strip()]
            if "legacy_nearest" not in active_methods:
                active_methods.append("legacy_nearest")

        active_modes = (
            list(cls.DEFAULT_HOLDOUT_MODES)
            if holdout_modes is None
            else [hm.strip().lower() for hm in holdout_modes if hm.strip()]
        )
        if not active_modes:
            active_modes = ["loocv"]

        all_metrics: list[MethodValidationMetrics] = []
        per_point_errors: dict[str, list[float]] = {}
        primary_mode = "loocv" if "loocv" in active_modes else active_modes[0]

        total_combos = max(1, len(active_modes) * len(active_methods))
        combo_done = 0

        for hm in active_modes:
            if _is_canceled(feedback):
                break
            folds = cls._build_folds(
                holdout_mode=hm,
                clean_ts=clean_ts,
                clean_en=clean_en,
                gt_valid=gt_valid,
                max_interp_gap_s=float(options.max_interpolation_gap_seconds),
            )
            oof_cache: dict[tuple[int, int], Optional[_OofFoldState]] = {}

            mode_raw_results: dict[
                str, tuple[list[float], list[float], list[str], list[Optional[float]], list[float]]
            ] = {}
            for method_name in active_methods:
                if _is_canceled(feedback):
                    break
                errs, denoms, m_modes, stp_caps, leg_r95 = cls._evaluate_method_on_folds(
                    method_name=method_name,
                    folds=folds,
                    gt_valid=gt_valid,
                    fused_raw=fused_raw,
                    clean_en=clean_en,
                    clean_ts=clean_ts,
                    orig_indices=orig_indices,
                    raw_en=raw_en,
                    raw_ts=raw_ts,
                    oof_cache=oof_cache,
                    local_matcher=local_matcher,
                    osrm_matcher=osrm_matcher,
                    projector=projector,
                    options=options,
                    qgs_feedback=qgs_fb,
                    raw_feedback=feedback,
                )
                mode_raw_results[method_name] = (errs, denoms, m_modes, stp_caps, leg_r95)
                combo_done += 1
                _set_progress(feedback, 100.0 * combo_done / float(total_combos))

            leg_errs = mode_raw_results.get("legacy_nearest", ([], [], [], [], []))[0]
            legacy_med = float(np.median(leg_errs)) if leg_errs else 0.0

            for method_name in active_methods:
                if method_name not in mode_raw_results:
                    continue
                errs, denoms, m_modes, stp_caps, leg_r95 = mode_raw_results[method_name]
                metrics_obj = cls._summarize_metrics(
                    method=method_name,
                    holdout_mode=hm,
                    errors=errs,
                    denoms=denoms,
                    modes=m_modes,
                    stp_caps=stp_caps,
                    legacy_r95=leg_r95,
                    legacy_median_m=legacy_med,
                    conformal_calibrate=bool(options.conformal_calibrate),
                )
                all_metrics.append(metrics_obj)
                if hm == primary_mode:
                    per_point_errors[method_name] = [round(float(x), 4) for x in errs]

        # Rank best non-baseline method on primary_mode
        primary_metrics = [m for m in all_metrics if m.holdout_mode == primary_mode]
        if not primary_metrics and all_metrics:
            primary_metrics = [m for m in all_metrics if m.holdout_mode == all_metrics[0].holdout_mode]

        leg_primary = next((m for m in primary_metrics if m.method == "legacy_nearest"), None)
        legacy_med_out = leg_primary.median_error_m if leg_primary is not None else 0.0
        legacy_rmse_out = leg_primary.rmse_m if leg_primary is not None else 0.0

        candidates = [
            m for m in primary_metrics if m.method not in {"legacy_nearest", "linear_baseline"}
        ]
        if not candidates:
            candidates = list(primary_metrics)

        if candidates:
            best_m = min(candidates, key=lambda m: (m.median_error_m, m.rmse_m))
            best_name = best_m.method
            best_med = best_m.median_error_m
            best_rmse = best_m.rmse_m
            best_imp = best_m.improvement_vs_legacy_pct
            best_cov = best_m.empirical_coverage_95
        else:
            best_name = "auto_hybrid"
            best_med = 0.0
            best_rmse = 0.0
            best_imp = 0.0
            best_cov = 0.0

        summary_text = (
            f"Best method '{best_name}' ({primary_mode}): median={best_med:.2f} m, "
            f"RMSE={best_rmse:.2f} m ({best_imp:+.1f}% vs legacy_nearest {legacy_med_out:.2f} m), "
            f"Cov95={best_cov:.3f}."
        )
        return ValidationReport(
            metrics=all_metrics,
            best_method=best_name,
            best_median_error_m=round(best_med, 3),
            best_rmse_m=round(best_rmse, 3),
            legacy_median_error_m=round(legacy_med_out, 3),
            legacy_rmse_m=round(legacy_rmse_out, 3),
            per_point_errors=per_point_errors,
            summary_text=summary_text,
        )

    @staticmethod
    def _build_folds(
        holdout_mode: str,
        clean_ts: np.ndarray,
        clean_en: np.ndarray,
        gt_valid: np.ndarray,
        max_interp_gap_s: float,
    ) -> list[tuple[int, int]]:
        m_clean = len(clean_ts)
        folds: list[tuple[int, int]] = []
        if m_clean < 3:
            return folds

        if holdout_mode == "loocv":
            for i in range(1, m_clean - 1):
                if not gt_valid[i]:
                    continue
                dt_bridge = float(clean_ts[i + 1] - clean_ts[i - 1])
                if dt_bridge <= 1e-6 or dt_bridge > max_interp_gap_s:
                    continue
                d_bridge = float(np.hypot(*(clean_en[i + 1] - clean_en[i - 1])))
                if classify_transit_speed(d_bridge / dt_bridge) == "unknown":
                    continue
                folds.append((i, i))
            return folds

        parts = holdout_mode.split("_")
        block_s = 60.0
        if len(parts) >= 2:
            num_txt = parts[1].rstrip("s")
            try:
                block_s = max(1.0, float(num_txt))
            except ValueError:
                block_s = 60.0

        i = 1
        while i <= m_clean - 2:
            j = i
            while (
                j + 1 <= m_clean - 2
                and (clean_ts[j + 1] - clean_ts[j]) <= 600.0
                and (clean_ts[j + 1] - clean_ts[i]) <= block_s
            ):
                j += 1
            dt_bridge = float(clean_ts[j + 1] - clean_ts[i - 1])
            d_bridge = float(np.hypot(*(clean_en[j + 1] - clean_en[i - 1])))
            if (
                dt_bridge > 1e-6
                and dt_bridge <= max_interp_gap_s
                and classify_transit_speed(d_bridge / dt_bridge) != "unknown"
                and bool(np.any(gt_valid[i:j + 1]))
            ):
                folds.append((i, j))
            i = j + 2

        return folds

    @classmethod
    def _evaluate_method_on_folds(
        cls,
        method_name: str,
        folds: Sequence[tuple[int, int]],
        gt_valid: np.ndarray,
        fused_raw: Sequence[PositionRecord],
        clean_en: np.ndarray,
        clean_ts: np.ndarray,
        orig_indices: np.ndarray,
        raw_en: np.ndarray,
        raw_ts: np.ndarray,
        oof_cache: dict[tuple[int, int], Optional[_OofFoldState]],
        local_matcher: Optional[LocalNetworkMatcher],
        osrm_matcher: Optional[OsrmNetworkMatcher],
        projector: MetricProjector,
        options: EngineOptions,
        qgs_feedback: Optional[QgsFeedback],
        raw_feedback: object,
    ) -> tuple[list[float], list[float], list[str], list[Optional[float]], list[float]]:
        errors: list[float] = []
        denoms: list[float] = []
        modes: list[str] = []
        stp_caps: list[Optional[float]] = []
        legacy_r95: list[float] = []

        n_raw = len(fused_raw)
        use_local_net = local_matcher is not None and (
            method_name == "offline_hmm_network"
            or (method_name == "auto_hybrid" and (options.prefer_network or local_matcher.is_ready))
        )
        use_osrm_net = (not use_local_net) and osrm_matcher is not None and (
            method_name == "online_osrm_network"
            or (method_name == "auto_hybrid" and options.prefer_network)
        )

        for f_idx, (i_lo, j_hi) in enumerate(folds):
            if f_idx % 25 == 0 and _is_canceled(raw_feedback):
                break

            if method_name == "legacy_nearest":
                cls._eval_legacy_fold(
                    i_lo=i_lo,
                    j_hi=j_hi,
                    gt_valid=gt_valid,
                    clean_en=clean_en,
                    clean_ts=clean_ts,
                    orig_indices=orig_indices,
                    raw_en=raw_en,
                    raw_ts=raw_ts,
                    errors=errors,
                    legacy_r95=legacy_r95,
                )
                continue

            fold_key = (i_lo, j_hi)
            if fold_key not in oof_cache:
                raw_lo_hold = int(orig_indices[i_lo])
                raw_hi_hold = int(orig_indices[j_hi])
                sl_start = max(0, raw_lo_hold - 32)
                sl_stop = min(n_raw, raw_hi_hold + 33)
                tr_raw_idx = [
                    r_i for r_i in range(sl_start, sl_stop) if not (raw_lo_hold <= r_i <= raw_hi_hold)
                ]
                if len(tr_raw_idx) < 2:
                    oof_cache[fold_key] = None
                else:
                    tr_raw_pos = [fused_raw[r_i] for r_i in tr_raw_idx]
                    tr_raw_en = raw_en[tr_raw_idx]
                    tr_clean_pos, _, tr_keep = filter_multipath_outliers(tr_raw_pos, tr_raw_en, options)
                    if len(tr_clean_pos) < 2:
                        tr_clean_pos = tr_raw_pos
                        tr_en = tr_raw_en
                    else:
                        tr_en = tr_raw_en[tr_keep]
                    m_tr = len(tr_clean_pos)
                    tr_ts = np.fromiter((p.timestamp for p in tr_clean_pos), dtype=np.float64, count=m_tr)
                    tr_sig = np.maximum(
                        np.fromiter((p.accuracy_m for p in tr_clean_pos), dtype=np.float64, count=m_tr),
                        1.0,
                    )
                    t_first_q = float(clean_ts[i_lo])
                    t_last_q = float(clean_ts[j_hi])
                    ins_l = int(np.searchsorted(tr_ts, t_first_q, side="left")) - 1
                    ins_r = int(np.searchsorted(tr_ts, t_last_q, side="right"))
                    if ins_l < 0 or ins_r >= m_tr or ins_l >= ins_r:
                        oof_cache[fold_key] = None
                    else:
                        tr_clusters, _ = detect_stay_points(tr_clean_pos, tr_en, projector, options)
                        tr_sessions = segment_sessions(tr_en, tr_ts, tr_clusters, options)
                        oof_cache[fold_key] = (
                            tr_clean_pos, tr_en, tr_ts, tr_sig, tr_clusters, tr_sessions, ins_l, ins_r
                        )

            oof_state = oof_cache[fold_key]
            if oof_state is None:
                continue
            tr_clean_pos, tr_en, tr_ts, tr_sig, tr_clusters, tr_sessions, il, ir = oof_state
            m_tr = len(tr_en)

            dt_gap = float(tr_ts[ir] - tr_ts[il])
            d_gap = float(np.hypot(*(tr_en[ir] - tr_en[il])))
            if dt_gap <= 1e-6 or dt_gap > float(options.max_interpolation_gap_seconds):
                continue

            same_cl = bool(tr_clusters[il] > 0 and tr_clusters[il] == tr_clusters[ir])
            is_dwell = (
                same_cl or (d_gap <= float(options.dwell_radius_m) and dt_gap >= float(options.dwell_min_seconds))
            ) and dt_gap <= float(options.max_dwell_gap_seconds)

            if is_dwell and method_name != "linear_baseline":
                if same_cl:
                    cid_val = int(tr_clusters[il])
                    cl_idx = [c_i for c_i in range(m_tr) if int(tr_clusters[c_i]) == cid_val]
                else:
                    cl_idx = [il, ir]
                w_cl = 1.0 / (tr_sig[cl_idx] ** 2)
                pred_dwell = np.sum(tr_en[cl_idx] * w_cl[:, None], axis=0) / np.sum(w_cl)
                res_cl = np.hypot(
                    tr_en[cl_idx, 0] - pred_dwell[0],
                    tr_en[cl_idx, 1] - pred_dwell[1],
                )
                sig_dw = max(2.5, float(np.median(res_cl)) / 1.17741, float(np.median(tr_sig[cl_idx])) / 2.0)
                for tgt in range(i_lo, j_hi + 1):
                    if not gt_valid[tgt]:
                        continue
                    t_q = float(clean_ts[tgt])
                    if not (float(tr_ts[il]) <= t_q <= float(tr_ts[ir])):
                        continue
                    err = float(np.hypot(*(pred_dwell - clean_en[tgt])))
                    sp0, sc0, stp_c = compute_unnormalized_sigmas(
                        regime="dwell_hold",
                        movement_mode="stationary",
                        location_method="dwell_cluster",
                        timestamp=t_q,
                        t_a=float(tr_ts[il]),
                        t_b=float(tr_ts[ir]),
                        sigma_dwell_m=sig_dw,
                    )
                    errors.append(err)
                    denoms.append(max(1e-3, math.hypot(sp0, sc0)))
                    modes.append("stationary")
                    stp_caps.append(stp_c)
                continue

            t_mode = classify_transit_speed(d_gap / max(dt_gap, 1e-6))
            if t_mode == "unknown":
                t_mode = "walking"

            # Optional network route on out-of-fold training window
            net_route = None
            if (use_local_net or use_osrm_net) and t_mode != "rapid_transit":
                net_win = list(range(max(0, il - 1), min(m_tr, ir + 2)))
                if len(net_win) >= 2 and il in net_win:
                    loc_pos = [tr_clean_pos[w] for w in net_win]
                    loc_en = tr_en[net_win]
                    run_in = TransitRunInput(
                        run_id=0,
                        positions=loc_pos,
                        metric_coords=loc_en,
                        movement_mode=t_mode,
                        ease_in=bool(tr_clusters[net_win[0]] > 0),
                        ease_out=bool(tr_clusters[net_win[-1]] > 0),
                    )
                    matched_map = (
                        local_matcher.match_runs([run_in], feedback=qgs_feedback)
                        if (use_local_net and local_matcher is not None)
                        else osrm_matcher.match_runs([run_in], feedback=qgs_feedback)  # type: ignore[union-attr]
                    )
                    leg_idx = net_win.index(il)
                    legs_out = matched_map.get(0, [])
                    if leg_idx < len(legs_out):
                        net_route = legs_out[leg_idx]

            fs_method = (
                method_name
                if method_name in {"turn_damped_pchip", "kalman_rts", "corridor_metro", "linear_baseline"}
                else "auto_hybrid"
            )
            ref_sess = tr_sessions[il]
            win_indices = [
                w
                for w in range(max(0, il - 3), min(m_tr, ir + 4))
                if (tr_sessions[w] == ref_sess or tr_sessions[w] == tr_sessions[ir])
            ]
            if len(win_indices) < 2 or il not in win_indices or (il + 1) not in win_indices:
                win_indices = list(range(il, ir + 1))

            curve = HermiteSessionCurve(
                en_coords=tr_en[win_indices],
                timestamps=tr_ts[win_indices],
                sigmas=tr_sig[win_indices],
                cluster_ids=tr_clusters[win_indices],
                projector=None,
                method=fs_method,
            )

            for tgt in range(i_lo, j_hi + 1):
                if not gt_valid[tgt]:
                    continue
                t_q = float(clean_ts[tgt])
                if not (float(tr_ts[il]) <= t_q <= float(tr_ts[ir])):
                    continue
                if net_route is not None:
                    rs = net_route.evaluate(t_q)
                    e_hat, n_hat = rs.east_m, rs.north_m
                    loc_m = net_route.location_method
                else:
                    # Find immediate bracket inside win_indices
                    sub_ts = tr_ts[win_indices]
                    k_sub = max(0, min(len(win_indices) - 2, int(np.searchsorted(sub_ts, t_q, side="right")) - 1))
                    e_hat, n_hat, _, _, loc_m = curve.evaluate_metric_interval(k_sub, t_q)

                err = math.hypot(e_hat - float(clean_en[tgt, 0]), n_hat - float(clean_en[tgt, 1]))
                sp0, sc0, stp_c = compute_unnormalized_sigmas(
                    regime="transit_interpolated",
                    movement_mode=t_mode,
                    location_method=loc_m,
                    timestamp=t_q,
                    t_a=float(tr_ts[il]),
                    t_b=float(tr_ts[ir]),
                    sigma_a_m=float(tr_sig[il]),
                    sigma_b_m=float(tr_sig[ir]),
                    chord_dist_m=d_gap,
                )
                errors.append(err)
                denoms.append(max(1e-3, math.hypot(sp0, sc0)))
                modes.append(t_mode)
                stp_caps.append(stp_c)

        return errors, denoms, modes, stp_caps, legacy_r95

    @staticmethod
    def _eval_legacy_fold(
        i_lo: int,
        j_hi: int,
        gt_valid: np.ndarray,
        clean_en: np.ndarray,
        clean_ts: np.ndarray,
        orig_indices: np.ndarray,
        raw_en: np.ndarray,
        raw_ts: np.ndarray,
        errors: list[float],
        legacy_r95: list[float],
    ) -> None:
        """Faithfully evaluate nearest-anchor baseline (nearest_seconds=120s, raw unfiltered fixes)."""
        raw_lo_hold = int(orig_indices[i_lo])
        raw_hi_hold = int(orig_indices[j_hi])
        rem_mask = np.array(
            [not (raw_lo_hold <= idx <= raw_hi_hold) for idx in range(len(raw_ts))],
            dtype=bool,
        )
        rem_ts = raw_ts[rem_mask]
        rem_en = raw_en[rem_mask]
        if len(rem_ts) == 0:
            return

        for tgt in range(i_lo, j_hi + 1):
            if not gt_valid[tgt]:
                continue
            t_q = float(clean_ts[tgt])
            ins = int(np.searchsorted(rem_ts, t_q, side="left"))
            pk = ins - 1 if ins > 0 else None
            xk = ins if ins < len(rem_ts) else None

            dt_p = (t_q - float(rem_ts[pk])) if pk is not None else math.inf
            dt_x = (float(rem_ts[xk]) - t_q) if xk is not None else math.inf
            nk = pk if dt_p <= dt_x else xk
            min_dt = min(dt_p, dt_x)

            if nk is not None and min_dt <= 120.0:
                pred = rem_en[nk]
                conf = max(58.0, min(100.0, 94.0 - min_dt / 3.0))
            elif pk is not None and xk is not None:
                gap = max(1e-6, float(rem_ts[xk] - rem_ts[pk]))
                dist = float(np.hypot(*(rem_en[xk] - rem_en[pk])))
                if gap >= 300.0 and dist <= 120.0:
                    pred = 0.5 * (rem_en[pk] + rem_en[xk])
                    conf = 88.0
                elif (dist / gap) > 40.0 or gap > 1800.0:
                    pred = rem_en[nk] if nk is not None else rem_en[pk]
                    conf = 35.0
                else:
                    u = max(0.0, min(1.0, (t_q - float(rem_ts[pk])) / gap))
                    pred = (1.0 - u) * rem_en[pk] + u * rem_en[xk]
                    conf = max(35.0, 82.0 - gap / 30.0)
            else:
                pred = rem_en[nk] if nk is not None else rem_en[0]
                conf = 30.0

            err = float(np.hypot(*(pred - clean_en[tgt])))
            implied_r95 = -120.0 * math.log(max(0.08, min(0.995, conf / 100.0)))
            errors.append(err)
            legacy_r95.append(implied_r95)

    @staticmethod
    def _summarize_metrics(
        method: str,
        holdout_mode: str,
        errors: list[float],
        denoms: list[float],
        modes: list[str],
        stp_caps: list[Optional[float]],
        legacy_r95: list[float],
        legacy_median_m: float,
        conformal_calibrate: bool,
    ) -> MethodValidationMetrics:
        n_eval = len(errors)
        if n_eval == 0:
            return MethodValidationMetrics(
                method=method,
                holdout_mode=holdout_mode,
                n_evaluated=0,
                mean_error_m=0.0,
                median_error_m=0.0,
                p90_error_m=0.0,
                max_error_m=0.0,
                rmse_m=0.0,
                improvement_vs_legacy_pct=0.0,
                empirical_coverage_95=0.0,
            )

        err_arr = np.asarray(errors, dtype=np.float64)
        mean_m = float(np.mean(err_arr))
        med_m = float(np.median(err_arr))
        p90_m = float(np.percentile(err_arr, 90.0))
        max_m = float(np.max(err_arr))
        rmse_m = float(np.sqrt(np.mean(err_arr ** 2)))

        if method == "legacy_nearest":
            imp_pct = 0.0
            r95_arr = np.asarray(legacy_r95, dtype=np.float64)
            cov95 = float(np.mean(err_arr <= r95_arr)) if len(r95_arr) == n_eval else 0.0
        else:
            imp_pct = ((legacy_median_m - med_m) / legacy_median_m * 100.0) if legacy_median_m > 1e-9 else 0.0
            den_arr = np.asarray(denoms, dtype=np.float64)
            scores = err_arr / np.maximum(den_arr, 1e-3)

            if method == "linear_baseline" or not conformal_calibrate or n_eval < 4:
                r95_pred = RAYLEIGH_Q95_UNIT * den_arr
            else:
                k_folds = min(5, n_eval)
                # Contiguous temporal blocks avoid short-lag autocorrelation leakage in calibration splits
                fold_ids = np.minimum(k_folds - 1, (np.arange(n_eval) * k_folds) // n_eval)
                r95_pred = np.zeros(n_eval, dtype=np.float64)
                modes_arr = np.asarray(modes, dtype=object)

                for fid in range(k_folds):
                    train_mask = fold_ids != fid
                    test_mask = fold_ids == fid
                    q_glob = conformal_quantile_95(scores[train_mask], fallback=RAYLEIGH_Q95_UNIT)
                    q_map = {
                        m_key: conformal_quantile_95(
                            scores[train_mask & (modes_arr == m_key)],
                            fallback=q_glob,
                        )
                        for m_key in MODE_UNCERTAINTY_PARAMS
                    }
                    for t_idx in np.where(test_mask)[0]:
                        mk = str(modes_arr[t_idx])
                        r95_pred[t_idx] = q_map.get(mk, q_glob) * float(den_arr[t_idx])

            if len(stp_caps) == n_eval:
                for idx_c, stp_c in enumerate(stp_caps):
                    if stp_c is not None and math.isfinite(float(stp_c)):
                        r95_pred[idx_c] = min(r95_pred[idx_c], float(stp_c))
            r95_pred = np.maximum(0.1, r95_pred)
            cov95 = float(np.mean(err_arr <= r95_pred))

        return MethodValidationMetrics(
            method=method,
            holdout_mode=holdout_mode,
            n_evaluated=n_eval,
            mean_error_m=round(mean_m, 3),
            median_error_m=round(med_m, 3),
            p90_error_m=round(p90_m, 3),
            max_error_m=round(max_m, 3),
            rmse_m=round(rmse_m, 3),
            improvement_vs_legacy_pct=round(imp_pct, 2),
            empirical_coverage_95=round(cov95, 4),
        )
