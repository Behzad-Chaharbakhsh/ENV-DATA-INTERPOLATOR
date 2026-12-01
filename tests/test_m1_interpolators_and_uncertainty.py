# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 Unit & Integration Tests: Pure-NumPy Kinematic Reconstructors, Uncertainty & Zero-SciPy Gate (F6, F8)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from qgis.core import QgsApplication

from environmental_data_interpolator.core.geodesy import MetricProjector
from environmental_data_interpolator.core.interpolators import (
    RAYLEIGH_Q95_UNIT,
    HermiteSessionCurve,
    calibrate_conformal_q95_by_mode,
    compute_unnormalized_sigmas,
    run_kalman_rts_smoother,
    scale_uncertainty_to_95,
)


def _ensure_qgis() -> QgsApplication:
    app = QgsApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        QgsApplication.setPrefixPath("/usr", True)
        app = QgsApplication([], False)
        app.initQgis()
        setattr(sys, "_edi_qgs_app", app)
    return app


_QGS_APP = _ensure_qgis()


def test_turn_damped_pchip_zero_overshoot_on_90deg_corner_and_180deg_hairpin() -> None:
    proj = MetricProjector(45.0700, 7.6800)

    # 90-degree East-then-North street corner: (0,0) -> (100,0) -> (100,100)
    en_corner = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]], dtype=np.float64)
    ts_corner = np.array([0.0, 50.0, 100.0], dtype=np.float64)
    sigs = np.array([5.0, 5.0, 5.0], dtype=np.float64)
    cids = np.array([0, 0, 0], dtype=int)

    curve = HermiteSessionCurve(en_corner, ts_corner, sigs, cids, proj, method="turn_damped_pchip")
    for t_q in np.linspace(0.0, 50.0, 21):
        e, n, _, _, loc_m = curve.evaluate_metric_interval(0, float(t_q))
        assert loc_m == "turn_damped_pchip"
        assert -1e-9 <= e <= 100.0 + 1e-9
        assert abs(n) <= 1e-9

    for t_q in np.linspace(50.0, 100.0, 21):
        e, n, _, _, _ = curve.evaluate_metric_interval(1, float(t_q))
        assert abs(e - 100.0) <= 1e-9
        assert -1e-9 <= n <= 100.0 + 1e-9

    # 180-degree hairpin reversal: (0,0) -> (120,0) -> (0,0) must never overshoot east > 120.0
    en_hairpin = np.array([[0.0, 0.0], [120.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    hp_curve = HermiteSessionCurve(en_hairpin, ts_corner, sigs, cids, proj, method="turn_damped_pchip")
    for k_seg, t_lo, t_hi in ((0, 0.0, 50.0), (1, 50.0, 100.0)):
        for t_q in np.linspace(t_lo, t_hi, 25):
            e, n, _, _, _ = hp_curve.evaluate_metric_interval(k_seg, float(t_q))
            assert -1e-9 <= e <= 120.0 + 1e-9
            assert abs(n) <= 1e-9


def test_dwell_to_transit_hermite_ease_out_ramp_and_corridor_metro() -> None:
    proj = MetricProjector(45.0700, 7.6800)
    # Knot 0 & 1 in stay-point cluster 1, then knot 2 departs 60m East in 30s (2.0 m/s)
    en = np.array([[0.0, 0.0], [1.0, 0.0], [61.0, 0.0], [121.0, 0.0]], dtype=np.float64)
    ts = np.array([0.0, 200.0, 230.0, 260.0], dtype=np.float64)
    sigs = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    cids = np.array([1, 1, 0, 0], dtype=int)

    curve = HermiteSessionCurve(en, ts, sigs, cids, proj, method="auto_hybrid")
    early = curve.evaluate_interval(1, 201.0)
    mid = curve.evaluate_interval(1, 215.0)
    assert early.speed_mps < mid.speed_mps

    # Metro corridor (> 18 m/s: 900m in 30s = 30 m/s)
    en_metro = np.array([[0.0, 0.0], [900.0, 100.0], [1800.0, 300.0]], dtype=np.float64)
    ts_metro = np.array([0.0, 30.0, 60.0], dtype=np.float64)
    metro_curve = HermiteSessionCurve(
        en_metro,
        ts_metro,
        np.array([15.0, 15.0, 15.0]),
        np.array([0, 0, 0], dtype=int),
        proj,
        method="auto_hybrid",
    )
    ms = metro_curve.evaluate_interval(0, 15.0)
    assert ms.location_method == "corridor_metro"
    assert ms.speed_mps > 20.0
    seg_pts = metro_curve.sample_segment_wgs84(0, max_step_m=50.0)
    assert len(seg_pts) >= 10


def test_adaptive_kalman_rts_smoother_reduces_gnss_jitter() -> None:
    rng = np.random.default_rng(42)
    ts = np.arange(0.0, 200.0, 5.0, dtype=np.float64)
    true_en = np.column_stack((1.4 * ts, 0.8 * ts))
    noisy_en = true_en + rng.normal(0.0, 6.0, size=true_en.shape)
    sigs = np.full(len(ts), 6.0, dtype=np.float64)

    sm_pos, sm_vel, sm_cov = run_kalman_rts_smoother(noisy_en, ts, sigs)
    raw_rmse = float(np.sqrt(np.mean(np.sum((noisy_en - true_en) ** 2, axis=1))))
    rts_rmse = float(np.sqrt(np.mean(np.sum((sm_pos - true_en) ** 2, axis=1))))
    assert rts_rmse < 0.70 * raw_rmse
    assert sm_vel.shape == true_en.shape

    # Verify Joseph-form covariance symmetry and positive-definiteness
    for k in range(len(ts)):
        cov_k = sm_cov[k]
        assert np.allclose(cov_k, cov_k.T, atol=1e-9)
        eigvals = np.linalg.eigvalsh(cov_k)
        assert np.all(eigvals > 0.0)


def test_anisotropic_uncertainty_and_conformal_calibration_invariants() -> None:
    # Midpoint of a 120s walking transit gap has higher uncertainty than near-anchor endpoints
    sp_near, sc_near, cap_near = compute_unnormalized_sigmas(
        regime="transit_interpolated",
        movement_mode="walking",
        location_method="turn_damped_pchip",
        timestamp=102.0,
        t_a=100.0,
        t_b=220.0,
        sigma_a_m=6.0,
        sigma_b_m=6.0,
        chord_dist_m=150.0,
    )
    sp_mid, sc_mid, cap_mid = compute_unnormalized_sigmas(
        regime="transit_interpolated",
        movement_mode="walking",
        location_method="turn_damped_pchip",
        timestamp=160.0,
        t_a=100.0,
        t_b=220.0,
        sigma_a_m=6.0,
        sigma_b_m=6.0,
        chord_dist_m=150.0,
    )
    assert sp_mid > sp_near
    assert sp_mid >= sc_mid

    # Map-matched road constraint tightens cross-track uncertainty relative to free-space
    sp_net, sc_net, _ = compute_unnormalized_sigmas(
        regime="transit_interpolated",
        movement_mode="driving",
        location_method="hmm_local_network",
        timestamp=160.0,
        t_a=100.0,
        t_b=220.0,
        sigma_a_m=8.0,
        sigma_b_m=8.0,
        chord_dist_m=1200.0,
    )
    sp_free, sc_free, _ = compute_unnormalized_sigmas(
        regime="transit_interpolated",
        movement_mode="driving",
        location_method="turn_damped_pchip",
        timestamp=160.0,
        t_a=100.0,
        t_b=220.0,
        sigma_a_m=8.0,
        sigma_b_m=8.0,
        chord_dist_m=1200.0,
    )
    assert sc_net < sc_free
    assert sp_net == pytest.approx(sp_free)

    sig_a, sig_c, r95, conf = scale_uncertainty_to_95(sp_mid, sc_mid, RAYLEIGH_Q95_UNIT, cap_mid)
    assert sig_a >= sig_c > 0.0
    assert conf == int(round(100.0 * math.exp(-r95 / 120.0)))

    # Disable conformal calibration -> returns theoretical Rayleigh factor sqrt(ln 20)
    q_uncal = calibrate_conformal_q95_by_mode(
        clean_en=np.zeros((6, 2)),
        clean_ts=np.arange(6, dtype=np.float64) * 10.0,
        clean_sigmas=np.full(6, 5.0),
        cluster_ids=np.zeros(6, dtype=int),
        session_ids=np.ones(6, dtype=int),
        method="auto_hybrid",
        max_interpolation_gap_s=1800.0,
        enable_calibration=False,
    )
    assert q_uncal["walking"] == pytest.approx(RAYLEIGH_Q95_UNIT, abs=1e-3)


def test_stock_qgis_subprocess_with_scipy_blocked() -> None:
    """Prove 100% of core imports, MergeEngine, and CrossValidator work when scipy is absent."""
    code = (
        "import importlib.abc, sys\n"
        "class _BlockScipy(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'scipy' or fullname.startswith('scipy.'):\n"
        "            raise ImportError('scipy blocked for stock-QGIS test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockScipy())\n"
        "from qgis.core import QgsApplication\n"
        "app = QgsApplication([], False); app.setPrefixPath('/usr', True); app.initQgis()\n"
        "from environmental_data_interpolator.core import (\n"
        "    CrossValidator, MergeEngine, load_measures_csv, load_positions_file\n"
        ")\n"
        "m, f, _ = load_measures_csv('environmental_data_interpolator/sample/user_measures_20260219_20260226_1.csv')\n"
        "p = load_positions_file('environmental_data_interpolator/sample/user_positions_20260219_20260226_1.csv')\n"
        "res = MergeEngine.merge(m[:150], p[:120], f)\n"
        "cv = CrossValidator.evaluate(p[:80], holdout_modes=['loocv'])\n"
        "assert len(res.records) == 150 and cv.best_median_error_m >= 0.0\n"
        "app.exitQgis()\n"
        "print('SCIPY_FREE_OK')\n"
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QGIS_PREFIX_PATH"] = "/usr"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SCIPY_FREE_OK" in proc.stdout
