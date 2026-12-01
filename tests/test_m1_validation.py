# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 Unit & Integration Tests: Quantitative Spatial Cross-Validation Engine & Turin Benchmark (F9)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsFeature,
    QgsFeedback,
    QgsField,
    QgsGeometry,
    QgsPointXY,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QMetaType, QVariant

from environmental_data_interpolator.core import (
    CrossValidator,
    EngineOptions,
    PositionRecord,
    load_positions_file,
)
from environmental_data_interpolator.core.geodesy import MetricProjector

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "environmental_data_interpolator" / "sample"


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


def test_cross_validator_turin_benchmark_beats_legacy_by_over_50_percent() -> None:
    positions = load_positions_file(SAMPLE_DIR / "user_positions_20260219_20260226_1.csv")
    report = CrossValidator.evaluate(
        positions,
        options=EngineOptions(),
        holdout_modes=("loocv", "block_60s", "block_180s", "block_300s"),
    )

    by_key = {(m.holdout_mode, m.method): m for m in report.metrics}
    assert ("loocv", "auto_hybrid") in by_key
    assert ("loocv", "turn_damped_pchip") in by_key
    assert ("loocv", "kalman_rts") in by_key
    assert ("loocv", "legacy_nearest") in by_key

    loocv_auto = by_key[("loocv", "auto_hybrid")]
    loocv_legacy = by_key[("loocv", "legacy_nearest")]
    assert loocv_auto.n_evaluated >= 1000
    assert loocv_legacy.median_error_m > 34.0
    assert loocv_auto.median_error_m < 18.0
    assert loocv_auto.improvement_vs_legacy_pct > 50.0
    assert 0.90 <= loocv_auto.empirical_coverage_95 <= 0.99

    b60_auto = by_key[("block_60s", "auto_hybrid")]
    assert b60_auto.improvement_vs_legacy_pct >= 45.0
    assert 0.90 <= b60_auto.empirical_coverage_95 <= 0.99

    assert report.best_method in {"auto_hybrid", "turn_damped_pchip", "kalman_rts"}
    assert report.best_median_error_m < 0.5 * report.legacy_median_error_m
    assert "auto_hybrid" in report.per_point_errors
    assert len(report.per_point_errors["auto_hybrid"]) == loocv_auto.n_evaluated


def test_cross_validator_with_offline_road_layer_and_edge_cases() -> None:
    # Fewer than 3 positions raises ValueError
    p_short = [
        PositionRecord(1, 100.0, "1970-01-01 00:01:40", 45.070, 7.680, 5.0),
        PositionRecord(2, 120.0, "1970-01-01 00:02:00", 45.071, 7.681, 5.0),
    ]
    with pytest.raises(ValueError):
        CrossValidator().evaluate(p_short)

    # L-shaped street corner road layer where linear chord cuts across the building block!
    proj = MetricProjector(45.0700, 7.6800)
    vl = QgsVectorLayer("LineString", "l_corner", "memory")
    vl.setCrs(proj.metric_crs)
    dp = vl.dataProvider()
    assert dp is not None
    f_ow = (
        QgsField("oneway", QMetaType.Type.QString)
        if Qgis.QGIS_VERSION_INT >= 33800
        else QgsField("oneway", QVariant.String)
    )
    dp.addAttributes([f_ow])
    vl.updateFields()

    feat = QgsFeature(vl.fields())
    feat.setGeometry(
        QgsGeometry.fromPolylineXY([QgsPointXY(0.0, 0.0), QgsPointXY(120.0, 0.0), QgsPointXY(120.0, 120.0)])
    )
    feat.setAttributes(["yes"])
    dp.addFeatures([feat])
    vl.updateExtents()

    # 5 anchors walking East then North around the corner
    en_walk = [(0.0, 0.0), (60.0, 0.0), (120.0, 0.0), (120.0, 60.0), (120.0, 120.0)]
    pos_walk = []
    for idx, (e_m, n_m) in enumerate(en_walk, start=1):
        lat, lon = proj.to_wgs84(e_m, n_m)
        pos_walk.append(PositionRecord(idx, idx * 40.0, "1970-01-01 00:00:40", lat, lon, 5.0))

    rep = CrossValidator.evaluate(
        pos_walk,
        options=EngineOptions(prefer_network=True),
        road_layer=vl,
        holdout_modes=("loocv",),
    )
    by_m = {m.method: m for m in rep.metrics}
    assert "offline_hmm_network" in by_m
    # When corner vertex (120, 0) is held out between (60, 0) and (120, 60),
    # offline_hmm_network routes through (120, 0) (~0m error), whereas linear_baseline
    # cuts the block at midpoint (90, 30) -> 30*sqrt(2) = 42.426m error!
    assert by_m["offline_hmm_network"].max_error_m < 1.0
    assert by_m["linear_baseline"].max_error_m == pytest.approx(30.0 * (2.0 ** 0.5), abs=0.5)

    # Cancellation via QgsFeedback
    fb = QgsFeedback()
    fb.cancel()
    rep_cancel = CrossValidator.evaluate(pos_walk, feedback=fb)
    assert isinstance(rep_cancel.to_dict(), dict)


def test_peer_review_regressions_qaction_timezone_conformal_and_oof_invariance() -> None:
    import types
    from qgis.PyQt.QtCore import QDate, QDateTime, QTime, Qt
    from environmental_data_interpolator.cartography import compat
    from environmental_data_interpolator.core.interpolators import conformal_quantile_95
    from environmental_data_interpolator.core.io_handlers import parse_timestamp
    import environmental_data_interpolator.plugin as plugin_mod

    # 1. Qt5 / Qt6 QAction fallback compatibility (QGIS 3.28 PyQt5 lacks QtGui.QAction)
    sentinel_qaction = object()
    mock_qtgui = types.SimpleNamespace()
    mock_qtwidgets = types.SimpleNamespace(QAction=sentinel_qaction)
    resolved = getattr(mock_qtgui, "QAction", None) or getattr(mock_qtwidgets, "QAction")
    assert resolved is sentinel_qaction
    assert compat.QAction is not None
    assert plugin_mod.QAction is compat.QAction

    # 2. QDateTime non-UTC conversion via toUTC() + naive timestamp offset support
    dt_offset = QDateTime(QDate(2026, 2, 19), QTime(14, 0, 0), Qt.TimeSpec.OffsetFromUTC, 3600)
    ts_utc = parse_timestamp(dt_offset)
    ts_ref = parse_timestamp("2026-02-19T13:00:00Z")
    assert ts_utc == pytest.approx(ts_ref, abs=1e-3)

    dt_local = QDateTime(QDate(2026, 2, 19), QTime(14, 0, 0), Qt.TimeSpec.LocalTime)
    ts_local = parse_timestamp(dt_local)
    assert ts_local == pytest.approx(dt_local.toUTC().toMSecsSinceEpoch() / 1000.0, abs=1e-3)

    ts_naive_cet = parse_timestamp("2026-02-19 14:00:00", default_tz_offset_hours=1.0)
    assert ts_naive_cet == pytest.approx(ts_ref, abs=1e-3)

    # 3. Unclipped finite-sample conformal order statistic for n >= 20
    large_scores = [float(i) for i in range(1, 41)]  # 1..40 (> 25.0)
    q95 = conformal_quantile_95(large_scores)
    # ceil(0.95 * 41) = ceil(38.95) = 39 -> 39.0 (must NOT be clipped to 25.0)
    assert q95 == pytest.approx(39.0)

    # 4. Strict out-of-fold invariance: perturbing a held-out point cannot leak into its prediction
    proj = MetricProjector(45.0700, 7.6800)
    base_en = [(i * 25.0, 0.0) for i in range(9)]
    pos_a = []
    pos_b = []
    for idx, (e_m, n_m) in enumerate(base_en, start=1):
        lat_a, lon_a = proj.to_wgs84(e_m, n_m)
        pos_a.append(PositionRecord(idx, idx * 20.0, "2026-02-19 12:00:00", lat_a, lon_a, 4.0))
        # Perturb interior anchor idx=5 (index 4) northward by +12.0 m
        lat_b, lon_b = proj.to_wgs84(e_m, n_m + (12.0 if idx == 5 else 0.0))
        pos_b.append(PositionRecord(idx, idx * 20.0, "2026-02-19 12:00:00", lat_b, lon_b, 4.0))

    rep_a = CrossValidator.evaluate(pos_a, methods=("auto_hybrid",), holdout_modes=("loocv",))
    rep_b = CrossValidator.evaluate(pos_b, methods=("auto_hybrid",), holdout_modes=("loocv",))
    # Interior folds correspond to indices 1..7 -> index 4 is fold index 3
    err_a_mid = rep_a.per_point_errors["auto_hybrid"][3]
    err_b_mid = rep_b.per_point_errors["auto_hybrid"][3]
    assert err_a_mid == pytest.approx(0.0, abs=1e-2)
    assert err_b_mid == pytest.approx(12.0, abs=2e-2)
