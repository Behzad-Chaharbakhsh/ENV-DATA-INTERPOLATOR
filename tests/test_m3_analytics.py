# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Milestone 3 Unit & Integration Tests for Analytics Charts & Offline HTML5 Report (F15)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import pytest
from qgis.core import QgsApplication
from qgis.PyQt.QtGui import QImage
from qgis.PyQt.QtSvg import QSvgRenderer

from environmental_data_interpolator.analytics import (
    CHART_KINDS,
    CHART_THEMES,
    OKABE_ITO_PALETTE,
    ChartEngine,
    export_all_charts_zip,
    export_chart,
    generate_html_report,
    get_chart_theme,
    get_who_guideline,
    render_chart_svg_string,
)
from environmental_data_interpolator.core import (
    CrossValidator,
    EngineOptions,
    MergeDiagnostics,
    MergeEngine,
    MergedRecord,
    MergeResult,
    load_measures_csv,
    load_positions_file,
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
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "environmental_data_interpolator" / "sample"


@pytest.fixture(scope="module")
def turin_full_result() -> MergeResult:
    measures, fields, _ = load_measures_csv(SAMPLE_DIR / "user_measures_20260219_20260226_1.csv")
    positions = load_positions_file(SAMPLE_DIR / "user_positions_20260219_20260226_1.csv")
    return MergeEngine.merge(measures, positions, fields, options=EngineOptions())


@pytest.fixture(scope="module")
def turin_cv_report():
    positions = load_positions_file(SAMPLE_DIR / "user_positions_20260219_20260226_1.csv")[:90]
    return CrossValidator.evaluate(
        positions,
        methods=["auto_hybrid", "turn_damped_pchip", "kalman_rts", "legacy_nearest"],
        holdout_modes=["loocv", "block_60s"],
    )


def _make_record(
    row_id: int,
    ts: float,
    pm25: float | None,
    pm10: float | None,
    no2_ppb: float | None = 18.0,
    regime: str = "transit_interpolated",
    mode: str = "walking",
    session_id: int = 1,
) -> MergedRecord:
    vals = {
        "pm 2.5 (ug/m3)": "" if pm25 is None else f"{pm25}",
        "pm 10 (ug/m3)": "" if pm10 is None else f"{pm10}",
        "NO2 (ppb)": "" if no2_ppb is None else f"{no2_ppb}",
    }
    num_vals = {
        "pm 2.5 (ug/m3)": pm25,
        "pm 10 (ug/m3)": pm10,
        "NO2 (ppb)": no2_ppb,
    }
    lat = None if regime == "unresolved_gap" else 45.06 + 0.0005 * row_id
    lon = None if regime == "unresolved_gap" else 7.68 + 0.0005 * row_id
    return MergedRecord(
        source_row=row_id,
        timestamp=ts,
        datetime_utc="2026-02-20 10:00:00",
        latitude=lat,
        longitude=lon,
        values=vals,
        numeric_values=num_vals,
        regime=regime,
        location_method="turn_damped_pchip" if lat is not None else "unresolved",
        movement_mode=mode,
        confidence_score=0 if lat is None else 84,
        uncertainty_radius_95_m=None if lat is None else 14.5,
        sigma_along_m=None if lat is None else 7.0,
        sigma_cross_m=None if lat is None else 4.0,
        azimuth_deg=45.0,
        speed_mps=None if lat is None else 1.5,
        gap_seconds=400.0 if lat is None else 30.0,
        anchor_distance_m=None if lat is None else 12.0,
        session_id=session_id,
        dwell_cluster_id=None,
        notes="",
    )


def test_themes_and_who_guidelines_contracts() -> None:
    assert CHART_KINDS == [
        "timeseries",
        "uncertainty_gaps",
        "kinematics",
        "regime_distribution",
        "cv_benchmark",
        "multi_pollutant",
    ]
    assert CHART_THEMES == [
        "Particle Night",
        "Scientific",
        "Minimal Light",
        "Ember Glow",
        "Monochrome Wire",
        "Journal Publication",
    ]
    assert len(OKABE_ITO_PALETTE) == 8
    jp = get_chart_theme("journal_publication")
    assert jp.name == "Journal Publication"
    assert jp.is_dark is False
    assert jp.series_palette == OKABE_ITO_PALETTE

    pn = get_chart_theme("Particle Night")
    assert pn.use_particle_glow is True

    mw = get_chart_theme("Monochrome Wire")
    assert mw.monochrome_dashes is True

    with pytest.raises(ValueError):
        get_chart_theme("UnknownThemeXYZ")
    with pytest.raises(ValueError):
        get_chart_theme("")

    w_pm25 = get_who_guideline("pm 2.5 (ug/m3)")
    assert w_pm25 is not None and w_pm25.threshold == 15.0
    w_pm10 = get_who_guideline("pm 10 (ug/m3)")
    assert w_pm10 is not None and w_pm10.threshold == 45.0
    w_no2_ppb = get_who_guideline("NO2 (ppb)")
    assert w_no2_ppb is not None and w_no2_ppb.threshold == 13.3 and w_no2_ppb.units == "ppb"
    w_no2_ug = get_who_guideline("NO2 (ug/m3)")
    assert w_no2_ug is not None and w_no2_ug.threshold == 25.0
    assert get_who_guideline("pm 2.5 (Plume AQI)") is None
    assert get_who_guideline("VOC (ppb)") is None


def test_all_6_chart_kinds_and_6_themes_png_svg_pdf_and_qimage(
    tmp_path: Path,
    turin_full_result: MergeResult,
    turin_cv_report,
) -> None:
    for kind in CHART_KINDS:
        for fmt in ("png", "svg", "pdf"):
            out_file = tmp_path / f"chart_{kind}.{fmt}"
            ret = export_chart(
                turin_full_result,
                out_file,
                kind=kind,
                field_name="pm 10 (ug/m3)",
                theme="Scientific",
                fmt=fmt,
                dpi=150,
                cv_report=turin_cv_report,
                watermark_text="Turin Campaign 2026",
                include_logo=True,
            )
            assert ret == out_file
            assert out_file.is_file() and out_file.stat().st_size > 500
            raw_bytes = out_file.read_bytes()
            if fmt == "png":
                assert raw_bytes.startswith(b"\x89PNG\r\n\x1a\n")
                qimg = QImage(str(out_file))
                assert not qimg.isNull()
                assert qimg.width() > 1000 and qimg.height() > 600
            elif fmt == "pdf":
                assert raw_bytes.startswith(b"%PDF-")
            else:
                svg_txt = raw_bytes.decode("utf-8")
                assert svg_txt.startswith("<svg")
                assert "<text" in svg_txt and "<path" in svg_txt
                assert "QtCharts" not in svg_txt
                assert "not available" not in svg_txt.lower()
                assert "Turin Campaign 2026" in svg_txt
                assert QSvgRenderer(raw_bytes).isValid()
                urls = re.findall(r"https?://[^\s\"'<>]+", svg_txt)
                assert all("w3.org" in u for u in urls)

    for theme_name in CHART_THEMES:
        svg_s = render_chart_svg_string(
            turin_full_result,
            kind="timeseries",
            field_name="pm 2.5 (ug/m3)",
            theme=theme_name,
            watermark_text="",
            include_logo=False,
        )
        assert svg_s.startswith("<svg")
        assert "WHO 2021 PM2.5" in svg_s
        assert "BCH" in svg_s
        qimg_mem = ChartEngine.render_qimage(
            turin_full_result,
            kind="timeseries",
            field_name="pm 2.5 (ug/m3)",
            theme=theme_name,
            width=900,
            height=520,
            dpi=120,
        )
        assert not qimg_mem.isNull()
        assert qimg_mem.width() > 400 and qimg_mem.height() > 250


def test_turin_unclamped_spike_394_21_and_gap_breaks(turin_full_result: MergeResult) -> None:
    fig = ChartEngine.build_matplotlib_figure(
        turin_full_result,
        kind="timeseries",
        field_name="pm 10 (ug/m3)",
        theme="Journal Publication",
    )
    assert fig is not None
    main_ax = fig.axes[1]
    ylo, yhi = main_ax.get_ylim()
    assert yhi > 394.21, f"Expected unclamped Y-max > 394.21, got {yhi}"
    assert ylo >= 0.0

    svg_pm10 = render_chart_svg_string(
        turin_full_result,
        kind="timeseries",
        field_name="pm 10 (ug/m3)",
        theme="Scientific",
    )
    assert "Peak: 394.21" in svg_pm10
    assert "WHO 2021 PM10" in svg_pm10

    line_data_y = main_ax.lines[0].get_ydata()
    nan_count = sum(1 for v in line_data_y if v != v)
    assert nan_count >= 3, f"Expected >= 3 sensor dropout NaN breaks on Turin dataset, got {nan_count}"


def test_edge_cases_zero_records_single_record_constant_and_zip_zero_return(
    tmp_path: Path,
    turin_cv_report,
) -> None:
    empty_res = MergeResult(
        records=[],
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=[],
        numeric_fields=[],
        field_types={},
        diagnostics=MergeDiagnostics(),
    )

    zip_empty = tmp_path / "empty_charts.zip"
    cnt_empty = export_all_charts_zip(empty_res, zip_empty)
    assert isinstance(cnt_empty, int) and cnt_empty == 0
    assert zip_empty.is_file() and zipfile.is_zipfile(zip_empty)

    no_num_rec = _make_record(1, 1700000000.0, None, None, None)
    no_num_rec.values = {"status": "ok"}
    no_num_rec.numeric_values = {}
    no_num_res = MergeResult(
        records=[no_num_rec],
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["source_row", "timestamp", "status"],
        numeric_fields=[],
        field_types={"status": "string"},
        diagnostics=MergeDiagnostics(total_measures_dedup=1, resolved_count=1),
    )
    zip_nonum = tmp_path / "nonum_charts.zip"
    cnt_nonum = export_all_charts_zip(no_num_res, zip_nonum)
    assert isinstance(cnt_nonum, int) and cnt_nonum == 0
    assert zipfile.is_zipfile(zip_nonum)

    # Single-record & constant-value datasets must never crash with ZeroDivisionError
    single_rec = _make_record(1, 1700000500.0, 42.0, 42.0, 15.0)
    single_res = MergeResult(
        records=[single_rec],
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)", "NO2 (ppb)"],
        numeric_fields=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)", "NO2 (ppb)"],
        field_types={"pm 2.5 (ug/m3)": "double", "pm 10 (ug/m3)": "double", "NO2 (ppb)": "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=1, resolved_count=1),
    )
    for k in CHART_KINDS:
        svg_1 = render_chart_svg_string(single_res, kind=k, field_name="pm 2.5 (ug/m3)")
        assert svg_1.startswith("<svg")

    # cv_benchmark on empty records=[] shell (as called by CrossValidateTrajectoryAlgorithm)
    cv_svg = render_chart_svg_string(empty_res, kind="cv_benchmark", cv_report=turin_cv_report)
    assert cv_svg.startswith("<svg")
    assert turin_cv_report.best_method in cv_svg

    zip_valid = tmp_path / "valid_suite.zip"
    cnt_valid = export_all_charts_zip(single_res, zip_valid, cv_report=turin_cv_report)
    assert cnt_valid == 3 + 5
    with zipfile.ZipFile(zip_valid, "r") as zf:
        names = zf.namelist()
        assert len(names) == 8
        for arc in names:
            assert zf.read(arc).startswith(b"\x89PNG")

    with pytest.raises(ValueError):
        export_chart(single_res, tmp_path / "bad.png", kind="invalid_kind")
    with pytest.raises(ValueError):
        export_chart(single_res, tmp_path / "bad.png", fmt="bmp")
    for bad_dpi in (0, -50, float("-inf"), float("inf"), float("nan"), True, 10**100):
        with pytest.raises(ValueError):
            export_chart(single_res, tmp_path / "bad.png", dpi=bad_dpi)  # type: ignore[arg-type]


def test_multi_pollutant_negative_values_and_zero_legend_warnings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    recwarn: pytest.WarningsRecorder,
) -> None:
    recs_all_neg = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 10.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07,
            longitude=7.68,
            values={"temp_c": str(-15.0 + i * 0.8), "dew_c": str(-20.0 + i * 0.5)},
            numeric_values={"temp_c": -15.0 + i * 0.8, "dew_c": -20.0 + i * 0.5},
            regime="transit_interpolated",
            location_method="turn_damped_pchip",
            movement_mode="walking",
            confidence_score=85,
            uncertainty_radius_95_m=12.0,
            sigma_along_m=8.0,
            sigma_cross_m=4.0,
            azimuth_deg=0.0,
            speed_mps=1.4,
            gap_seconds=10.0,
            anchor_distance_m=5.0,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(15)
    ]
    res_all_neg = MergeResult(
        records=recs_all_neg,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["temp_c", "dew_c"],
        numeric_fields=["temp_c", "dew_c"],
        field_types={"temp_c": "double", "dew_c": "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=15, resolved_count=15),
    )

    fig_neg = ChartEngine.build_matplotlib_figure(res_all_neg, kind="multi_pollutant", theme="Scientific")
    assert fig_neg is not None
    ax_top_neg, _, ax_who_neg = fig_neg.axes[1], fig_neg.axes[2], fig_neg.axes[3]
    ylo_neg, yhi_neg = ax_top_neg.get_ylim()
    assert -2.5 < ylo_neg < -1.0
    assert 0.2 <= yhi_neg < 2.0
    for line in ax_top_neg.lines:
        finite_y = [float(v) for v in line.get_ydata() if v == v]
        assert all(ylo_neg <= v <= yhi_neg for v in finite_y)
    assert ax_who_neg.get_xlim()[0] == 0.0
    for txt_obj in ax_who_neg.texts:
        assert txt_obj.get_position()[0] > 0.0
        assert not txt_obj.get_text().startswith("-")

    svg_neg = render_chart_svg_string(res_all_neg, kind="multi_pollutant", theme="Scientific")
    assert QSvgRenderer(svg_neg.encode("utf-8")).isValid()
    assert "e+" not in svg_neg.lower()
    export_chart(res_all_neg, tmp_path / "neg_all.png", kind="multi_pollutant")

    recs_zero_cross = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 10.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07,
            longitude=7.68,
            values={"temp_c": str(-5.0 if i < 20 else 0.4), "PM10": "25.0", "zero_ch": "0.0"},
            numeric_values={"temp_c": (-5.0 if i < 20 else 0.4), "PM10": 25.0, "zero_ch": 0.0},
            regime="transit_interpolated",
            location_method="turn_damped_pchip",
            movement_mode="walking",
            confidence_score=85,
            uncertainty_radius_95_m=12.0,
            sigma_along_m=8.0,
            sigma_cross_m=4.0,
            azimuth_deg=0.0,
            speed_mps=1.4,
            gap_seconds=10.0,
            anchor_distance_m=5.0,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(21)
    ]
    res_zero_cross = MergeResult(
        records=recs_zero_cross,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["temp_c", "PM10", "zero_ch"],
        numeric_fields=["temp_c", "PM10", "zero_ch"],
        field_types={"temp_c": "double", "PM10": "double", "zero_ch": "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=21, resolved_count=21),
    )
    fig_zc = ChartEngine.build_matplotlib_figure(res_zero_cross, kind="multi_pollutant", theme="Journal Publication")
    assert fig_zc is not None
    ylo_zc, yhi_zc = fig_zc.axes[1].get_ylim()
    assert -2.0 < ylo_zc < -0.8
    assert 1.0 < yhi_zc < 2.5

    # All-None numeric / kinematic / uncertainty dataset must emit zero legend warnings
    rec_null = _make_record(1, 1700001000.0, None, None, None, regime="transit_interpolated")
    rec_null.uncertainty_radius_95_m = None
    rec_null.gap_seconds = None
    rec_null.speed_mps = None
    res_null = MergeResult(
        records=[rec_null],
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)"],
        numeric_fields=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)"],
        field_types={"pm 2.5 (ug/m3)": "double", "pm 10 (ug/m3)": "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=1, resolved_count=1),
    )
    recwarn.clear()
    capsys.readouterr()
    for kind in CHART_KINDS:
        s_null = render_chart_svg_string(res_null, kind=kind, field_name="pm 2.5 (ug/m3)")
        assert s_null.startswith("<svg")
    captured = capsys.readouterr()
    assert "No artists with labels found" not in captured.err
    assert all("No artists with labels found" not in str(w.message) for w in recwarn.list)


def test_offline_html5_report_self_containment_and_xss_escaping(
    tmp_path: Path,
    turin_cv_report,
) -> None:
    rec_a = _make_record(1, 1700000000.0, 22.5, 65.0, 19.0, regime="exact_match", mode="walking")
    rec_a.notes = '<script>alert("xss_note")</script>'
    rec_b = _make_record(2, 1700000060.0, 18.0, 394.21, 14.0, regime="transit_interpolated", mode="cycling")
    xss_col = 'PM2.5 <img src=x onerror="alert(1)"> (ug/m3)'
    rec_a.numeric_values[xss_col] = 22.5
    rec_b.numeric_values[xss_col] = 18.0

    res = MergeResult(
        records=[rec_a, rec_b],
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)", "NO2 (ppb)", xss_col],
        numeric_fields=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)", "NO2 (ppb)", xss_col],
        field_types={},
        diagnostics=MergeDiagnostics(
            total_measures_raw=3,
            total_measures_dedup=2,
            duplicates_removed=1,
            sentinel_zeros_masked=4,
            resolved_count=2,
            interpolated_count=1,
            detected_projected_epsg=32632,
            messages=['<b>unsafe_diag_tag</b> & "quotes"'],
        ),
    )

    html_out = tmp_path / "report" / "diagnostic_report.html"
    ret_path = generate_html_report(res, html_out, cv_report=turin_cv_report, theme="Journal Publication")
    assert ret_path == html_out and html_out.is_file()
    doc = html_out.read_text(encoding="utf-8")

    assert doc.startswith("<!DOCTYPE html>")
    assert "<style>" in doc
    assert doc.count("<svg") >= 6
    assert '<script>alert("xss_note")</script>' not in doc
    assert "&lt;script&gt;alert(&quot;xss_note&quot;)&lt;/script&gt;" in doc
    assert '<img src=x onerror="alert(1)">' not in doc
    assert "&lt;b&gt;unsafe_diag_tag&lt;/b&gt;" in doc
    assert "394.21" in doc
    assert "EPSG:32632" in doc

    # Zero external CDN/web URLs anywhere in HTML5 report
    urls = re.findall(r"https?://[^\s\"'<>]+", doc)
    assert all(u in {"http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"} for u in urls), urls


def test_stock_qgis_subprocess_without_matplotlib_or_scipy(tmp_path: Path) -> None:
    script = f"""
import importlib.abc
import re
import sys
from pathlib import Path

class _BlockOptionalDeps(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "matplotlib" or fullname.startswith("matplotlib."):
            raise ImportError("Blocked matplotlib for stock-QGIS test")
        if fullname == "scipy" or fullname.startswith("scipy."):
            raise ImportError("Blocked scipy for stock-QGIS test")
        return None

sys.meta_path.insert(0, _BlockOptionalDeps())
sys.modules["matplotlib"] = None
sys.modules["scipy"] = None

# Import analytics BEFORE QgsApplication is initialized to test _ensure_qt_application() guard!
from environmental_data_interpolator.analytics import (
    CHART_KINDS,
    CHART_THEMES,
    ChartEngine,
    export_all_charts_zip,
    export_chart,
    generate_html_report,
    render_chart_svg_string,
)
from environmental_data_interpolator.core import (
    CrossValidator,
    EngineOptions,
    MergeDiagnostics,
    MergeEngine,
    MergedRecord,
    MergeResult,
    load_measures_csv,
    load_positions_file,
)

assert ChartEngine.is_matplotlib_available() is False

sample_dir = Path({str(SAMPLE_DIR)!r})
out_dir = Path({str(tmp_path)!r}) / "stock_qgis"
measures, fields, _ = load_measures_csv(sample_dir / "user_measures_20260219_20260226_1.csv")
positions = load_positions_file(sample_dir / "user_positions_20260219_20260226_1.csv")
res = MergeEngine.merge(measures[:220], positions[:80], fields, options=EngineOptions())
cv = CrossValidator.evaluate(positions[:50], methods=["turn_damped_pchip", "legacy_nearest"], holdout_modes=["loocv"])

for kind in CHART_KINDS:
    p_png = export_chart(res, out_dir / f"{{kind}}.png", kind=kind, field_name="pm 10 (ug/m3)", fmt="png", cv_report=cv)
    p_svg = export_chart(res, out_dir / f"{{kind}}.svg", kind=kind, field_name="pm 10 (ug/m3)", fmt="svg", cv_report=cv)
    p_pdf = export_chart(res, out_dir / f"{{kind}}.pdf", kind=kind, field_name="pm 10 (ug/m3)", fmt="pdf", cv_report=cv)
    assert p_png.read_bytes().startswith(b"\\x89PNG")
    assert p_pdf.read_bytes().startswith(b"%PDF-")
    svg_txt = p_svg.read_text(encoding="utf-8")
    assert svg_txt.startswith("<svg") and "<text" in svg_txt and "<path" in svg_txt
    assert "QtCharts" not in svg_txt and "fallback" not in svg_txt.lower()

# Verify negative & zero-crossing sensor channels in pure-QPainter stock-QGIS mode
neg_recs = [
    MergedRecord(
        i + 1, 1700000000.0 + i * 10.0, "2026-01-01 00:00:00", 45.07, 7.68,
        {{"temp_c": str(-15.0 + i * 0.8), "dew_c": str(-5.0 if i < 12 else 0.4)}},
        {{"temp_c": -15.0 + i * 0.8, "dew_c": (-5.0 if i < 12 else 0.4)}},
        "transit_interpolated", "turn_damped_pchip", "walking", 85, 12.0, 8.0, 4.0, 0.0, 1.4, 10.0, 5.0, 1, None,
    )
    for i in range(15)
]
neg_res = MergeResult(
    neg_recs, [], [], [], ["temp_c", "dew_c"], ["temp_c", "dew_c"],
    {{"temp_c": "double", "dew_c": "double"}}, MergeDiagnostics(total_measures_dedup=15, resolved_count=15),
)
neg_svg = render_chart_svg_string(neg_res, kind="multi_pollutant", theme="Scientific")
assert "e+" not in neg_svg.lower()
assert "Pk/Mn: -" not in neg_svg
for path_d in re.findall(r'd="([^"]+)"', neg_svg):
    nums = [abs(float(tok)) for tok in re.findall(r"-?[0-9]+(?:\\.[0-9]+)?(?:e[+-]?[0-9]+)?", path_d, re.I)]
    assert all(v < 5000.0 for v in nums), nums

try:
    export_chart(neg_res, out_dir / "inf_dpi.png", dpi=float("-inf"))
    raise AssertionError("Expected ValueError for dpi=-inf")
except ValueError:
    pass

for th in CHART_THEMES:
    s = render_chart_svg_string(res, kind="timeseries", field_name="pm 2.5 (ug/m3)", theme=th, watermark_text="WM")
    assert s.startswith("<svg") and "WM" in s
    qimg = ChartEngine.render_qimage(res, kind="timeseries", field_name="pm 2.5 (ug/m3)", theme=th)
    assert not qimg.isNull()

z_cnt = export_all_charts_zip(res, out_dir / "all.zip", theme="Particle Night", cv_report=cv)
assert z_cnt == len(res.numeric_fields) + 5

html_p = generate_html_report(res, out_dir / "report.html", cv_report=cv, theme="Minimal Light")
h_txt = html_p.read_text(encoding="utf-8")
assert h_txt.startswith("<!DOCTYPE html>") and "<svg" in h_txt and "QtCharts" not in h_txt
print("STOCK_QGIS_OK")
"""
    qgis_cfg = tmp_path / "qgis_cfg"
    qgis_cfg.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QGIS_PREFIX_PATH"] = "/usr"
    env["QGIS_CUSTOM_CONFIG_PATH"] = str(qgis_cfg)
    env["TMPDIR"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    assert "STOCK_QGIS_OK" in proc.stdout


def test_multi_pollutant_rare_spike_bound_gutter_and_uncertainty_gap_breaks(
    turin_full_result: MergeResult,
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    # 1. <5% extreme spike ([1e-8]*25 + [50000.0]) alongside PM2.5 = 18.0
    spike_recs = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 10.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07,
            longitude=7.68,
            values={"trace_gas": ("1e-8" if i < 25 else "50000.0"), "pm 2.5 (ug/m3)": "18.0"},
            numeric_values={"trace_gas": (1e-8 if i < 25 else 50000.0), "pm 2.5 (ug/m3)": 18.0},
            regime="transit_interpolated",
            location_method="turn_damped_pchip",
            movement_mode="walking",
            confidence_score=85,
            uncertainty_radius_95_m=10.0,
            sigma_along_m=6.0,
            sigma_cross_m=3.0,
            azimuth_deg=0.0,
            speed_mps=1.2,
            gap_seconds=10.0,
            anchor_distance_m=4.0,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(26)
    ]
    spike_res = MergeResult(
        records=spike_recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["trace_gas", "pm 2.5 (ug/m3)"],
        numeric_fields=["trace_gas", "pm 2.5 (ug/m3)"],
        field_types={"trace_gas": "double", "pm 2.5 (ug/m3)": "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=26, resolved_count=26),
    )

    fig_mp = ChartEngine.build_matplotlib_figure(spike_res, kind="multi_pollutant", theme="Scientific")
    assert fig_mp is not None
    ax_top = fig_mp.axes[1]
    ylo_s, yhi_s = ax_top.get_ylim()
    assert ylo_s == 0.0 and 5.0 <= yhi_s <= 6.5
    pm25_ys = [float(v) for v in ax_top.lines[1].get_ydata() if v == v]
    assert all(abs(v - 1.0) < 1e-6 for v in pm25_ys)

    # Single-channel timeseries must remain 100% raw un-clamped and un-normalized
    fig_ts = ChartEngine.build_matplotlib_figure(
        spike_res, kind="timeseries", field_name="trace_gas", theme="Scientific"
    )
    assert fig_ts is not None
    assert fig_ts.axes[1].get_ylim()[1] >= 50000.0

    # 2. Real 8-channel Turin multi_pollutant: ax_who Y-tick labels must not bleed into ax_corr
    fig_turin_mp = ChartEngine.build_matplotlib_figure(turin_full_result, kind="multi_pollutant", theme="Scientific")
    assert fig_turin_mp is not None
    canvas = FigureCanvasAgg(fig_turin_mp)
    canvas.draw()
    renderer = canvas.get_renderer()
    ax_corr, ax_who = fig_turin_mp.axes[2], fig_turin_mp.axes[3]
    corr_bbox = ax_corr.get_window_extent(renderer)
    for ytick_lbl in ax_who.get_yticklabels():
        if ytick_lbl.get_text():
            lbl_bbox = ytick_lbl.get_window_extent(renderer)
            assert lbl_bbox.x0 > corr_bbox.x1 + 4.0, (
                f"ax_who label {ytick_lbl.get_text()!r} (x0={lbl_bbox.x0:.1f}) "
                f"bleeds toward ax_corr (x1={corr_bbox.x1:.1f})"
            )

    # 3. uncertainty_gaps must split confidence_score across >180s dropouts (never bridge 12h gap)
    gap_recs = [
        _make_record(1, 1700000000.0, 12.0, 24.0, regime="exact_match"),
        _make_record(2, 1700000060.0, 13.0, 25.0, regime="transit_interpolated"),
        _make_record(3, 1700043260.0, 14.0, 26.0, regime="unresolved_gap"),
        _make_record(4, 1700043320.0, 15.0, 27.0, regime="exact_match"),
    ]
    gap_res = MergeResult(
        records=gap_recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)"],
        numeric_fields=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)"],
        field_types={"pm 2.5 (ug/m3)": "double", "pm 10 (ug/m3)": "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=4, resolved_count=3, unresolved_count=1),
    )
    fig_ug = ChartEngine.build_matplotlib_figure(gap_res, kind="uncertainty_gaps", theme="Scientific")
    assert fig_ug is not None
    ax_bot = fig_ug.axes[2]
    conf_y = list(ax_bot.lines[0].get_ydata())
    assert sum(1 for v in conf_y if v != v) >= 1


def test_stock_qgis_zero_tmp_leak_clamped_violins_and_dropout_splits(tmp_path: Path) -> None:
    sys_tmp = Path(os.sep, "tmp")
    script = f"""
import importlib.abc
import os
import re
import sys
from pathlib import Path

sys_tmp = Path({str(sys_tmp)!r})
before_tmp = set(os.listdir(sys_tmp))

class _BlockOptionalDeps(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "matplotlib" or fullname.startswith("matplotlib."):
            raise ImportError("Blocked matplotlib")
        if fullname == "scipy" or fullname.startswith("scipy."):
            raise ImportError("Blocked scipy")
        return None

sys.meta_path.insert(0, _BlockOptionalDeps())
sys.modules["matplotlib"] = None
sys.modules["scipy"] = None

from environmental_data_interpolator.analytics import export_chart, render_chart_svg_string
from environmental_data_interpolator.core.models import MergeDiagnostics, MergedRecord, MergeResult

out_dir = Path({str(tmp_path)!r}) / "zero_tmp_stock"

# 1. All-zero [0.0]*30 & WHO PM10 regime_distribution must clamp all SVG polygon/polyline y <= 792.0
zero_recs = [
    MergedRecord(
        i, 1700000000.0 + i * 10.0, "2026-01-01 00:00:00", 45.07, 7.68,
        {{"zero_col": "0.0", "pm 10 (ug/m3)": str(20.0 + (i % 5) * 12.0)}},
        {{"zero_col": 0.0, "pm 10 (ug/m3)": 20.0 + (i % 5) * 12.0}},
        ["exact_match", "dwell_hold", "transit_interpolated", "boundary_hold", "unresolved_gap"][i % 5],
        "turn_damped_pchip", "walking", 85, 10.0, 6.0, 3.0, 0.0, 1.2, 10.0, 4.0, 1, None,
    )
    for i in range(30)
]
zero_res = MergeResult(
    zero_recs, [], [], [], ["zero_col", "pm 10 (ug/m3)"], ["zero_col", "pm 10 (ug/m3)"],
    {{"zero_col": "double", "pm 10 (ug/m3)": "double"}},
    MergeDiagnostics(30, 30, 0, 0, 10, 0, 10, 1, 24, 18, 6, {{}}, {{}}, {{}}, {{}}, 32632, []),
)
svg_zero = render_chart_svg_string(
    zero_res, kind="regime_distribution", field_name="zero_col", watermark_text="Footer"
)
for pts_attr in re.findall(r'points="([^"]+)"', svg_zero):
    pairs = re.findall(r"(-?[0-9]+(?:\\.[0-9]+)?),(-?[0-9]+(?:\\.[0-9]+)?)", pts_attr)
    assert pairs
    for x_s, y_s in pairs:
        yv = float(y_s)
        assert 0.0 <= yv <= 626.0, f"Unclipped violin/line y={{yv}} > left_rect.bottom() (625.44) in SVG"

svg_who_reg = render_chart_svg_string(zero_res, kind="regime_distribution", field_name="pm 10 (ug/m3)")
assert "WHO 2021 PM10" in svg_who_reg

# 2. <5% extreme spike in multi_pollutant must keep y_hi <= 6.5 and emit zero 13-digit ticks
spike_recs = [
    MergedRecord(
        i, 1700000000.0 + i * 10.0, "2026-01-01 00:00:00", 45.07, 7.68,
        {{"trace_gas": ("1e-8" if i < 25 else "50000.0"), "PM2.5": "18.0"}},
        {{"trace_gas": (1e-8 if i < 25 else 50000.0), "PM2.5": 18.0}},
        "transit_interpolated", "turn_damped_pchip", "walking", 85, 10.0, 6.0, 3.0, 0.0, 1.2, 10.0, 4.0, 1, None,
    )
    for i in range(26)
]
spike_res = MergeResult(
    spike_recs, [], [], [], ["trace_gas", "PM2.5"], ["trace_gas", "PM2.5"],
    {{"trace_gas": "double", "PM2.5": "double"}},
    MergeDiagnostics(26, 26, 0, 0, 10, 0, 10, 1, 26, 20, 0, {{}}, {{}}, {{}}, {{}}, 32632, []),
)
svg_mp = render_chart_svg_string(spike_res, kind="multi_pollutant")
assert "5400000000000" not in svg_mp
assert "e+12" not in svg_mp.lower()

# 3. uncertainty_gaps >180s dropout break & unclipped dt<= badge
ug_recs = [
    MergedRecord(1, 1700000000.0, "2026-01-01 00:00:00", 45.07, 7.68, {{}}, {{}}, "exact_match",
                 "exact_match", "walking", 92, 8.0, 5.0, 3.0, 0.0, 1.2, 5.0, 2.0, 1, None),
    MergedRecord(2, 1700000060.0, "2026-01-01 00:01:00", 45.071, 7.681, {{}}, {{}}, "transit_interpolated",
                 "turn_damped_pchip", "walking", 80, 14.0, 8.0, 4.0, 0.0, 1.2, 60.0, 10.0, 1, None),
    MergedRecord(3, 1700043260.0, "2026-01-01 12:01:00", None, None, {{}}, {{}}, "unresolved_gap",
                 "unresolved", "unknown", 0, None, None, None, 0.0, None, 129921.5, None, 1, None),
    MergedRecord(4, 1700043320.0, "2026-01-01 12:02:00", 45.08, 7.69, {{}}, {{}}, "exact_match",
                 "exact_match", "walking", 95, 7.0, 4.0, 3.0, 0.0, 1.1, 4.0, 1.5, 1, None),
]
ug_res = MergeResult(
    ug_recs, [], [], [], [], [], {{}},
    MergeDiagnostics(4, 4, 0, 0, 2, 0, 2, 0, 3, 1, 1, {{}}, {{}}, {{}}, {{}}, 32632, []),
)
svg_ug = render_chart_svg_string(ug_res, kind="uncertainty_gaps")
assert "dt&lt;=1.3e+05s" in svg_ug or "dt<=1.3e+05s" in svg_ug
conf_paths = sum(
    m.group(1).count("<path")
    for m in re.finditer(r'<g[^>]*stroke-width="1\\.9"[^>]*>(.*?)</g>', svg_ug, re.S)
)
assert conf_paths == 2, f"Expected 2 broken confidence paths across >180s gap, got {{conf_paths}}"
# Ensure PNG and PDF exports in stock-QGIS mode also leak zero /tmp files
export_chart(ug_res, out_dir / "ug.png", kind="uncertainty_gaps", fmt="png")
export_chart(ug_res, out_dir / "ug.pdf", kind="uncertainty_gaps", fmt="pdf")

after_tmp = set(os.listdir(sys_tmp))
diff_tmp = after_tmp - before_tmp
assert diff_tmp == set(), f"Leaked files in /tmp: {{diff_tmp}}"
print("ZERO_TMP_STOCK_OK")
"""
    env = dict(os.environ)
    env.pop("TMPDIR", None)
    env.pop("TEMP", None)
    env.pop("TMP", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QGIS_PREFIX_PATH"] = "/usr"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    assert "ZERO_TMP_STOCK_OK" in proc.stdout


def _assert_well_formed_xml(svg_markup: str) -> None:
    from qgis.PyQt.QtCore import QXmlStreamReader

    assert re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", svg_markup) is None
    reader = QXmlStreamReader(svg_markup)
    while not reader.atEnd():
        reader.readNext()
    assert not reader.hasError(), f"XML parse error: {reader.errorString()}"


def test_mathtext_disabled_xml_control_chars_and_exact_field_precedence(
    tmp_path: Path,
    recwarn: pytest.WarningsRecorder,
) -> None:
    from environmental_data_interpolator.core.models import (
        MethodValidationMetrics,
        PositionRecord,
        ValidationReport,
    )

    # 1. Dollar-sign tokens ($PM_2_5$, $\invalidmacro$, $x_1_2$) must never crash mathtext
    math_col_a = "$PM_2_5$"
    math_col_b = r"$\invalidmacro$"
    wm_math = "Sensor $x_1_2$ calibration"
    math_recs = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 15.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07 + i * 0.0002,
            longitude=7.68 + i * 0.0002,
            values={math_col_a: str(15.0 + i), math_col_b: str(25.0 + 2.0 * i)},
            numeric_values={math_col_a: 15.0 + i, math_col_b: 25.0 + 2.0 * i},
            regime="exact_match" if i % 2 == 0 else "transit_interpolated",
            location_method="turn_damped_pchip",
            movement_mode="walking",
            confidence_score=90,
            uncertainty_radius_95_m=6.0,
            sigma_along_m=4.0,
            sigma_cross_m=2.0,
            azimuth_deg=15.0,
            speed_mps=1.3,
            gap_seconds=15.0,
            anchor_distance_m=3.0,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(8)
    ]
    math_res = MergeResult(
        records=math_recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=[math_col_a, math_col_b],
        numeric_fields=[math_col_a, math_col_b],
        field_types={math_col_a: "double", math_col_b: "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=8, resolved_count=8),
    )
    math_cv = ValidationReport(
        metrics=[
            MethodValidationMetrics(
                method="$pchip_1_2$",
                holdout_mode="loocv",
                n_evaluated=5,
                mean_error_m=4.2,
                median_error_m=3.8,
                p90_error_m=7.1,
                max_error_m=9.5,
                rmse_m=4.8,
                improvement_vs_legacy_pct=52.0,
                empirical_coverage_95=0.95,
            )
        ],
        best_method="$pchip_1_2$",
        best_median_error_m=3.8,
        best_rmse_m=4.8,
        legacy_median_error_m=8.1,
        legacy_rmse_m=9.9,
        per_point_errors={"$pchip_1_2$": [1.5, 3.8, 7.1]},
        summary_text="Calibration $a_1_2$",
    )
    for kind in CHART_KINDS:
        svg_m = render_chart_svg_string(
            math_res, kind=kind, field_name=math_col_a, cv_report=math_cv, watermark_text=wm_math
        )
        _assert_well_formed_xml(svg_m)
        assert wm_math in svg_m
    assert "$PM_2_5$" in render_chart_svg_string(math_res, kind="timeseries", field_name=math_col_a)
    qimg_m = ChartEngine.render_qimage(math_res, kind="timeseries", field_name=math_col_a, watermark_text=wm_math)
    assert not qimg_m.isNull()
    export_chart(
        math_res, tmp_path / "math.png", kind="multi_pollutant", fmt="png", watermark_text=wm_math
    )
    export_chart(
        math_res, tmp_path / "math.pdf", kind="cv_benchmark", fmt="pdf", cv_report=math_cv, watermark_text=wm_math
    )
    assert export_all_charts_zip(math_res, tmp_path / "math.zip", cv_report=math_cv, watermark_text=wm_math) == 7
    math_html = generate_html_report(math_res, tmp_path / "math.html", cv_report=math_cv).read_text(encoding="utf-8")
    assert "$PM_2_5$" in math_html

    # 2. ASCII control chars (\x00-\x08, \x0b, \x0c, \x0e-\x1f, \x7f) stripped cleanly without warnings
    ctrl_col = "PM2.5\x00\x07\x0b\x0c\x1f\x7f (ug/m3)"
    ctrl_wm = "WM\x0b\x00\x07\x0c\x1f\x7ftest"
    ctrl_recs = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 10.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07,
            longitude=7.68,
            values={ctrl_col: str(12.0 + i)},
            numeric_values={ctrl_col: 12.0 + i},
            regime="exact_match",
            location_method="exact_match",
            movement_mode="walking",
            confidence_score=90,
            uncertainty_radius_95_m=5.0,
            sigma_along_m=3.0,
            sigma_cross_m=2.0,
            azimuth_deg=0.0,
            speed_mps=1.2,
            gap_seconds=10.0,
            anchor_distance_m=1.0,
            session_id=1,
            dwell_cluster_id=None,
            notes="note\x00\x07\x0b\x0c\x1fend",
        )
        for i in range(6)
    ]
    ctrl_outlier = PositionRecord(
        source_row=1,
        timestamp=1700000015.0,
        datetime_utc="2026-01-01 00:00:15",
        latitude=45.08,
        longitude=7.69,
        is_outlier=True,
        outlier_reason="spike\x00\x0bv=35.0",
    )
    ctrl_res = MergeResult(
        records=ctrl_recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[ctrl_outlier],
        field_order=[ctrl_col],
        numeric_fields=[ctrl_col],
        field_types={ctrl_col: "double"},
        diagnostics=MergeDiagnostics(
            total_measures_dedup=6,
            resolved_count=6,
            messages=["diag\x00\x07\x0cmsg"],
        ),
    )
    recwarn.clear()
    for kind in CHART_KINDS:
        svg_c = render_chart_svg_string(
            ctrl_res, kind=kind, field_name=ctrl_col, cv_report=math_cv, watermark_text=ctrl_wm
        )
        _assert_well_formed_xml(svg_c)
        assert "WMtest" in svg_c
    assert all("Glyph" not in str(w.message) for w in recwarn.list)

    ctrl_html = generate_html_report(ctrl_res, tmp_path / "ctrl.html", cv_report=math_cv).read_text(encoding="utf-8")
    assert re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", ctrl_html) is None
    assert "noteend" in ctrl_html and "diagmsg" in ctrl_html
    for inline_svg in re.findall(r"<svg\b.*?</svg>", ctrl_html, flags=re.DOTALL):
        _assert_well_formed_xml(inline_svg)

    # 3. Two-pass exact-first field_name matching on case-colliding columns (pm10, PM10, Pm10)
    case_recs = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 10.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07,
            longitude=7.68,
            values={"pm10": str(11.0 + i), "PM10": str(220.0 + i * 10.0), "Pm10": str(3300.0 + i * 100.0)},
            numeric_values={"pm10": 11.0 + i, "PM10": 220.0 + i * 10.0, "Pm10": 3300.0 + i * 100.0},
            regime="exact_match",
            location_method="exact_match",
            movement_mode="walking",
            confidence_score=90,
            uncertainty_radius_95_m=5.0,
            sigma_along_m=3.0,
            sigma_cross_m=2.0,
            azimuth_deg=0.0,
            speed_mps=1.0,
            gap_seconds=10.0,
            anchor_distance_m=1.0,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(4)
    ]
    case_res = MergeResult(
        records=case_recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["pm10", "PM10", "Pm10"],
        numeric_fields=["pm10", "PM10", "Pm10"],
        field_types={"pm10": "double", "PM10": "double", "Pm10": "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=4, resolved_count=4),
    )
    svg_pm10_mixed = render_chart_svg_string(case_res, kind="timeseries", field_name="Pm10")
    assert "Peak: 3600" in svg_pm10_mixed
    assert "— Pm10" in svg_pm10_mixed
    svg_pm10_upper = render_chart_svg_string(case_res, kind="timeseries", field_name="PM10")
    assert "Peak: 250" in svg_pm10_upper
    svg_pm10_lower = render_chart_svg_string(case_res, kind="timeseries", field_name="pm10")
    assert "Peak: 14" in svg_pm10_lower


def test_overflow_safe_stats_qimage_dims_nonfinite_cv_and_stock_cdf_axis(tmp_path: Path) -> None:
    import warnings
    import numpy as np
    from environmental_data_interpolator.analytics.charts import (
        _compute_correlation_matrix,
        _compute_kde_envelope,
    )
    from environmental_data_interpolator.core.models import (
        MethodValidationMetrics,
        ValidationReport,
    )

    # 1. Overflow-safe Pearson r = -1.00 and KDE/HTML std at 1e80, 1e160, 1e200 with 0 RuntimeWarnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for amp in (1e80, 1e160, 1e200):
            big_recs = [
                MergedRecord(
                    source_row=i + 1,
                    timestamp=1700000000.0 + i * 10.0,
                    datetime_utc="2026-01-01 00:00:00",
                    latitude=45.07,
                    longitude=7.68,
                    values={"X": str(amp * (i + 1)), "Y": str(-amp * (i + 1))},
                    numeric_values={"X": amp * (i + 1), "Y": -amp * (i + 1)},
                    regime="exact_match" if i < 3 else "dwell_hold",
                    location_method="exact_match",
                    movement_mode="walking",
                    confidence_score=90,
                    uncertainty_radius_95_m=5.0,
                    sigma_along_m=3.0,
                    sigma_cross_m=2.0,
                    azimuth_deg=0.0,
                    speed_mps=1.0,
                    gap_seconds=10.0,
                    anchor_distance_m=1.0,
                    session_id=1,
                    dwell_cluster_id=None,
                )
                for i in range(6)
            ]
            corr = _compute_correlation_matrix(big_recs, ["X", "Y"])
            assert abs(float(corr[0, 1]) - (-1.0)) < 1e-12
            assert abs(float(corr[1, 0]) - (-1.0)) < 1e-12

            kde_g, kde_d = _compute_kde_envelope(np.asarray([amp * (i + 1) for i in range(6)], dtype=np.float64))
            assert np.all(np.isfinite(kde_g)) and np.all(np.isfinite(kde_d))

            big_res = MergeResult(
                records=big_recs,
                segments=[],
                clean_positions=[],
                flagged_outliers=[],
                field_order=["X", "Y"],
                numeric_fields=["X", "Y"],
                field_types={"X": "double", "Y": "double"},
                diagnostics=MergeDiagnostics(total_measures_dedup=6, resolved_count=6),
            )
            svg_mp = render_chart_svg_string(big_res, kind="multi_pollutant")
            assert "-1.00" in svg_mp
            svg_rd = render_chart_svg_string(big_res, kind="regime_distribution", field_name="X")
            _assert_well_formed_xml(svg_rd)
            html_big = generate_html_report(big_res, tmp_path / f"big_{amp:.0e}.html").read_text(encoding="utf-8")
            assert re.search(r"(?<![a-z])(?:[+-]?inf|nan)(?![a-z])", html_big, re.IGNORECASE) is None
            expected_std = f"{1.707825127659933 * amp:.3g}"
            assert expected_std in html_big

    # 2. ChartEngine.render_qimage width & height validation
    base_res = MergeResult(
        records=[_make_record(1, 1700000000.0, 12.0, 24.0), _make_record(2, 1700000060.0, 14.0, 28.0)],
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)"],
        numeric_fields=["pm 2.5 (ug/m3)", "pm 10 (ug/m3)"],
        field_types={"pm 2.5 (ug/m3)": "double", "pm 10 (ug/m3)": "double"},
        diagnostics=MergeDiagnostics(
            total_measures_dedup=2,
            resolved_count=2,
            conformal_q95_by_mode={"walking": float("inf"), "cycling": float("nan"), "driving": 1.75},
        ),
    )
    bad_dims = [
        True,
        False,
        np.bool_(True),
        "800",
        None,
        0,
        -10,
        0.5,
        16385,
        float("inf"),
        float("-inf"),
        float("nan"),
        np.float64("inf"),
    ]
    for bad in bad_dims:
        with pytest.raises(ValueError):
            ChartEngine.render_qimage(base_res, width=bad, height=400)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            ChartEngine.render_qimage(base_res, width=800, height=bad)  # type: ignore[arg-type]

    # 3. Non-finite cv_report & conformal_q95_by_mode sanitization across Matplotlib & HTML5
    svg_q95 = render_chart_svg_string(base_res, kind="cv_benchmark")
    _assert_well_formed_xml(svg_q95)
    assert "driving" in svg_q95

    inf_cv = ValidationReport(
        metrics=[
            MethodValidationMetrics(
                method="auto_hybrid",
                holdout_mode="loocv",
                n_evaluated=4,
                mean_error_m=float("inf"),
                median_error_m=float("inf"),
                p90_error_m=float("nan"),
                max_error_m=float("inf"),
                rmse_m=float("nan"),
                improvement_vs_legacy_pct=float("nan"),
                empirical_coverage_95=float("inf"),
            )
        ],
        best_method="auto_hybrid",
        best_median_error_m=float("inf"),
        best_rmse_m=float("nan"),
        legacy_median_error_m=float("inf"),
        legacy_rmse_m=float("-inf"),
        per_point_errors={"auto_hybrid": [float("inf"), float("nan"), -5.0]},
        summary_text="Degenerate holdout",
    )
    svg_inf_mpl = render_chart_svg_string(base_res, kind="cv_benchmark", cv_report=inf_cv)
    _assert_well_formed_xml(svg_inf_mpl)
    assert "inf m" not in svg_inf_mpl.lower() and "nan m" not in svg_inf_mpl.lower()
    assert "Median: N/A | RMSE: N/A" in svg_inf_mpl

    html_inf = generate_html_report(base_res, tmp_path / "inf_cv.html", cv_report=inf_cv).read_text(encoding="utf-8")
    assert "inf m" not in html_inf.lower() and "nan m" not in html_inf.lower()
    assert "nan%" not in html_inf.lower() and "inf%" not in html_inf.lower()
    assert "N/A" in html_inf

    # 4. Stock-QGIS subprocess: control-char XML, 1e160 r=-1.00, render_qimage dims, non-finite CV & CDF X-axis
    stock_script = f"""
import importlib.abc
import re
import sys
import warnings
from pathlib import Path
from qgis.PyQt.QtCore import QXmlStreamReader

class _BlockMpl(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "matplotlib" or fullname.startswith("matplotlib."):
            raise ImportError("Blocked matplotlib")
        if fullname == "scipy" or fullname.startswith("scipy."):
            raise ImportError("Blocked scipy")
        return None

sys.meta_path.insert(0, _BlockMpl())
sys.modules["matplotlib"] = None
sys.modules["scipy"] = None

from environmental_data_interpolator.analytics import ChartEngine, generate_html_report, render_chart_svg_string
from environmental_data_interpolator.core.models import (
    MergeDiagnostics,
    MergedRecord,
    MergeResult,
    MethodValidationMetrics,
    ValidationReport,
)

recs = [
    MergedRecord(
        i + 1, 1700000000.0 + i * 10.0, "2026-01-01 00:00:00", 45.07, 7.68,
        {{"X\\x0b\\x00": str(1e160 * (i + 1)), "Y": str(-1e160 * (i + 1))}},
        {{"X\\x0b\\x00": 1e160 * (i + 1), "Y": -1e160 * (i + 1)}},
        "exact_match", "exact_match", "walking", 90, 5.0, 3.0, 2.0, 0.0, 1.0, 10.0, 1.0, 1, None,
    )
    for i in range(6)
]
res = MergeResult(
    recs, [], [], [], ["X\\x0b\\x00", "Y"], ["X\\x0b\\x00", "Y"],
    {{"X\\x0b\\x00": "double", "Y": "double"}},
    MergeDiagnostics(total_measures_dedup=6, resolved_count=6),
)

with warnings.catch_warnings():
    warnings.simplefilter("error", RuntimeWarning)
    svg_mp = render_chart_svg_string(res, kind="multi_pollutant", watermark_text="WM\\x0b\\x00ok")
assert "-1.00" in svg_mp and "WMok" in svg_mp
xr = QXmlStreamReader(svg_mp)
while not xr.atEnd():
    xr.readNext()
assert not xr.hasError(), xr.errorString()

for bad in (True, False, "800", None, 0, -5, 16385, float("inf"), float("nan")):
    try:
        ChartEngine.render_qimage(res, width=bad, height=400)
        raise AssertionError(f"Expected ValueError for width={{bad!r}}")
    except ValueError:
        pass

# Valid CV report: verify Stock-QGIS CDF X-axis title "Spatial Error (m)" & 5 tick numbers
valid_cv = ValidationReport(
    metrics=[
        MethodValidationMetrics("turn_damped_pchip", "loocv", 5, 4.5, 3.2, 8.0, 20.0, 5.1, 55.0, 0.95),
        MethodValidationMetrics("legacy_nearest", "loocv", 5, 12.0, 10.5, 18.0, 32.0, 14.2, 0.0, 0.80),
    ],
    best_method="turn_damped_pchip",
    best_median_error_m=3.2,
    best_rmse_m=5.1,
    legacy_median_error_m=10.5,
    legacy_rmse_m=14.2,
    per_point_errors={{"turn_damped_pchip": [1.0, 3.2, 8.0, 20.0], "legacy_nearest": [4.0, 10.5, 20.0, 40.0]}},
    summary_text="OK",
)
svg_cv = render_chart_svg_string(res, kind="cv_benchmark", cv_report=valid_cv, watermark_text="CV Footer")
assert "Spatial Error (m)" in svg_cv
assert "Empirical CDF (%)" in svg_cv
for expected_tick in (">0<", ">10.5<", ">21<", ">31.5<", ">42<"):
    assert expected_tick in svg_cv, f"Missing CDF X-axis tick {{expected_tick}} in Stock-QGIS SVG"

# Non-finite CV report in Stock-QGIS mode must never emit five '0' Y-ticks or 'inf m'
inf_cv = ValidationReport(
    metrics=[
        MethodValidationMetrics(
            "auto_hybrid", "loocv", 4, float("inf"), float("inf"), float("nan"), float("inf"),
            float("nan"), float("nan"), float("inf"),
        )
    ],
    best_method="auto_hybrid",
    best_median_error_m=float("inf"),
    best_rmse_m=float("nan"),
    legacy_median_error_m=float("inf"),
    legacy_rmse_m=float("nan"),
    per_point_errors={{"auto_hybrid": [float("inf"), float("nan")]}},
    summary_text="Inf test",
)
svg_inf_qt = render_chart_svg_string(res, kind="cv_benchmark", cv_report=inf_cv)
assert "inf m" not in svg_inf_qt.lower() and "nan m" not in svg_inf_qt.lower()
assert ">11.2<" in svg_inf_qt  # max_bar=10.0 * 1.12 => non-degenerate positive Y-axis!
html_p = generate_html_report(res, Path({str(tmp_path)!r}) / "stock_inf.html", cv_report=inf_cv)
assert "inf m" not in html_p.read_text(encoding="utf-8").lower()
print("ITER4_STOCK_ANALYTICS_OK")
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QGIS_PREFIX_PATH"] = "/usr"
    env["TMPDIR"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-c", stock_script],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Stock subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "ITER4_STOCK_ANALYTICS_OK" in proc.stdout


def test_multithreaded_matplotlib_rc_context_lock_and_deferred_canvas_safety(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import io
    import threading
    import time
    import matplotlib
    from matplotlib.backends.backend_svg import FigureCanvasSVG
    from environmental_data_interpolator.analytics.charts import _mpl_rc_context

    col_bad = r"$\invalidmacro$"
    wm_bad = r"Sensor $x_1_2$ $\badmacro$ calibration"
    recs = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 10.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07,
            longitude=7.68,
            values={col_bad: str(15.0 + i)},
            numeric_values={col_bad: 15.0 + i},
            regime="exact_match",
            location_method="turn_damped_pchip",
            movement_mode="walking",
            confidence_score=90,
            uncertainty_radius_95_m=6.0,
            sigma_along_m=4.0,
            sigma_cross_m=2.0,
            azimuth_deg=0.0,
            speed_mps=1.2,
            gap_seconds=10.0,
            anchor_distance_m=2.0,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(40)
    ]
    res = MergeResult(
        records=recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=[col_bad],
        numeric_fields=[col_bad],
        field_types={col_bad: "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=40, resolved_count=40),
    )

    orig_rc = (
        matplotlib.rcParams["text.parse_math"],
        matplotlib.rcParams["svg.fonttype"],
        matplotlib.rcParams["svg.hashsalt"],
    )

    # 1. Deterministic 2-thread Event interleaving proof: Thread B cannot enter _mpl_rc_context
    # while Thread A holds it, and global rcParams is restored identically after both exit.
    evt_a_inside = threading.Event()
    evt_b_started = threading.Event()
    timeline: list[str] = []
    b_observed: dict[str, object] = {}

    def _worker_a() -> None:
        with _mpl_rc_context("salt_thread_A"):
            timeline.append("A_enter")
            evt_a_inside.set()
            evt_b_started.wait(timeout=2.0)
            time.sleep(0.05)
            timeline.append("A_exit")

    def _worker_b() -> None:
        evt_a_inside.wait(timeout=2.0)
        evt_b_started.set()
        with _mpl_rc_context("salt_thread_B"):
            timeline.append("B_enter")
            b_observed["parse_math"] = matplotlib.rcParams["text.parse_math"]
            b_observed["fonttype"] = matplotlib.rcParams["svg.fonttype"]
            b_observed["hashsalt"] = matplotlib.rcParams["svg.hashsalt"]
            svg_b = render_chart_svg_string(res, kind="timeseries", field_name=col_bad, watermark_text=wm_bad)
            b_observed["has_text"] = "<text" in svg_b
            b_observed["has_macro"] = r"\invalidmacro" in svg_b
            timeline.append("B_exit")

    ta = threading.Thread(target=_worker_a)
    tb = threading.Thread(target=_worker_b)
    ta.start()
    tb.start()
    ta.join(timeout=10.0)
    tb.join(timeout=10.0)

    assert timeline == ["A_enter", "A_exit", "B_enter", "B_exit"]
    assert b_observed == {
        "parse_math": False,
        "fonttype": "none",
        "hashsalt": "salt_thread_B",
        "has_text": True,
        "has_macro": True,
    }
    assert (
        matplotlib.rcParams["text.parse_math"],
        matplotlib.rcParams["svg.fonttype"],
        matplotlib.rcParams["svg.hashsalt"],
    ) == orig_rc

    # 2. 4-worker ThreadPoolExecutor (>= 48 concurrent jobs) mixing SVG, QImage, PDF, & deferred fig.canvas.draw()
    def _stress_job(idx: int) -> tuple[bool, bool, str]:
        svg = render_chart_svg_string(res, kind="timeseries", field_name=col_bad, watermark_text=wm_bad)
        _assert_well_formed_xml(svg)
        assert "<text" in svg and r"\invalidmacro" in svg
        clip_ids = re.findall(r'<clipPath\s+id="([^"]+)"', svg)
        assert len(clip_ids) >= 1

        qimg = ChartEngine.render_qimage(
            res, kind="timeseries", field_name=col_bad, watermark_text=wm_bad, width=600, height=360
        )
        assert not qimg.isNull() and qimg.width() > 0

        if idx % 6 == 0:
            fig = ChartEngine.build_matplotlib_figure(
                res, kind="timeseries", field_name=col_bad, watermark_text=wm_bad
            )
            assert fig is not None
            fig.canvas.draw()  # type: ignore[attr-defined]
            sio_canvas = io.StringIO()
            fig.canvas.print_svg(sio_canvas)  # type: ignore[attr-defined]
            assert "<text" in sio_canvas.getvalue() and r"\invalidmacro" in sio_canvas.getvalue()
            sio_ext = io.StringIO()
            FigureCanvasSVG(fig).print_svg(sio_ext)
            assert "<text" in sio_ext.getvalue() and r"\invalidmacro" in sio_ext.getvalue()
            if idx in (0, 24):
                for save_fmt in ("png", "svg", "pdf"):
                    bio_sf = io.BytesIO()
                    fig.savefig(bio_sf, format=save_fmt, bbox_inches="tight")  # type: ignore[attr-defined]
                    assert len(bio_sf.getvalue()) > 64
        elif idx % 6 == 3:
            pdf_out = export_chart(
                res,
                tmp_path / f"concurrent_{idx}.pdf",
                kind="timeseries",
                field_name=col_bad,
                fmt="pdf",
                watermark_text=wm_bad,
            )
            assert pdf_out.read_bytes().startswith(b"%PDF-")

        return ("<text" in svg), (r"\invalidmacro" in svg), clip_ids[0]

    seen_clips: set[str] = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_stress_job, i) for i in range(48)]
        for fut in as_completed(futs):
            has_txt, has_mac, clip0 = fut.result()
            assert has_txt is True and has_mac is True
            seen_clips.add(clip0)

    assert len(seen_clips) == 48
    assert (
        matplotlib.rcParams["text.parse_math"],
        matplotlib.rcParams["svg.fonttype"],
        matplotlib.rcParams["svg.hashsalt"],
    ) == orig_rc


def test_uppercase_regime_and_metadata_case_colliding_columns_in_charts_and_html(tmp_path: Path) -> None:
    from environmental_data_interpolator.analytics.charts import _resolve_numeric_fields
    from environmental_data_interpolator.core.io_handlers import build_field_order

    recs = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 60.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07,
            longitude=7.68,
            values={
                "REGIME": str(510.0 + i * 10.0),
                "Confidence_Score": str(81.5 + i),
                "NOTES": str(3.5 + i),
                "pm10": str(21.0 + i),
            },
            numeric_values={
                "REGIME": 510.0 + i * 10.0,
                "Confidence_Score": 81.5 + i,
                "NOTES": 3.5 + i,
                "pm10": 21.0 + i,
            },
            regime="exact_match" if i < 2 else "dwell_hold",
            location_method="exact_match",
            movement_mode="walking",
            confidence_score=92,
            uncertainty_radius_95_m=5.0,
            sigma_along_m=3.0,
            sigma_cross_m=2.0,
            azimuth_deg=0.0,
            speed_mps=1.1,
            gap_seconds=60.0,
            anchor_distance_m=1.0,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(4)
    ]
    res = MergeResult(
        records=recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=build_field_order(["REGIME", "Confidence_Score", "NOTES", "pm10"]),
        numeric_fields=[
            "REGIME",
            "Confidence_Score",
            "NOTES",
            "pm10",
            "regime",
            "confidence_score",
            "session_id",
            "date (utc)",
        ],
        field_types={
            "REGIME": "double",
            "Confidence_Score": "double",
            "NOTES": "double",
            "pm10": "double",
        },
        diagnostics=MergeDiagnostics(total_measures_dedup=4, resolved_count=4),
    )

    resolved = _resolve_numeric_fields(res)
    assert resolved == ["REGIME", "Confidence_Score", "NOTES", "pm10"]

    html_out = generate_html_report(res, tmp_path / "regime_upper.html").read_text(encoding="utf-8")
    assert "Gap-aware time series for REGIME" in html_out
    assert "Stratified KDE violin/IQR distribution for REGIME" in html_out
    assert "Peak: 540" in html_out
    for expected_col in ("REGIME", "Confidence_Score", "NOTES", "pm10"):
        assert f"<td><strong>{expected_col}</strong></td>" in html_out
    for excluded_meta in ("regime", "confidence_score", "session_id"):
        assert f"<td><strong>{excluded_meta}</strong></td>" not in html_out


def test_matplotlib_savefig_print_figure_all_formats_and_fixed_dpi(tmp_path: Path) -> None:
    import gzip
    import io
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.backends.backend_svg import FigureCanvasSVG
    from matplotlib.transforms import Bbox

    col_bad = r"$\invalidmacro$"
    wm_bad = r"WM $x_1_2$ $\badmacro$"
    recs = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 15.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07,
            longitude=7.68,
            values={col_bad: str(20.0 + i * 2.5)},
            numeric_values={col_bad: 20.0 + i * 2.5},
            regime="exact_match",
            location_method="turn_damped_pchip",
            movement_mode="walking",
            confidence_score=92,
            uncertainty_radius_95_m=5.0,
            sigma_along_m=3.0,
            sigma_cross_m=2.0,
            azimuth_deg=0.0,
            speed_mps=1.2,
            gap_seconds=15.0,
            anchor_distance_m=1.5,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(12)
    ]
    res = MergeResult(
        records=recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=[col_bad],
        numeric_fields=[col_bad],
        field_types={col_bad: "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=12, resolved_count=12),
    )

    fig1 = ChartEngine.build_matplotlib_figure(
        res, kind="timeseries", field_name=col_bad, dpi=180, watermark_text=wm_bad
    )
    fig2 = ChartEngine.build_matplotlib_figure(
        res, kind="timeseries", field_name=col_bad, dpi=180, watermark_text=wm_bad
    )
    assert fig1 is not None and fig2 is not None
    orig_canvas = fig1.canvas  # type: ignore[attr-defined]
    orig_dpi = fig1.dpi  # type: ignore[attr-defined]
    assert orig_dpi == 180

    fig1.draw_without_rendering()  # type: ignore[attr-defined]

    # 1. fig.savefig across raster & vector formats with bbox_inches="tight", custom colors, metadata & pil_kwargs
    for raster_fmt in ("png", "jpg", "webp"):
        bio = io.BytesIO()
        fig1.savefig(  # type: ignore[attr-defined]
            bio,
            format=raster_fmt,
            dpi=180,
            bbox_inches="tight",
            facecolor="#0f172a",
            edgecolor="#334155",
            pil_kwargs={"optimize": True},
        )
        assert len(bio.getvalue()) > 128

    for raw_fmt in ("tif", "raw", "rgba"):
        bio_r = io.BytesIO()
        fig1.savefig(  # type: ignore[attr-defined]
            bio_r,
            format=raw_fmt,
            dpi=150,
            facecolor="#0f172a",
            edgecolor="#334155",
        )
        assert len(bio_r.getvalue()) > 128

    sio_svg1 = io.StringIO()
    sio_svg2 = io.StringIO()
    fig1.savefig(  # type: ignore[attr-defined]
        sio_svg1,
        format="svg",
        bbox_inches="tight",
        facecolor="#0f172a",
        edgecolor="#334155",
        transparent=True,
        metadata={"Title": "EDI"},
    )
    fig2.savefig(sio_svg2, format="svg", bbox_inches="tight")  # type: ignore[attr-defined]
    svg1_txt = sio_svg1.getvalue()
    svg2_txt = sio_svg2.getvalue()
    assert "<text" in svg1_txt and r"\invalidmacro" in svg1_txt
    clips1 = set(re.findall(r'<clipPath\s+id="([^"]+)"', svg1_txt))
    clips2 = set(re.findall(r'<clipPath\s+id="([^"]+)"', svg2_txt))
    assert clips1 and clips2 and clips1.isdisjoint(clips2)

    # Verify explicit Bbox uses fixed_dpi=72 (10.0 in * 72 = 720pt, NOT 10.0 * 180 = 1800pt)
    sio_bbox = io.StringIO()
    fig1.savefig(sio_bbox, format="svg", bbox_inches=Bbox([[0.5, 0.5], [10.5, 6.0]]))  # type: ignore[attr-defined]
    assert 'width="720pt"' in sio_bbox.getvalue()
    assert fig1.dpi == orig_dpi and fig1.canvas is orig_canvas  # type: ignore[attr-defined]

    bio_svgz = io.BytesIO()
    fig1.savefig(bio_svgz, format="svgz", bbox_inches="tight", metadata={"Title": "EDI"})  # type: ignore[attr-defined]
    svgz_unpacked = gzip.decompress(bio_svgz.getvalue()).decode("utf-8")
    assert "<svg" in svgz_unpacked and "<text" in svgz_unpacked

    bio_pdf = io.BytesIO()
    fig1.savefig(  # type: ignore[attr-defined]
        bio_pdf,
        format="pdf",
        bbox_inches="tight",
        facecolor="#0f172a",
        edgecolor="#334155",
        metadata={"Title": "EDI"},
    )
    assert bio_pdf.getvalue().startswith(b"%PDF-")

    # 2. fig.canvas.print_figure & direct print_* methods preserve fig.dpi and fig.canvas
    for pf_fmt in ("png", "svg", "pdf"):
        bio_pf = io.BytesIO()
        orig_canvas.print_figure(bio_pf, format=pf_fmt, bbox_inches="tight")
        assert len(bio_pf.getvalue()) > 64
        assert fig1.dpi == orig_dpi and fig1.canvas is orig_canvas  # type: ignore[attr-defined]

    raw_buf, (bw, bh) = orig_canvas.print_to_buffer()
    assert bw > 0 and bh > 0 and len(bytes(raw_buf)) == bw * bh * 4

    for direct_m in (
        orig_canvas.print_png,
        orig_canvas.print_jpg,
        orig_canvas.print_webp,
        orig_canvas.print_tif,
        orig_canvas.print_raw,
        orig_canvas.print_rgba,
        orig_canvas.print_svgz,
        orig_canvas.print_pdf,
    ):
        b_dir = io.BytesIO()
        direct_m(b_dir)
        assert len(b_dir.getvalue()) > 64
        assert fig1.dpi == orig_dpi and fig1.canvas is orig_canvas  # type: ignore[attr-defined]

    s_dir = io.StringIO()
    orig_canvas.print_svg(s_dir)
    assert "<text" in s_dir.getvalue() and r"\invalidmacro" in s_dir.getvalue()
    assert fig1.dpi == orig_dpi and fig1.canvas is orig_canvas  # type: ignore[attr-defined]

    # External FigureCanvasSVG / FigureCanvasPdf followed by fig1.savefig still works
    FigureCanvasSVG(fig1).print_svg(io.StringIO())
    FigureCanvasPdf(fig1).print_pdf(io.BytesIO())
    bio_after = io.BytesIO()
    fig1.savefig(bio_after, format="png", bbox_inches="tight")  # type: ignore[attr-defined]
    assert bio_after.getvalue().startswith(b"\x89PNG")


def test_cold_start_stock_qgis_multithreaded_concurrency_and_unique_html5_svg_ids(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET
    from qgis.PyQt.QtCore import QByteArray, QXmlStreamReader
    from qgis.PyQt.QtSvg import QSvgRenderer
    from environmental_data_interpolator.core.models import MethodValidationMetrics, ValidationReport

    recs = [
        MergedRecord(
            source_row=i + 1,
            timestamp=1700000000.0 + i * 30.0,
            datetime_utc="2026-01-01 00:00:00",
            latitude=45.07 + i * 1e-4,
            longitude=7.68 + i * 1e-4,
            values={"pm25": str(12.0 + i * 1.5), "no2": str(24.0 + i * 2.0)},
            numeric_values={"pm25": 12.0 + i * 1.5, "no2": 24.0 + i * 2.0},
            regime="exact_match" if i % 2 == 0 else "transit_interpolated",
            location_method="turn_damped_pchip",
            movement_mode="walking",
            confidence_score=91,
            uncertainty_radius_95_m=5.5,
            sigma_along_m=3.5,
            sigma_cross_m=2.0,
            azimuth_deg=35.0,
            speed_mps=1.3,
            gap_seconds=30.0,
            anchor_distance_m=2.0,
            session_id=1,
            dwell_cluster_id=None,
        )
        for i in range(10)
    ]
    res = MergeResult(
        records=recs,
        segments=[],
        clean_positions=[],
        flagged_outliers=[],
        field_order=["pm25", "no2"],
        numeric_fields=["pm25", "no2"],
        field_types={"pm25": "double", "no2": "double"},
        diagnostics=MergeDiagnostics(total_measures_dedup=10, resolved_count=10),
    )
    cv_rep = ValidationReport(
        metrics=[
            MethodValidationMetrics("turn_damped_pchip", "loocv", 8, 4.0, 3.0, 7.5, 14.0, 4.8, 52.0, 0.95),
            MethodValidationMetrics("legacy_nearest", "loocv", 8, 10.5, 9.2, 16.0, 28.0, 12.1, 0.0, 0.78),
        ],
        best_method="turn_damped_pchip",
        best_median_error_m=3.0,
        best_rmse_m=4.8,
        legacy_median_error_m=9.2,
        legacy_rmse_m=12.1,
        per_point_errors={"turn_damped_pchip": [1.5, 3.0, 6.0, 10.0], "legacy_nearest": [4.0, 9.2, 15.0, 24.0]},
        summary_text="CV OK",
    )

    # 1. Primary Matplotlib mode: literal watermark text inside <text> never mutated & 0 duplicate HTML5 IDs
    wm_lit = 'Check id="gradient1" url(#gradient1)'
    svg_lit = render_chart_svg_string(res, kind="timeseries", field_name="pm25", watermark_text=wm_lit)
    ET.fromstring(svg_lit)
    assert "url(#gradient1)" in svg_lit

    mpl_html = generate_html_report(res, tmp_path / "mpl_unique_ids.html", cv_report=cv_rep).read_text(encoding="utf-8")
    mpl_all_ids = re.findall(r'(?<=\s)id="([^"]+)"', mpl_html)
    assert len(mpl_all_ids) >= 6
    assert len(mpl_all_ids) == len(set(mpl_all_ids)), f"Duplicate HTML5 IDs in Matplotlib report: {mpl_all_ids}"
    mpl_svgs = re.findall(r"<svg\b.*?</svg>", mpl_html, flags=re.DOTALL)
    assert len(mpl_svgs) == 7  # masthead + 6 inline diagnostic charts
    for inline_svg in mpl_svgs:
        ET.fromstring(inline_svg)
        xr = QXmlStreamReader(inline_svg)
        while not xr.atEnd():
            xr.readNext()
        assert not xr.hasError(), xr.errorString()
        assert QSvgRenderer(QByteArray(inline_svg.encode("utf-8"))).isValid()
        local_ids = set(re.findall(r'(?<=\s)id="([^"]+)"', inline_svg))
        for ref_id in re.findall(r"url\(#([^)\"'\s]+)\)", inline_svg):
            assert ref_id in local_ids, f"Unresolved url(#{ref_id}) in Matplotlib inline SVG"

    # 2. Isolated cold-start Stock-QGIS subprocess: QCoreApplication.instance() is None on main thread,
    # 8 worker threads synchronize on Barrier(8) and render concurrently without SIGSEGV on work or exit!
    cold_stock_dir = tmp_path / "cold_stock"
    cold_stock_dir.mkdir(parents=True, exist_ok=True)
    cold_script = f"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.abc
import os
from pathlib import Path
import re
import sys
import threading
import xml.etree.ElementTree as ET

class _BlockMplScipy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "matplotlib" or fullname.startswith("matplotlib."):
            raise ImportError("Blocked matplotlib")
        if fullname == "scipy" or fullname.startswith("scipy."):
            raise ImportError("Blocked scipy")
        return None

sys.meta_path.insert(0, _BlockMplScipy())
sys.modules["matplotlib"] = None
sys.modules["scipy"] = None

from qgis.PyQt.QtCore import QByteArray, QCoreApplication, QXmlStreamReader
from qgis.PyQt.QtSvg import QSvgRenderer
from environmental_data_interpolator.analytics import (
    CHART_KINDS,
    ChartEngine,
    export_all_charts_zip,
    export_chart,
    generate_html_report,
    render_chart_svg_string,
)
from environmental_data_interpolator.core.models import (
    MergeDiagnostics,
    MergedRecord,
    MergeResult,
    MethodValidationMetrics,
    ValidationReport,
)

# Cold-start invariant: NO QCoreApplication exists on the main thread before worker threads launch!
assert QCoreApplication.instance() is None
assert ChartEngine.is_matplotlib_available() is False

recs = [
    MergedRecord(
        i + 1, 1700000000.0 + i * 30.0, "2026-01-01 00:00:00",
        45.07 + i * 1e-4, 7.68 + i * 1e-4,
        {{"pm25": str(12.0 + i * 1.5), "no2": str(24.0 + i * 2.0)}},
        {{"pm25": 12.0 + i * 1.5, "no2": 24.0 + i * 2.0}},
        "exact_match" if i % 2 == 0 else "transit_interpolated",
        "turn_damped_pchip", "walking", 91, 5.5, 3.5, 2.0, 35.0, 1.3, 30.0, 2.0, 1, None,
    )
    for i in range(10)
]
res = MergeResult(
    recs, [], [], [], ["pm25", "no2"], ["pm25", "no2"],
    {{"pm25": "double", "no2": "double"}},
    MergeDiagnostics(total_measures_dedup=10, resolved_count=10),
)
cv_rep = ValidationReport(
    metrics=[
        MethodValidationMetrics("turn_damped_pchip", "loocv", 8, 4.0, 3.0, 7.5, 14.0, 4.8, 52.0, 0.95),
        MethodValidationMetrics("legacy_nearest", "loocv", 8, 10.5, 9.2, 16.0, 28.0, 12.1, 0.0, 0.78),
    ],
    best_method="turn_damped_pchip",
    best_median_error_m=3.0,
    best_rmse_m=4.8,
    legacy_median_error_m=9.2,
    legacy_rmse_m=12.1,
    per_point_errors={{"turn_damped_pchip": [1.5, 3.0, 6.0, 10.0], "legacy_nearest": [4.0, 9.2, 15.0, 24.0]}},
    summary_text="CV OK",
)

out_dir = Path({str(cold_stock_dir)!r})
barrier = threading.Barrier(8)

def _worker(idx: int) -> int:
    if idx < 8:
        barrier.wait(timeout=10.0)
    kind = CHART_KINDS[idx % len(CHART_KINDS)]
    svg = render_chart_svg_string(
        res, kind=kind, field_name="pm25", cv_report=cv_rep,
        watermark_text='Check id="gradient1" url(#gradient1)', include_logo=True,
    )
    assert "url(#gradient1)" in svg
    qimg = ChartEngine.render_qimage(res, kind=kind, field_name="pm25", cv_report=cv_rep, width=420, height=260)
    assert not qimg.isNull() and qimg.width() == 420
    if idx % 5 == 0:
        p_png = export_chart(res, out_dir / f"w_{{idx}}.png", kind=kind, fmt="png", dpi=120, cv_report=cv_rep)
        assert p_png.read_bytes().startswith(b"\\x89PNG")
    elif idx % 5 == 1:
        p_pdf = export_chart(res, out_dir / f"w_{{idx}}.pdf", kind=kind, fmt="pdf", dpi=120, cv_report=cv_rep)
        assert p_pdf.read_bytes().startswith(b"%PDF-")
    elif idx % 5 == 2:
        n_zip = export_all_charts_zip(res, out_dir / f"w_{{idx}}.zip", cv_report=cv_rep)
        assert n_zip == 7
    return len(svg)

with ThreadPoolExecutor(max_workers=8) as pool:
    futs = [pool.submit(_worker, i) for i in range(40)]
    for fut in as_completed(futs):
        assert fut.result() > 200

html_txt = generate_html_report(res, out_dir / "stock_unique.html", cv_report=cv_rep).read_text(encoding="utf-8")
all_ids = re.findall(r'(?<=\\s)id="([^"]+)"', html_txt)
assert len(all_ids) >= 20
assert len(all_ids) == len(set(all_ids)), f"Duplicate Stock HTML5 IDs: {{all_ids}}"
svgs = re.findall(r"<svg\\b.*?</svg>", html_txt, flags=re.DOTALL)
assert len(svgs) == 7
for s_xml in svgs:
    ET.fromstring(s_xml)
    xr = QXmlStreamReader(s_xml)
    while not xr.atEnd():
        xr.readNext()
    assert not xr.hasError(), xr.errorString()
    assert QSvgRenderer(QByteArray(s_xml.encode("utf-8"))).isValid()
    local_ids = set(re.findall(r'(?<=\\s)id="([^"]+)"', s_xml))
    for ref_id in re.findall(r"url\\(#([^)\\"'\\s]+)\\)", s_xml):
        assert ref_id in local_ids, f"Unresolved url(#{{ref_id}}) in Stock inline SVG"

print("COLD_START_STOCK_CONCURRENCY_AND_IDS_OK")
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QGIS_PREFIX_PATH"] = "/usr"
    env["TMPDIR"] = str(cold_stock_dir)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", cold_script],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Cold-start Stock subprocess failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    assert "COLD_START_STOCK_CONCURRENCY_AND_IDS_OK" in proc.stdout
