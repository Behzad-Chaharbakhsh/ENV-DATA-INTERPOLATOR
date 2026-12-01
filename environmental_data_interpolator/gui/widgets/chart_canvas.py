# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dual-backend interactive Matplotlib + pure-Qt QSvgRenderer chart canvas widget."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import math
from typing import Optional

from qgis.core import Qgis, QgsMessageLog
from qgis.PyQt.QtCore import QByteArray, QRectF, QSize
from qgis.PyQt.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from qgis.PyQt.QtSvg import QSvgRenderer
from qgis.PyQt.QtWidgets import (
    QFrame,
    QLabel,
    QSizePolicy,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from ...analytics.charts import CHART_KINDS, ChartEngine
from ...analytics.themes import get_chart_theme
from ...cartography.compat import (
    ALIGN_CENTER,
    ALIGN_LEFT,
    ALIGN_VCENTER,
    FONT_DEMIBOLD,
    IMAGE_ARGB32_PREMULTIPLIED,
    LOG_TAG,
    PEN_NONE,
    RENDER_ANTIALIASING,
    RENDER_TEXT_ANTIALIASING,
)
from ...core.models import MergeResult, ValidationReport

MATPLOTLIB_AVAILABLE: bool = ChartEngine.is_matplotlib_available()
_TEMPORAL_KINDS: frozenset[str] = frozenset({"timeseries", "uncertainty_gaps", "kinematics"})


def _load_mpl_canvas_class() -> Optional[type]:
    """Dynamically resolve FigureCanvasQTAgg when Matplotlib Qt backend is available."""
    if not MATPLOTLIB_AVAILABLE or not ChartEngine.is_matplotlib_available():
        return None
    try:
        mod = importlib.import_module("matplotlib.backends.backend_qtagg")
    except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
        QgsMessageLog.logMessage(
            f"Matplotlib QtAgg backend unavailable; using vector SVG canvas: {exc}",
            LOG_TAG,
            Qgis.MessageLevel.Info,
        )
        return None
    canvas_cls = getattr(mod, "FigureCanvasQTAgg", None)
    return canvas_cls if isinstance(canvas_cls, type) else None


class SvgChartFallbackWidget(QWidget):
    """Crisp vector QSvgRenderer chart preview widget requiring zero external packages."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._svg_markup: str = ""
        self._renderer: Optional[QSvgRenderer] = None
        self._bg_hex: str = "#f8fafc"
        self._text_hex: str = "#475569"
        self._border_hex: str = "#cbd5e1"
        self._empty_message: str = "Run Merge to preview diagnostic charts."
        self.setMinimumSize(QSize(320, 240))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_theme_colors(self, bg_hex: str, text_hex: str, border_hex: str) -> None:
        """Apply active ChartTheme background/text colors for empty-state and framing."""
        self._bg_hex = bg_hex
        self._text_hex = text_hex
        self._border_hex = border_hex
        self.update()

    def set_svg_content(self, svg_markup: str) -> bool:
        """Load inline SVG markup into QSvgRenderer and schedule repaint."""
        self._svg_markup = svg_markup or ""
        if not self._svg_markup.strip():
            self._renderer = None
            self.update()
            return False
        raw = QByteArray(self._svg_markup.encode("utf-8"))
        renderer = QSvgRenderer(raw)
        if not renderer.isValid():
            self._renderer = None
            self.update()
            return False
        self._renderer = renderer
        self.update()
        return True

    def clear_svg(self, message: str = "Run Merge to preview diagnostic charts.") -> None:
        """Reset widget to clean themed empty-state notice."""
        self._svg_markup = ""
        self._renderer = None
        self._empty_message = message
        self.update()

    def has_valid_svg(self) -> bool:
        """Return True iff a valid SVG chart document is currently loaded."""
        return self._renderer is not None and self._renderer.isValid()

    def svg_markup(self) -> str:
        """Return current SVG document string."""
        return self._svg_markup

    def paintEvent(self, event: Optional[QPaintEvent]) -> None:  # noqa: N802
        """Paint themed background and aspect-ratio-preserving vector SVG chart."""
        _ = event
        painter = QPainter(self)
        painter.setRenderHint(RENDER_ANTIALIASING, True)
        painter.setRenderHint(RENDER_TEXT_ANTIALIASING, True)

        bounds = QRectF(self.rect())
        painter.setPen(PEN_NONE)
        painter.fillRect(bounds, QBrush(QColor(self._bg_hex)))

        if self._renderer is not None and self._renderer.isValid():
            avail = bounds.adjusted(4.0, 4.0, -4.0, -4.0)
            aspect = 1380.0 / 792.0
            if avail.width() / max(1.0, avail.height()) > aspect:
                draw_h = avail.height()
                draw_w = draw_h * aspect
            else:
                draw_w = avail.width()
                draw_h = draw_w / aspect
            target_rect = QRectF(
                avail.center().x() - draw_w / 2.0,
                avail.center().y() - draw_h / 2.0,
                draw_w,
                draw_h,
            )
            self._renderer.render(painter, target_rect)
        else:
            card = bounds.adjusted(18.0, 18.0, -18.0, -18.0)
            painter.setPen(QPen(QColor(self._border_hex), 1.0))
            painter.drawRoundedRect(card, 10.0, 10.0)
            font = QFont(self.font())
            font.setPointSize(10)
            font.setWeight(FONT_DEMIBOLD)
            painter.setFont(font)
            painter.setPen(QColor(self._text_hex))
            painter.drawText(card, int(ALIGN_CENTER), self._empty_message)

        painter.end()


class ChartCanvasWidget(QFrame):
    """Dual-backend interactive scientific chart canvas for the Charts dock tab."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("ediChartCanvasWidget")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumHeight(310)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._last_result: Optional[MergeResult] = None
        self._last_kind: str = "timeseries"
        self._last_field: str = ""
        self._last_theme: str = "Scientific"
        self._last_cv_report: Optional[ValidationReport] = None
        self._last_watermark: str = ""
        self._last_include_logo: bool = True
        self._active_backend: str = "empty"
        self._mpl_canvas_widget: Optional[QWidget] = None
        self._mpl_cid: Optional[int] = None

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(4, 4, 4, 4)
        outer_layout.setSpacing(3)

        self._stack_host = QWidget(self)
        self._stack = QStackedLayout(self._stack_host)
        self._stack.setContentsMargins(0, 0, 0, 0)

        self._mpl_host = QWidget(self._stack_host)
        self._mpl_host_layout = QVBoxLayout(self._mpl_host)
        self._mpl_host_layout.setContentsMargins(0, 0, 0, 0)

        self._svg_widget = SvgChartFallbackWidget(self._stack_host)

        self._stack.addWidget(self._mpl_host)
        self._stack.addWidget(self._svg_widget)
        self._stack.setCurrentWidget(self._svg_widget)

        self.hover_label = QLabel("Ready — run Merge to inspect interactive diagnostics.", self)
        self.hover_label.setAlignment(ALIGN_LEFT | ALIGN_VCENTER)
        self.hover_label.setMinimumHeight(18)

        outer_layout.addWidget(self._stack_host, 1)
        outer_layout.addWidget(self.hover_label, 0)

    def _dispose_mpl_canvas(self) -> None:
        """Detach and schedule cleanup of any existing FigureCanvasQTAgg widget."""
        if self._mpl_canvas_widget is not None:
            canvas_obj = self._mpl_canvas_widget
            if self._mpl_cid is not None and hasattr(canvas_obj, "mpl_disconnect"):
                try:
                    canvas_obj.mpl_disconnect(self._mpl_cid)  # type: ignore[attr-defined]
                except (RuntimeError, TypeError, ValueError) as exc:
                    QgsMessageLog.logMessage(
                        f"Canvas disconnect note: {exc}",
                        LOG_TAG,
                        Qgis.MessageLevel.Info,
                    )
            self._mpl_host_layout.removeWidget(canvas_obj)
            canvas_obj.setParent(None)
            canvas_obj.deleteLater()
            self._mpl_canvas_widget = None
            self._mpl_cid = None

    def _on_mpl_hover(self, event: object) -> None:
        """Format live cursor coordinates into UTC/numeric readout on motion_notify_event."""
        xdata = getattr(event, "xdata", None)
        ydata = getattr(event, "ydata", None)
        inaxes = getattr(event, "inaxes", None)
        if inaxes is None or xdata is None or ydata is None:
            return
        try:
            xf = float(xdata)
            yf = float(ydata)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(xf) and math.isfinite(yf)):
            return
        if self._last_kind in _TEMPORAL_KINDS and xf > 9.0e8:
            try:
                x_str = datetime.fromtimestamp(xf, tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                )
            except (OSError, OverflowError, ValueError):
                x_str = f"{xf:.3g}"
        else:
            x_str = f"{xf:.4g}"
        self.hover_label.setText(f"Cursor: {x_str}  |  Value: {yf:.4g}")

    def render_chart(
        self,
        result: Optional[MergeResult],
        kind: str = "timeseries",
        field_name: str = "",
        theme: str = "Scientific",
        cv_report: Optional[ValidationReport] = None,
        watermark_text: str = "",
        include_logo: bool = True,
    ) -> None:
        """Render diagnostic chart via interactive FigureCanvasQTAgg or pure-Qt QSvgRenderer."""
        norm_kind = kind if kind in CHART_KINDS else "timeseries"
        theme_obj = get_chart_theme(theme)
        self._svg_widget.set_theme_colors(
            theme_obj.figure_bg, theme_obj.muted_text_color, theme_obj.grid_color
        )

        self._last_result = result
        self._last_kind = norm_kind
        self._last_field = field_name
        self._last_theme = theme_obj.name
        self._last_cv_report = cv_report
        self._last_watermark = watermark_text
        self._last_include_logo = bool(include_logo)

        if result is None or not result.records:
            self.clear_chart()
            return

        canvas_cls = _load_mpl_canvas_class()
        if canvas_cls is not None:
            fig = ChartEngine.build_matplotlib_figure(
                result=result,
                kind=norm_kind,
                field_name=field_name,
                theme=theme_obj.name,
                cv_report=cv_report,
                figsize=(9.6, 5.5),
                dpi=108,
                watermark_text=watermark_text,
                include_logo=include_logo,
            )
            if fig is not None:
                self._dispose_mpl_canvas()
                canvas_widget = canvas_cls(fig)
                canvas_widget.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
                )
                self._mpl_host_layout.addWidget(canvas_widget)
                if hasattr(canvas_widget, "mpl_connect"):
                    self._mpl_cid = canvas_widget.mpl_connect(
                        "motion_notify_event", self._on_mpl_hover
                    )
                if hasattr(canvas_widget, "draw_idle"):
                    canvas_widget.draw_idle()
                self._mpl_canvas_widget = canvas_widget
                self._stack.setCurrentWidget(self._mpl_host)
                self._active_backend = "matplotlib"
                self.hover_label.setText(
                    f"Interactive preview ({norm_kind}, {theme_obj.name}) — move cursor to inspect."
                )
                return

        self._dispose_mpl_canvas()
        svg_str = ChartEngine.render_chart_svg_string(
            result=result,
            kind=norm_kind,
            field_name=field_name,
            theme=theme_obj.name,
            cv_report=cv_report,
            watermark_text=watermark_text,
            include_logo=include_logo,
        )
        self._svg_widget.set_svg_content(svg_str)
        self._stack.setCurrentWidget(self._svg_widget)
        self._active_backend = "svg_qpainter"
        self.hover_label.setText(f"Vector preview ({norm_kind}, {theme_obj.name}).")

    def clear_chart(self) -> None:
        """Reset preview canvas to empty state and release active Matplotlib figure."""
        self._dispose_mpl_canvas()
        self._last_result = None
        self._svg_widget.clear_svg("Run Merge to preview diagnostic charts.")
        self._stack.setCurrentWidget(self._svg_widget)
        self._active_backend = "empty"
        self.hover_label.setText("Ready — run Merge to inspect interactive diagnostics.")

    def has_data(self) -> bool:
        """Return True iff a MergeResult with records is currently rendered."""
        return self._last_result is not None and bool(self._last_result.records)

    def backend_mode(self) -> str:
        """Return active rendering mode ('matplotlib', 'svg_qpainter', or 'empty')."""
        return self._active_backend

    def svg_markup(self) -> str:
        """Return vector SVG string for current chart state (rendering on demand if needed)."""
        if self._svg_widget.has_valid_svg():
            return self._svg_widget.svg_markup()
        if self._last_result is None:
            return ""
        return ChartEngine.render_chart_svg_string(
            result=self._last_result,
            kind=self._last_kind,
            field_name=self._last_field,
            theme=self._last_theme,
            cv_report=self._last_cv_report,
            watermark_text=self._last_watermark,
            include_logo=self._last_include_logo,
        )

    def render_qimage(self, width: int = 1380, height: int = 792, dpi: int = 144) -> QImage:
        """Render current chart into a crisp QImage regardless of Matplotlib availability."""
        if self._last_result is not None and self._last_result.records:
            use_mpl = MATPLOTLIB_AVAILABLE and ChartEngine.is_matplotlib_available()
            if use_mpl:
                return ChartEngine.render_qimage(
                    result=self._last_result,
                    kind=self._last_kind,
                    field_name=self._last_field,
                    theme=self._last_theme,
                    cv_report=self._last_cv_report,
                    width=width,
                    height=height,
                    dpi=dpi,
                    watermark_text=self._last_watermark,
                    include_logo=self._last_include_logo,
                )
            svg_txt = self._svg_widget.svg_markup() or ChartEngine.render_chart_svg_string(
                result=self._last_result,
                kind=self._last_kind,
                field_name=self._last_field,
                theme=self._last_theme,
                cv_report=self._last_cv_report,
                watermark_text=self._last_watermark,
                include_logo=self._last_include_logo,
            )
            img = QImage(max(64, int(width)), max(64, int(height)), IMAGE_ARGB32_PREMULTIPLIED)
            theme_obj = get_chart_theme(self._last_theme)
            img.fill(QColor(theme_obj.figure_bg))
            renderer = QSvgRenderer(QByteArray(svg_txt.encode("utf-8")))
            if renderer.isValid():
                painter = QPainter(img)
                painter.setRenderHint(RENDER_ANTIALIASING, True)
                renderer.render(painter, QRectF(0.0, 0.0, float(img.width()), float(img.height())))
                painter.end()
            return img
        return self.grab().toImage()

    def render_export_pixmap(self, width: int = 1560, height: int = 860) -> QPixmap:
        """Render current chart state to a QPixmap suitable for preview or export."""
        return QPixmap.fromImage(self.render_qimage(width=width, height=height, dpi=144))


SimpleLineChartWidget = ChartCanvasWidget

__all__ = [
    "ChartCanvasWidget",
    "MATPLOTLIB_AVAILABLE",
    "SimpleLineChartWidget",
    "SvgChartFallbackWidget",
]
