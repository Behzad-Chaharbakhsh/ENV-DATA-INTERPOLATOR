# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dual-backend interactive Matplotlib + pure-Qt QSvgRenderer chart canvas widget."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Callable, Optional

from qgis.PyQt.QtCore import QByteArray, QRectF, QSize
from qgis.PyQt.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QMouseEvent,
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
    PEN_NONE,
    RENDER_ANTIALIASING,
    RENDER_SMOOTH_PIXMAP,
    RENDER_TEXT_ANTIALIASING,
)
from ...core.models import MergeResult, ValidationReport

MATPLOTLIB_AVAILABLE: bool = ChartEngine.is_matplotlib_available()
_TEMPORAL_KINDS: frozenset[str] = frozenset({"timeseries", "uncertainty_gaps", "kinematics"})


class _MplHiDpiPreviewWidget(QWidget):
    """Aspect-preserving HiDPI Matplotlib preview widget with live data-coordinate hover."""

    def __init__(
        self,
        on_hover: Callable[[float, float], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._on_hover = on_hover
        self._fig: object = None
        self._image: Optional[QImage] = None
        self._bg_hex: str = "#f8fafc"
        self._target_rect: QRectF = QRectF()
        self.setMouseTracking(True)
        self.setMinimumSize(QSize(320, 240))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_figure_image(self, fig: object, image: QImage, bg_hex: str) -> None:
        self._fig = fig
        self._image = image
        self._bg_hex = bg_hex
        self.update()

    def clear_figure(self) -> None:
        self._fig = None
        self._image = None
        self._target_rect = QRectF()
        self.update()

    def paintEvent(self, event: Optional[QPaintEvent]) -> None:  # noqa: N802
        _ = event
        painter = QPainter(self)
        painter.setRenderHint(RENDER_ANTIALIASING, True)
        painter.setRenderHint(RENDER_TEXT_ANTIALIASING, True)
        painter.setRenderHint(RENDER_SMOOTH_PIXMAP, True)

        bounds = QRectF(self.rect())
        painter.setPen(PEN_NONE)
        painter.fillRect(bounds, QBrush(QColor(self._bg_hex)))

        if self._image is not None and not self._image.isNull():
            avail = bounds.adjusted(3.0, 3.0, -3.0, -3.0)
            img_w = max(1.0, float(self._image.width()))
            img_h = max(1.0, float(self._image.height()))
            aspect = img_w / img_h
            if avail.width() / max(1.0, avail.height()) > aspect:
                draw_h = avail.height()
                draw_w = draw_h * aspect
            else:
                draw_w = avail.width()
                draw_h = draw_w / aspect
            self._target_rect = QRectF(
                avail.center().x() - draw_w / 2.0,
                avail.center().y() - draw_h / 2.0,
                draw_w,
                draw_h,
            )
            painter.drawImage(self._target_rect, self._image)
        painter.end()

    def mouseMoveEvent(self, event: Optional[QMouseEvent]) -> None:  # noqa: N802
        if (
            event is None
            or self._fig is None
            or self._image is None
            or self._image.isNull()
            or self._target_rect.width() <= 1.0
            or self._target_rect.height() <= 1.0
        ):
            return
        pos_fn = getattr(event, "position", None)
        if callable(pos_fn):
            pt = pos_fn()
            mx, my = float(pt.x()), float(pt.y())
        else:
            mx, my = float(event.x()), float(event.y())
        if not self._target_rect.contains(mx, my):
            return

        rel_x = (mx - self._target_rect.left()) / self._target_rect.width()
        rel_y = (my - self._target_rect.top()) / self._target_rect.height()
        fx = rel_x * float(self._image.width())
        fy = (1.0 - rel_y) * float(self._image.height())

        axes_list = getattr(self._fig, "axes", ())
        for ax in reversed(list(axes_list)):
            if not getattr(ax, "axison", False) or not ax.get_visible():
                continue
            bbox = getattr(ax, "bbox", None)
            if bbox is None or not bbox.contains(fx, fy):
                continue
            try:
                xdata, ydata = ax.transData.inverted().transform((fx, fy))
                self._on_hover(float(xdata), float(ydata))
            except (RuntimeError, TypeError, ValueError):
                pass
            return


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
            font.setPointSize(9)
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
        self.setMinimumHeight(290)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._last_result: Optional[MergeResult] = None
        self._last_kind: str = "timeseries"
        self._last_field: str = ""
        self._last_theme: str = "Scientific"
        self._last_cv_report: Optional[ValidationReport] = None
        self._last_watermark: str = ""
        self._last_include_logo: bool = True
        self._active_backend: str = "empty"

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(4, 4, 4, 4)
        outer_layout.setSpacing(3)

        self._stack_host = QWidget(self)
        self._stack = QStackedLayout(self._stack_host)
        self._stack.setContentsMargins(0, 0, 0, 0)

        self._mpl_preview = _MplHiDpiPreviewWidget(self._update_hover_coords, self._stack_host)
        self._svg_widget = SvgChartFallbackWidget(self._stack_host)

        self._stack.addWidget(self._mpl_preview)
        self._stack.addWidget(self._svg_widget)
        self._stack.setCurrentWidget(self._svg_widget)

        self.hover_label = QLabel("Ready — run Merge to inspect interactive diagnostics.", self)
        self.hover_label.setAlignment(ALIGN_LEFT | ALIGN_VCENTER)
        self.hover_label.setMinimumHeight(20)
        self.hover_label.setContentsMargins(2, 1, 2, 1)
        h_font = QFont(self.hover_label.font())
        h_font.setPointSizeF(7.8)
        self.hover_label.setFont(h_font)

        outer_layout.addWidget(self._stack_host, 1)
        outer_layout.addWidget(self.hover_label, 0)

    def _dispose_mpl_canvas(self) -> None:
        """Release active Matplotlib figure/image buffer."""
        self._mpl_preview.clear_figure()

    def _update_hover_coords(self, xf: float, yf: float) -> None:
        """Format live cursor coordinates into UTC/numeric readout on mouse hover."""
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
        """Render diagnostic chart via aspect-preserving HiDPI Matplotlib or pure-Qt SVG."""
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

        if MATPLOTLIB_AVAILABLE and ChartEngine.is_matplotlib_available():
            fig = ChartEngine.build_matplotlib_figure(
                result=result,
                kind=norm_kind,
                field_name=field_name,
                theme=theme_obj.name,
                cv_report=cv_report,
                figsize=(7.8, 4.65),
                dpi=144,
                watermark_text=watermark_text,
                include_logo=include_logo,
            )
            canvas_agg = getattr(fig, "canvas", None) if fig is not None else None
            if fig is not None and canvas_agg is not None and hasattr(canvas_agg, "draw"):
                canvas_agg.draw()
                cw, ch = canvas_agg.get_width_height()
                raw_rgba = bytes(canvas_agg.buffer_rgba())
                qimg = QImage(
                    raw_rgba, cw, ch, cw * 4, QImage.Format.Format_RGBA8888
                ).copy()
                self._mpl_preview.set_figure_image(fig, qimg, theme_obj.figure_bg)
                self._stack.setCurrentWidget(self._mpl_preview)
                self._active_backend = "matplotlib"
                self.hover_label.setText(
                    f"Interactive preview ({norm_kind} · {theme_obj.name}) — move cursor over chart."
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
        self.hover_label.setText(f"Vector preview ({norm_kind} · {theme_obj.name}).")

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
