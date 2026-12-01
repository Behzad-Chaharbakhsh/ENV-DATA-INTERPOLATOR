"""Headless GUI-backed QgisInterface harness + QEventLoop / QgsTask synchronization helpers."""

from __future__ import annotations

import time
from typing import Any, Optional

from e2e_tests.conftest import ensure_qgis_app

ensure_qgis_app()

from qgis.PyQt.QtCore import QEventLoop, QSize, Qt, QTimer  # noqa: E402
from qgis.PyQt.QtGui import QAction  # noqa: E402
from qgis.PyQt.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QDockWidget,
    QMainWindow,
    QMenu,
    QTabWidget,
    QToolBar,
    QWidget,
)
from qgis.core import QgsApplication, QgsMapLayer, QgsProject  # noqa: E402
from qgis.gui import (  # noqa: E402
    QgisInterface,
    QgsLayerTreeMapCanvasBridge,
    QgsLayerTreeView,
    QgsMapCanvas,
    QgsMessageBar,
)


class StubQgisInterface(QgisInterface):
    """Genuine QgisInterface subclass backed by offscreen QMainWindow and QgsMapCanvas."""

    def __init__(self) -> None:
        ensure_qgis_app()
        super().__init__()
        self._main_window: Optional[QMainWindow] = QMainWindow()
        self._main_window.resize(1280, 800)
        self._canvas: Optional[QgsMapCanvas] = QgsMapCanvas(self._main_window)
        self._canvas.resize(900, 700)
        self._main_window.setCentralWidget(self._canvas)
        self._message_bar: Optional[QgsMessageBar] = QgsMessageBar(self._main_window)
        self._layer_tree_view: Optional[QgsLayerTreeView] = QgsLayerTreeView(self._main_window)
        self._bridge: Optional[QgsLayerTreeMapCanvasBridge] = QgsLayerTreeMapCanvasBridge(
            QgsProject.instance().layerTreeRoot(), self._canvas, self._main_window
        )
        self._vector_menu: QMenu = self._main_window.menuBar().addMenu("&Vector")
        self._plugin_menu: QMenu = self._main_window.menuBar().addMenu("&Plugins")
        self._raster_menu: QMenu = self._main_window.menuBar().addMenu("&Raster")
        self._web_menu: QMenu = self._main_window.menuBar().addMenu("&Web")
        self._database_menu: QMenu = self._main_window.menuBar().addMenu("&Database")
        self._toolbar: QToolBar = self._main_window.addToolBar("Plugins")
        self._vector_toolbar: QToolBar = self._main_window.addToolBar("Vector")

        self.vector_menu_actions: list[tuple[str, QAction]] = []
        self.plugin_menu_actions: list[tuple[str, QAction]] = []
        self.toolbar_actions: list[QAction] = []
        self.dock_widgets: list[QDockWidget] = []
        self._active_layer: Optional[QgsMapLayer] = None
        self._torn_down: bool = False

    def mainWindow(self) -> QMainWindow:
        return self._main_window  # type: ignore[return-value]

    def mapCanvas(self) -> QgsMapCanvas:
        return self._canvas  # type: ignore[return-value]

    def mapCanvases(self) -> list[QgsMapCanvas]:
        return [self._canvas] if self._canvas is not None else []

    def messageBar(self) -> QgsMessageBar:
        return self._message_bar  # type: ignore[return-value]

    def layerTreeView(self) -> QgsLayerTreeView:
        return self._layer_tree_view  # type: ignore[return-value]

    def layerTreeCanvasBridge(self) -> QgsLayerTreeMapCanvasBridge:
        return self._bridge  # type: ignore[return-value]

    def vectorMenu(self) -> QMenu:
        return self._vector_menu

    def pluginMenu(self) -> QMenu:
        return self._plugin_menu

    def rasterMenu(self) -> QMenu:
        return self._raster_menu

    def webMenu(self) -> QMenu:
        return self._web_menu

    def databaseMenu(self) -> QMenu:
        return self._database_menu

    def pluginToolBar(self) -> QToolBar:
        return self._toolbar

    def vectorToolBar(self) -> QToolBar:
        return self._vector_toolbar

    def iconSize(self, dockedToolbar: bool = False) -> QSize:
        return QSize(24, 24)

    def activeLayer(self) -> Optional[QgsMapLayer]:
        return self._active_layer

    def setActiveLayer(self, layer: QgsMapLayer) -> bool:
        self._active_layer = layer
        return True

    def zoomToActiveLayer(self) -> None:
        if (
            self._canvas is not None
            and self._active_layer is not None
            and self._active_layer.isValid()
        ):
            self._canvas.setExtent(self._active_layer.extent())

    def addPluginToVectorMenu(self, name: str, action: QAction) -> None:
        self.vector_menu_actions.append((name, action))
        self._vector_menu.addAction(action)

    def removePluginVectorMenu(self, name: str, action: QAction) -> None:
        self.vector_menu_actions = [
            (n, a) for (n, a) in self.vector_menu_actions if not (n == name and a == action)
        ]
        self._vector_menu.removeAction(action)

    def addPluginToMenu(self, name: str, action: QAction) -> None:
        self.plugin_menu_actions.append((name, action))
        self._plugin_menu.addAction(action)

    def removePluginMenu(self, name: str, action: QAction) -> None:
        self.plugin_menu_actions = [
            (n, a) for (n, a) in self.plugin_menu_actions if not (n == name and a == action)
        ]
        self._plugin_menu.removeAction(action)

    def addToolBarIcon(self, action: QAction) -> int:
        if action not in self.toolbar_actions:
            self.toolbar_actions.append(action)
        self._toolbar.addAction(action)
        return len(self.toolbar_actions)

    def removeToolBarIcon(self, action: QAction) -> None:
        if action in self.toolbar_actions:
            self.toolbar_actions.remove(action)
        self._toolbar.removeAction(action)
        self._vector_toolbar.removeAction(action)

    def addVectorToolBarIcon(self, action: QAction) -> int:
        if action not in self.toolbar_actions:
            self.toolbar_actions.append(action)
        self._vector_toolbar.addAction(action)
        return len(self.toolbar_actions)

    def removeVectorToolBarIcon(self, action: QAction) -> None:
        self.removeToolBarIcon(action)

    def addToolBar(self, toolbar_or_name: Any) -> QToolBar:
        if isinstance(toolbar_or_name, QToolBar):
            self._main_window.addToolBar(toolbar_or_name)  # type: ignore[union-attr]
            return toolbar_or_name
        return self._main_window.addToolBar(str(toolbar_or_name))  # type: ignore[union-attr]

    def addDockWidget(self, area: Qt.DockWidgetArea, dockwidget: QDockWidget) -> None:
        if dockwidget not in self.dock_widgets:
            self.dock_widgets.append(dockwidget)
        if self._main_window is not None:
            self._main_window.addDockWidget(area, dockwidget)

    def addTabifiedDockWidget(
        self,
        area: Qt.DockWidgetArea,
        dockwidget: QDockWidget,
        tabifyWith: Any = None,
        raiseTab: bool = False,
    ) -> bool:
        self.addDockWidget(area, dockwidget)
        if raiseTab:
            dockwidget.raise_()
        return True

    def removeDockWidget(self, dockwidget: QDockWidget) -> None:
        if dockwidget in self.dock_widgets:
            self.dock_widgets.remove(dockwidget)
        if self._main_window is not None:
            self._main_window.removeDockWidget(dockwidget)

    def registerMainWindowAction(self, action: QAction, defaultShortcut: str) -> bool:
        if self._main_window is not None:
            self._main_window.addAction(action)
        return True

    def unregisterMainWindowAction(self, action: QAction) -> bool:
        if self._main_window is not None:
            self._main_window.removeAction(action)
        return True

    def teardown(self) -> None:
        if self._torn_down:
            return
        self._torn_down = True
        QgsApplication.taskManager().cancelAll()
        if self._canvas is not None and self._canvas.mapTool() is not None:
            self._canvas.unsetMapTool(self._canvas.mapTool())
        for dock in list(self.dock_widgets):
            if self._main_window is not None:
                self._main_window.removeDockWidget(dock)
            dock.close()
            dock.deleteLater()
        self.dock_widgets.clear()
        if self._main_window is not None:
            self._main_window.close()
        self._bridge = None
        self._layer_tree_view = None
        self._message_bar = None
        self._canvas = None
        self._main_window = None


HeadlessQgisInterface = StubQgisInterface


def spin_event_loop_ms(duration_ms: int = 200) -> None:
    """Run a clean nested QEventLoop for duration_ms (zero QApplication.processEvents)."""
    loop = QEventLoop()
    QTimer.singleShot(int(duration_ms), loop.quit)
    loop.exec()


def wait_for_qgis_tasks(timeout_ms: int = 15000) -> bool:
    """Wait until QgsApplication.taskManager().countActiveTasks() == 0 via QEventLoop."""
    tm = QgsApplication.taskManager()
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    while tm.countActiveTasks() > 0 and time.monotonic() < deadline:
        spin_event_loop_ms(50)
    spin_event_loop_ms(60)
    return tm.countActiveTasks() == 0


def find_primary_tab_widget(root_widget: QWidget) -> Optional[QTabWidget]:
    """Locate the main 6-tab QTabWidget inside EnvDataInterpolatorDock."""
    tabs = root_widget.findChildren(QTabWidget)
    if not tabs:
        return None
    tabs.sort(key=lambda t: t.count(), reverse=True)
    return tabs[0]


def find_button_by_keywords(root_widget: QWidget, *keywords: str) -> Optional[QAbstractButton]:
    """Locate a QPushButton/QToolButton whose label matches any/all case-insensitive keywords."""
    buttons = root_widget.findChildren(QAbstractButton)
    for btn in buttons:
        txt = btn.text().replace("&", "").strip().lower()
        if all(k.lower() in txt for k in keywords):
            return btn
    for btn in buttons:
        tip = (btn.toolTip() or "").lower()
        obj = (btn.objectName() or "").lower()
        combined = f"{tip} {obj}"
        if all(k.lower() in combined for k in keywords):
            return btn
    return None
