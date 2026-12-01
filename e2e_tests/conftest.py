"""Session PyQGIS bootstrap, per-test isolation, sample SHA-256 guard, and lazy public API resolvers."""

from __future__ import annotations

import atexit
import gc
import hashlib
import importlib
import inspect
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import pytest

# ---------------------------------------------------------------------------
# Pre-import scratch environment setup (never touch /tmp or ~/.config)
# ---------------------------------------------------------------------------
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_BASE = Path(tempfile.gettempdir()) / "edi_e2e_scratch"
XDG_RUNTIME = Path(tempfile.gettempdir()) / "edi_qgis_xdg"

E2E_TMP = SCRATCH_BASE / "e2e_tmp"
E2E_QGIS_PROFILE = SCRATCH_BASE / "e2e_qgis_profile"
E2E_XDG_CONFIG = SCRATCH_BASE / "e2e_xdg_config"
E2E_XDG_CACHE = SCRATCH_BASE / "e2e_xdg_cache"
E2E_MPL_CONFIG = SCRATCH_BASE / "e2e_mpl_config"
E2E_QSETTINGS_BOOT = SCRATCH_BASE / "e2e_qsettings_boot"

for _d in (
    SCRATCH_BASE,
    E2E_TMP,
    E2E_QGIS_PROFILE,
    E2E_XDG_CONFIG,
    E2E_XDG_CACHE,
    E2E_MPL_CONFIG,
    E2E_QSETTINGS_BOOT,
):
    _d.mkdir(parents=True, exist_ok=True)

XDG_RUNTIME.mkdir(parents=True, exist_ok=True)
os.chmod(XDG_RUNTIME, 0o700)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QGIS_PREFIX_PATH", "/usr")
os.environ["XDG_RUNTIME_DIR"] = str(XDG_RUNTIME)
os.environ["TMPDIR"] = str(E2E_TMP)
os.environ["TMP"] = str(E2E_TMP)
os.environ["TEMP"] = str(E2E_TMP)
os.environ["QGIS_CUSTOM_CONFIG_PATH"] = str(E2E_QGIS_PROFILE)
os.environ["XDG_CONFIG_HOME"] = str(E2E_XDG_CONFIG)
os.environ["XDG_CACHE_HOME"] = str(E2E_XDG_CACHE)
os.environ["MPLCONFIGDIR"] = str(E2E_MPL_CONFIG)
tempfile.tempdir = None

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.append(str(WORKSPACE_ROOT))

# ---------------------------------------------------------------------------
# Read-only Turin sample SHA-256 baseline manifest
# ---------------------------------------------------------------------------
SAMPLE_MANIFEST: dict[str, tuple[int, str]] = {
    "user_measures_20260219_20260226_1.csv": (
        474526,
        "c41d536342b268d82c46c34285d1c116c526cdf2ffa562206230ffc8043987eb",
    ),
    "user_positions_20260219_20260226_1.csv": (
        86295,
        "f9900c7b8d665be8a9a94c488b4ea8efcf88dca633e6ddc28608da3680cff580",
    ),
    "user_positions.kml": (
        138019,
        "f34611f58ce4cc95f802edfd872f40b6684a773af943e0170e48168970169c32",
    ),
}

# ---------------------------------------------------------------------------
# Lazy process-wide QgsApplication lifecycle (collection-safe & zero-SIGSEGV)
# ---------------------------------------------------------------------------
_QGS_APP: Any = None
_QGS_OWNED: bool = False
_QGS_EXITED: bool = False
_ACTIVE_IFACES: list[Any] = []
_ACTIVE_PROCESSING_REGISTRY: Any = None
_ACTIVE_PROVIDER: Any = None


def register_active_iface(iface: Any) -> None:
    """Register a StubQgisInterface instance so teardown cleans C++ widgets before exitQgis()."""
    if iface not in _ACTIVE_IFACES:
        _ACTIVE_IFACES.append(iface)


def _cleanup_active_ifaces() -> None:
    while _ACTIVE_IFACES:
        iface = _ACTIVE_IFACES.pop()
        try:
            iface.teardown()
        except Exception:
            pass


def ensure_qgis_app() -> Any:
    """Lazily initialize offscreen GUI-enabled QgsApplication + Processing once per process."""
    global _QGS_APP, _QGS_OWNED
    if _QGS_APP is not None:
        return _QGS_APP

    from qgis.PyQt.QtCore import QSettings
    from qgis.core import QgsApplication

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(E2E_QSETTINGS_BOOT)
    )
    QSettings.setPath(
        QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(E2E_QSETTINGS_BOOT)
    )

    existing = QgsApplication.instance()
    if existing is not None:
        _QGS_APP = existing
        _QGS_OWNED = False
    else:
        app = QgsApplication([], True, str(E2E_QGIS_PROFILE))
        app.setPrefixPath("/usr", True)
        app.initQgis()
        _QGS_APP = app
        _QGS_OWNED = True

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(E2E_QSETTINGS_BOOT)
    )

    from processing.core.Processing import Processing

    Processing.initialize()
    return _QGS_APP


def _unregister_plugin_provider() -> None:
    global _ACTIVE_PROCESSING_REGISTRY, _ACTIVE_PROVIDER
    if _QGS_APP is None:
        _ACTIVE_PROVIDER = None
        _ACTIVE_PROCESSING_REGISTRY = None
        return
    from qgis.PyQt import sip
    from qgis.core import QgsApplication

    _ACTIVE_PROCESSING_REGISTRY = reg = QgsApplication.processingRegistry()
    reg.removeProvider("env_data_interpolator")
    if (
        _ACTIVE_PROVIDER is not None
        and not sip.isdeleted(_ACTIVE_PROVIDER)
        and _ACTIVE_PROVIDER in reg.providers()
    ):
        reg.removeProvider(_ACTIVE_PROVIDER)
    _ACTIVE_PROVIDER = None


def _shutdown_qgis_app() -> None:
    global _QGS_APP, _QGS_EXITED
    if _QGS_EXITED or _QGS_APP is None:
        return
    _QGS_EXITED = True
    try:
        from qgis.core import QgsApplication, QgsProject

        _cleanup_active_ifaces()
        QgsApplication.taskManager().cancelAll()
        _unregister_plugin_provider()
        QgsProject.instance().clear()
        gc.collect()
        if _QGS_OWNED:
            _QGS_APP.exitQgis()
    except Exception:
        pass
    finally:
        _QGS_APP = None


atexit.register(_shutdown_qgis_app)


# ---------------------------------------------------------------------------
# Lazy Public API & CLI Script Resolvers (NEVER skip — fail with AssertionError)
# ---------------------------------------------------------------------------
def load_public_api(module_relpath: str, *symbol_names: str) -> Any:
    """Lazily import symbols from environmental_data_interpolator[.<module_relpath>].

    Never calls pytest.skip or pytest.importorskip! Missing modules/symbols raise
    AssertionError so unimplemented milestones fail cleanly per test.
    """
    full_mod = (
        "environmental_data_interpolator"
        if not module_relpath
        else f"environmental_data_interpolator.{module_relpath}"
    )
    try:
        mod = importlib.import_module(full_mod)
    except Exception as exc:
        raise AssertionError(
            f"Public module '{full_mod}' could not be imported: {type(exc).__name__}: {exc}"
        ) from exc
    if not symbol_names:
        return mod
    resolved = []
    for sym in symbol_names:
        if not hasattr(mod, sym):
            raise AssertionError(f"Missing public symbol '{sym}' in '{full_mod}'")
        resolved.append(getattr(mod, sym))
    return resolved[0] if len(resolved) == 1 else tuple(resolved)


def _try_symbol(module_relpaths: Sequence[str], symbol_name: str) -> Any:
    last_err: Optional[Exception] = None
    for rel in module_relpaths:
        full_mod = (
            "environmental_data_interpolator"
            if not rel
            else f"environmental_data_interpolator.{rel}"
        )
        try:
            mod = importlib.import_module(full_mod)
            if hasattr(mod, symbol_name):
                return getattr(mod, symbol_name)
        except Exception as exc:
            last_err = exc
    detail = f" (last import error: {type(last_err).__name__}: {last_err})" if last_err else ""
    raise AssertionError(
        f"Public symbol '{symbol_name}' not found in modules {list(module_relpaths)}{detail}"
    )


def _try_symbol_or_class_member(
    module_relpaths: Sequence[str], class_name: str, member_name: str
) -> Any:
    try:
        return _try_symbol(module_relpaths, member_name)
    except AssertionError:
        pass
    cls = _try_symbol(module_relpaths, class_name)
    if hasattr(cls, member_name):
        raw_attr = inspect.getattr_static(cls, member_name)
        if isinstance(raw_attr, (staticmethod, classmethod)) or not callable(
            getattr(cls, member_name)
        ):
            return getattr(cls, member_name)
        return getattr(cls(), member_name)
    inst = cls()
    if hasattr(inst, member_name):
        return getattr(inst, member_name)
    raise AssertionError(
        f"Public member '{member_name}' not found at module level {list(module_relpaths)} "
        f"or on class '{class_name}'."
    )


def resolve_cli_script(script_relpath: str) -> Path:
    """Resolve a public CLI script under scripts/."""
    path = WORKSPACE_ROOT / script_relpath
    assert path.is_file(), f"Required CLI script missing: {path}"
    return path


def resolve_plugin_dir() -> Path:
    """Dynamically resolve the environmental_data_interpolator package directory at runtime."""
    pkg = load_public_api("")
    init_file = inspect.getfile(pkg)
    assert init_file is not None, "environmental_data_interpolator.__file__ is None"
    return Path(init_file).resolve().parent


def resolve_core_io() -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    """Resolve (load_measures_csv, load_positions_file, write_merged_csv, write_merged_geojson)."""
    candidates = ("core.io_handlers", "core")
    return (
        _try_symbol(candidates, "load_measures_csv"),
        _try_symbol(candidates, "load_positions_file"),
        _try_symbol(candidates, "write_merged_csv"),
        _try_symbol(candidates, "write_merged_geojson"),
    )


def resolve_engine_options_cls() -> Any:
    return _try_symbol(("core.models", "core"), "EngineOptions")


def invoke_merge(
    measures: Any,
    positions: Any,
    measure_fields: Sequence[str],
    options: Any = None,
    road_layer: Any = None,
    feedback: Any = None,
    progress_callback: Any = None,
) -> Any:
    """Invoke MergeEngine.merge(...) regardless of instance/classmethod/staticmethod binding."""
    ensure_qgis_app()
    if options is None:
        options = resolve_engine_options_cls()()
    merge_fn = _try_symbol_or_class_member(("core.merge_engine", "core"), "MergeEngine", "merge")
    kwargs: dict[str, Any] = {
        "options": options,
        "road_layer": road_layer,
    }
    sig = inspect.signature(merge_fn)
    if "feedback" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        if feedback is not None:
            kwargs["feedback"] = feedback
    if "progress_callback" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        if progress_callback is not None:
            kwargs["progress_callback"] = progress_callback
    return merge_fn(measures, positions, measure_fields, **kwargs)


def invoke_cross_validator(
    positions: Any,
    options: Any = None,
    road_layer: Any = None,
    methods: Any = None,
    holdout_modes: Any = None,
    feedback: Any = None,
) -> Any:
    """Invoke CrossValidator.evaluate(...) regardless of instance/classmethod/staticmethod binding."""
    ensure_qgis_app()
    if options is None:
        options = resolve_engine_options_cls()()
    eval_fn = _try_symbol_or_class_member(("core.validation", "core"), "CrossValidator", "evaluate")
    kwargs: dict[str, Any] = {"options": options}
    if road_layer is not None:
        kwargs["road_layer"] = road_layer
    if methods is not None:
        kwargs["methods"] = methods
    if holdout_modes is not None:
        kwargs["holdout_modes"] = holdout_modes
    if feedback is not None:
        kwargs["feedback"] = feedback
    return eval_fn(positions, **kwargs)


def resolve_cartography_api() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Resolve (build_trajectory_layers, apply_publication_symbology)."""
    ensure_qgis_app()
    build_fn = _try_symbol(("cartography.layers", "cartography"), "build_trajectory_layers")
    sym_fn = _try_symbol(
        ("cartography.symbology", "cartography.layers", "cartography"),
        "apply_publication_symbology",
    )
    return build_fn, sym_fn


def resolve_basemap_api() -> tuple[list[str], Callable[..., Any], Callable[..., Any]]:
    """Resolve (BASEMAP_PRESETS, add_or_activate_basemap, get_basemap_attribution)."""
    ensure_qgis_app()
    candidates = ("cartography.basemaps", "cartography")
    presets = _try_symbol_or_class_member(candidates, "BasemapManager", "BASEMAP_PRESETS")
    add_fn = _try_symbol_or_class_member(candidates, "BasemapManager", "add_or_activate_basemap")
    attr_fn = _try_symbol_or_class_member(candidates, "BasemapManager", "get_basemap_attribution")
    return list(presets), add_fn, attr_fn


def find_basemap_preset(presets: Sequence[str], *keywords: str) -> str:
    """Match a preset label in BASEMAP_PRESETS by exact match or case-insensitive keywords."""
    for kw in keywords:
        for p in presets:
            if p == kw:
                return p
    for p in presets:
        low = p.lower()
        if all(kw.lower() in low for kw in keywords):
            return p
    raise AssertionError(f"No basemap preset matching {keywords} found in {list(presets)}")


def resolve_print_layout_api() -> Callable[..., Any]:
    """Resolve export_publication_map from cartography.print_layout or PrintLayoutComposer."""
    ensure_qgis_app()
    return _try_symbol_or_class_member(
        ("cartography.print_layout", "cartography"),
        "PrintLayoutComposer",
        "export_publication_map",
    )


def resolve_charts_api() -> tuple[list[str], list[str], Callable[..., Any], Callable[..., Any]]:
    """Resolve (CHART_KINDS, CHART_THEMES, export_chart, export_all_charts_zip)."""
    ensure_qgis_app()
    candidates = ("analytics.charts", "analytics")
    kinds = _try_symbol_or_class_member(candidates, "ChartEngine", "CHART_KINDS")
    themes = _try_symbol_or_class_member(candidates, "ChartEngine", "CHART_THEMES")
    export_fn = _try_symbol_or_class_member(candidates, "ChartEngine", "export_chart")
    zip_fn = _try_symbol_or_class_member(candidates, "ChartEngine", "export_all_charts_zip")
    return list(kinds), list(themes), export_fn, zip_fn


def resolve_html_report_api() -> Callable[..., Any]:
    """Resolve generate_html_report from analytics.html_report or analytics."""
    ensure_qgis_app()
    return _try_symbol(("analytics.html_report", "analytics"), "generate_html_report")


def ensure_processing_provider_registered() -> Any:
    """Ensure EnvDataInterpolatorProvider ('env_data_interpolator') is registered on QGIS Processing."""
    global _ACTIVE_PROCESSING_REGISTRY, _ACTIVE_PROVIDER
    ensure_qgis_app()
    from qgis.core import QgsApplication

    _ACTIVE_PROCESSING_REGISTRY = reg = QgsApplication.processingRegistry()
    existing = reg.providerById("env_data_interpolator")
    if existing is not None:
        if existing.id() == "env_data_interpolator" and len(existing.algorithms()) > 0:
            _ACTIVE_PROVIDER = existing
            return existing
        reg.removeProvider("env_data_interpolator")
    provider_cls = _try_symbol(
        ("processing.provider", "processing"), "EnvDataInterpolatorProvider"
    )
    provider = provider_cls()
    _ACTIVE_PROVIDER = provider
    added = reg.addProvider(provider)
    assert added, (
        "QgsApplication.processingRegistry().addProvider(EnvDataInterpolatorProvider()) returned False"
    )
    return provider


def adapt_processing_params(alg_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """Adapt string/list enum parameters cleanly if an algorithm uses QgsProcessingParameterEnum."""
    ensure_qgis_app()
    from qgis.core import QgsApplication, QgsProcessingParameterEnum

    reg = QgsApplication.processingRegistry()
    alg = reg.algorithmById(alg_id)
    if alg is None:
        return dict(params)

    adapted: dict[str, Any] = {}
    for key, val in params.items():
        pdef = alg.parameterDefinition(key)
        if isinstance(pdef, QgsProcessingParameterEnum):
            opts = list(pdef.options())

            def _map_one(item: Any) -> Any:
                if isinstance(item, int):
                    return item
                s = str(item).strip()
                for idx, opt in enumerate(opts):
                    if opt == s or opt.lower() == s.lower():
                        return idx
                for idx, opt in enumerate(opts):
                    if s.lower() in opt.lower() or opt.lower() in s.lower():
                        return idx
                return item

            if pdef.allowMultiple() and isinstance(val, (list, tuple)):
                adapted[key] = [_map_one(v) for v in val]
            elif not pdef.allowMultiple() and isinstance(val, str):
                adapted[key] = _map_one(val)
            else:
                adapted[key] = val
        else:
            if isinstance(val, (list, tuple)):
                # QgsProcessingParameterString multi-item fallback
                adapted[key] = ",".join(str(x) for x in val)
            else:
                adapted[key] = val
    return adapted


# ---------------------------------------------------------------------------
# Sample Data Cryptographic Integrity Helper
# ---------------------------------------------------------------------------
def _verify_sample_directory(sample_dir: Path) -> None:
    assert sample_dir.is_dir(), f"Sample directory missing: {sample_dir}"
    for fname, (exp_bytes, exp_sha256) in SAMPLE_MANIFEST.items():
        fpath = sample_dir / fname
        assert fpath.is_file(), f"Sample file missing: {fpath}"
        raw = fpath.read_bytes()
        assert len(raw) == exp_bytes, (
            f"Sample size mismatch for {fpath}: got {len(raw)}, expected {exp_bytes}"
        )
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == exp_sha256, (
            f"Sample SHA-256 mismatch for {fpath}: got {digest}, expected {exp_sha256}"
        )


# ---------------------------------------------------------------------------
# Pytest Fixtures (never executed during --collect-only)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session", autouse=False)
def qgis_app():
    """Session-scoped headless GUI-enabled QgsApplication + Processing fixture."""
    app = ensure_qgis_app()
    yield app
    _shutdown_qgis_app()


@pytest.fixture(scope="function", autouse=True)
def _e2e_per_test_isolation(qgis_app, tmp_path: Path):
    """Per-test QgsProject, QSettings, TaskManager, and /tmp non-pollution guard."""
    from qgis.PyQt.QtCore import QSettings
    from qgis.core import QgsApplication, QgsProject, QgsSettings

    sys_tmp = Path("/tmp")  # noqa: S108 - read-only directory listing to assert zero /tmp writes
    before_tmp = set(sys_tmp.iterdir()) if sys_tmp.is_dir() else set()

    ini_dir = tmp_path / "_auto_qsettings_ini"
    ini_dir.mkdir(parents=True, exist_ok=True)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(ini_dir))
    QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(ini_dir))
    QSettings().remove("EnvDataInterpolator")
    QSettings().sync()
    QgsSettings().remove("EnvDataInterpolator")
    QgsSettings().sync()

    QgsApplication.taskManager().cancelAll()
    _unregister_plugin_provider()
    QgsProject.instance().clear()

    yield

    QgsApplication.taskManager().cancelAll()
    _cleanup_active_ifaces()
    _unregister_plugin_provider()
    QgsProject.instance().clear()
    gc.collect()

    after_tmp = set(sys_tmp.iterdir()) if sys_tmp.is_dir() else set()
    created_in_tmp = sorted(
        str(p) for p in (after_tmp - before_tmp) if p.name != "oauth2-cache"
    )
    assert not created_in_tmp, f"Test or plugin polluted /tmp with new files: {created_in_tmp}"


@pytest.fixture()
def isolated_qsettings(qgis_app, tmp_path: Path) -> Path:
    """Dedicated per-test QSettings & QgsSettings INI directory."""
    from qgis.PyQt.QtCore import QSettings
    from qgis.core import QgsSettings

    ini_dir = tmp_path / "qsettings_ini"
    ini_dir.mkdir(parents=True, exist_ok=True)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(ini_dir))
    QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(ini_dir))
    qs = QSettings()
    qs.remove("EnvDataInterpolator")
    qs.sync()
    qgs_s = QgsSettings()
    qgs_s.remove("EnvDataInterpolator")
    qgs_s.sync()
    yield ini_dir
    QSettings().remove("EnvDataInterpolator")
    QSettings().sync()


@pytest.fixture()
def qgis_project(qgis_app):
    """Clean QgsProject.instance() cleared before and after the test."""
    from qgis.core import QgsProject

    proj = QgsProject.instance()
    proj.clear()
    yield proj
    proj.clear()
    gc.collect()


@pytest.fixture()
def qgis_iface(qgis_project, isolated_qsettings):
    """Headless GUI-backed StubQgisInterface with QMainWindow, QgsMapCanvas, menus, and toolbar."""
    from e2e_tests.helpers.qgis_iface_stub import StubQgisInterface

    iface = StubQgisInterface()
    register_active_iface(iface)
    yield iface
    iface.teardown()
    if iface in _ACTIVE_IFACES:
        _ACTIVE_IFACES.remove(iface)
    gc.collect()


@pytest.fixture()
def headless_iface(qgis_iface):
    """Alias for qgis_iface."""
    return qgis_iface


@pytest.fixture()
def sample_data_dir() -> Path:
    """SHA-256-verified read-only Turin Plume Flow 2 sample data directory."""
    pkg_sample = WORKSPACE_ROOT / "environmental_data_interpolator" / "sample"
    _verify_sample_directory(pkg_sample)
    yield pkg_sample
    _verify_sample_directory(pkg_sample)
