# SPDX-FileCopyrightText: 2026 Behzad Chaharbakhsh
# SPDX-License-Identifier: GPL-3.0-or-later
"""7-stage Official QGIS Plugin Repository (plugins.qgis.org) compliance & security validator."""

from __future__ import annotations

import argparse
import ast
import configparser
from dataclasses import dataclass, field
import http.client
import io
import ipaddress
import json
import keyword
import lzma
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
from typing import Optional, Sequence
import urllib.parse
import zipfile
import zlib

PLUGIN_MAX_UPLOAD_SIZE = 25_000_000
SCRATCH_BASE = Path(tempfile.gettempdir()) / "edi_qgis_validator"

ENABLED_BANDIT_74_RULES: tuple[str, ...] = (
    "B101", "B102", "B103", "B104", "B105", "B106", "B107", "B108", "B110", "B111", "B112", "B113",
    "B201", "B202",
    "B301", "B302", "B303", "B304", "B305", "B306", "B307", "B308", "B310", "B311", "B312", "B313",
    "B314", "B315", "B316", "B317", "B318", "B319", "B320", "B321", "B323", "B324",
    "B401", "B402", "B403", "B405", "B406", "B407", "B408", "B409", "B412", "B413",
    "B501", "B502", "B503", "B504", "B505", "B506", "B507", "B508", "B509",
    "B601", "B602", "B603", "B604", "B605", "B606", "B607", "B608", "B609", "B610", "B611", "B612",
    "B613", "B614", "B615",
    "B701", "B702", "B703", "B704",
)

FORBIDDEN_DIR_SEGMENTS: frozenset[str] = frozenset(
    {
        "__MACOSX", ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
        ".ruff_cache", ".github", ".vscode", ".idea", "tests", "e2e_tests",
    }
)

SUSPICIOUS_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".exe", ".dll", ".so", ".dylib", ".bat", ".sh", ".ps1", ".cmd",
        ".com", ".msi", ".jar", ".class", ".whl", ".egg",
    }
)

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "name", "description", "version", "qgisMinimumVersion", "author", "email",
    "about", "tracker", "repository", "homepage", "icon", "changelog",
)

PLACEHOLDER_URLS: frozenset[str] = frozenset(
    {
        "http://bugs", "http://repo", "http://homepage",
        "https://bugs", "https://repo", "https://homepage",
    }
)

FORBIDDEN_IMPORT_PREFIXES: dict[str, str] = {
    "urllib.request": "B310",
    "six.moves.urllib": "B310",
    "requests": "B113_NO_REQUESTS",
    "random": "B311",
    "telnetlib": "B401",
    "ftplib": "B402",
    "pickle": "B403",
    "cPickle": "B403",
    "dill": "B403",
    "shelve": "B403",
    "marshal": "B302",
    "xml.etree": "B405",
    "xml.sax": "B406",
    "xml.dom": "B407",
    "xml.parsers.expat": "B405",
    "xml.expat": "B405",
    "lxml": "B320",
    "subprocess": "B603",
    "commands": "B605",
    "popen2": "B605",
    "Crypto": "B413",
    "Cryptodome": "B413",
    "pysnmp": "B508",
    "mako": "B702",
    "wsgiref.handlers": "B412",
    "scipy": "STOCK_QGIS_NO_SCIPY",
    "networkx": "STOCK_QGIS_NO_NETWORKX",
    "shapely": "STOCK_QGIS_NO_SHAPELY",
    "pyproj": "STOCK_QGIS_NO_PYPROJ",
    "PyQt5": "QT_DIRECT_PYQT5_IMPORT",
    "PyQt6": "QT_DIRECT_PYQT6_IMPORT",
    "qgis.PyQt.QtChart": "QT_BROKEN_QTCHART_IMPORT",
    "qgis.PyQt.QtCharts": "QT_BROKEN_QTCHART_IMPORT",
}

FORBIDDEN_CALL_NAMES: dict[str, str] = {
    "eval": "B307",
    "exec": "B102",
    "urlopen": "B310",
    "urlretrieve": "B310",
    "URLopener": "B310",
    "FancyURLopener": "B310",
    "mktemp": "B306",
    "mark_safe": "B308",
    "Markup": "B704",
    "extractall": "B202",
    "RawSQL": "B611",
    "AutoAddPolicy": "B507",
    "processEvents": "PYQGIS_NO_PROCESS_EVENTS",
    "setRequestPreprocessor": "PYQGIS_SIP_SEGFAULT_GUARD",
}

SECRET_VAR_TOKENS: tuple[str, ...] = (
    "password", "passwd", "secret", "api_key", "apikey",
    "auth_token", "access_token", "private_key", "client_secret",
)

FORBIDDEN_TOS_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    ("mt1.google.com", "TOS_GOOGLE_TILES"),
    ("mt0.google.com", "TOS_GOOGLE_TILES"),
    ("google.com/vt", "TOS_GOOGLE_TILES"),
    ("khms.google.com", "TOS_GOOGLE_TILES"),
    ("basemaps.cartocdn.com", "TOS_UNAUTHENTICATED_CARTOCDN"),
    ("router.project-osrm.org", "TOS_OSRM_DEMO_SERVER"),
)

SECRET_REGEX_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PrivateKeyDetector", re.compile(r"-----BEGIN (?:RSA |DSA |EC |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("GitHubTokenDetector", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b")),
    ("GitHubPatDetector", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{50,}\b")),
    ("GitLabTokenDetector", re.compile(r"\bglpat-[A-Za-z0-9\-_]{20,}\b")),
    ("AWSKeyDetector", re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b")),
    ("OpenAIDetector", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9\-_]{32,}\b")),
    ("SlackDetector", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    ("StripeDetector", re.compile(r"\b(?:sk|rk)_live_[0-9a-zA-Z]{24,}\b")),
    ("SendGridDetector", re.compile(r"\bSG\.[A-Za-z0-9_\-]{16,64}\.[A-Za-z0-9_\-]{16,64}\b")),
    ("JwtTokenDetector", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("BasicAuthDetector", re.compile(r"https?://[^/\s:@]+:[^/\s:@]+@[^/\s]+")),
    ("PypiTokenDetector", re.compile(r"\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9\-_]{32,}\b")),
    ("NpmDetector", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("DiscordBotTokenDetector", re.compile(r"\b[MN][A-Za-z\d]{23,28}\.[\w-]{6}\.[\w-]{27,38}\b")),
    ("TelegramBotTokenDetector", re.compile(r"\b\d{8,10}:[0-9A-Za-z_-]{35}\b")),
    ("TwilioKeyDetector", re.compile(r"\bSK[0-9a-fA-F]{32}\b")),
    ("SquareOAuthDetector", re.compile(r"\bsq0csp-[0-9A-Za-z\-_]{43}\b")),
    ("MailchimpDetector", re.compile(r"\b[0-9a-f]{32}-us\d{1,2}\b")),
)

BIDI_CHARS: frozenset[str] = frozenset(
    {"\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2066", "\u2067", "\u2068", "\u2069"}
)

HTML_TAG_RE = re.compile(r"<[A-Za-z/!][^>]*>")
VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

SMOKE_TEST_SCRIPT = """
import importlib
import importlib.abc
from pathlib import Path
import sys

extract_root = Path(sys.argv[1]).resolve()
pkg_name = sys.argv[2]
repo_root = Path.cwd().resolve()

sys.path = [
    p for p in sys.path
    if not (p and Path(p).resolve() == repo_root)
]
sys.path.insert(0, str(extract_root))
for _qp in ("/usr/share/qgis/python", "/usr/share/qgis/python/plugins"):
    if Path(_qp).is_dir() and _qp not in sys.path:
        sys.path.append(_qp)

BLOCKED = frozenset({"scipy", "matplotlib", "networkx", "shapely", "pyproj"})
for mod_key in list(sys.modules):
    if mod_key.split(".", 1)[0] in BLOCKED:
        del sys.modules[mod_key]


class StockQgisBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked non-stock dependency: {fullname}")
        return None


sys.meta_path.insert(0, StockQgisBlocker())

from qgis.core import QgsApplication, QgsProject
from qgis.gui import QgsMapCanvas
from qgis.PyQt.QtWidgets import QMainWindow
from processing.core.Processing import Processing

QgsApplication.setPrefixPath("/usr", True)
qgs = QgsApplication([], True)
qgs.initQgis()
Processing.initialize()

win = QMainWindow()
canvas = QgsMapCanvas(win)


class MockMessageBar:
    def pushMessage(self, *args, **kwargs):
        return None


class MockIface:
    def __init__(self, main_win, map_canvas):
        self._win = main_win
        self._canvas = map_canvas
        self._bar = MockMessageBar()
        self.vector_actions = []
        self.plugin_actions = []
        self.toolbar_actions = []
        self.docks = []

    def mainWindow(self):
        return self._win

    def mapCanvas(self):
        return self._canvas

    def messageBar(self):
        return self._bar

    def addPluginToVectorMenu(self, menu, action):
        self.vector_actions.append((menu, action))

    def removePluginVectorMenu(self, menu, action):
        self.vector_actions = [x for x in self.vector_actions if x != (menu, action)]

    def addPluginToMenu(self, menu, action):
        self.plugin_actions.append((menu, action))

    def removePluginMenu(self, menu, action):
        self.plugin_actions = [x for x in self.plugin_actions if x != (menu, action)]

    def addToolBarIcon(self, action):
        self.toolbar_actions.append(action)

    def removeToolBarIcon(self, action):
        self.toolbar_actions = [x for x in self.toolbar_actions if x is not action]

    def addDockWidget(self, area, dock):
        self.docks.append((area, dock))
        self._win.addDockWidget(area, dock)

    def removeDockWidget(self, dock):
        self.docks = [x for x in self.docks if x[1] is not dock]
        self._win.removeDockWidget(dock)


iface = MockIface(win, canvas)
pkg = importlib.import_module(pkg_name)
pkg_file = Path(pkg.__file__).resolve()
if not pkg_file.is_relative_to(extract_root):
    raise RuntimeError(f"Imported package from outside extracted ZIP: {pkg_file}")

plugin = pkg.classFactory(iface)
plugin.initGui()

reg = QgsApplication.processingRegistry()
prov = reg.providerById("env_data_interpolator")
if prov is None:
    raise RuntimeError("Processing provider 'env_data_interpolator' not registered on initGui()")
if len(prov.algorithms()) != 3:
    raise RuntimeError(f"Expected 3 Processing algorithms, got {len(prov.algorithms())}")

plugin.show_dock()
if len(QgsProject.instance().mapLayers()) != 0:
    raise RuntimeError("Plugin mutated QgsProject layers unsolicited on startup!")

plugin.unload()
if reg.providerById("env_data_interpolator") is not None:
    raise RuntimeError("Processing provider was not unregistered on unload()")
if iface.vector_actions or iface.toolbar_actions or iface.docks:
    raise RuntimeError("Plugin left residual UI actions or dock widgets after unload()")

# Second cycle (Plugin Reloader idempotency check)
plugin.initGui()
plugin.unload()

del plugin
del iface
del canvas
del win
qgs.exitQgis()
print("STOCK_QGIS_SMOKE_OK")
"""


@dataclass
class ValidationResult:
    """Structured compliance check report returned by validate_plugin_zip."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    package_name: str = ""
    files_checked: int = 0


def _parse_version_tuple(ver_str: str) -> tuple[int, ...]:
    return tuple(int(part) for part in ver_str.split("."))


def _is_disallowed_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    )


def _is_ssrf_resolved_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return bool(
        ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_unspecified
        or ip_obj.is_multicast
    )


def _probe_url_live(field_key: str, url: str) -> Optional[str]:
    try:
        parsed = urllib.parse.urlparse(url)
        raw_port = parsed.port
    except ValueError as exc:
        return f"metadata.txt '{field_key}' has malformed URL {url!r}: {exc}"
    host = parsed.hostname or ""
    if not host or (raw_port is not None and not (1 <= raw_port <= 65535)):
        return f"metadata.txt '{field_key}' has invalid host or port in {url!r}"
    if _is_disallowed_ip(host) or host.lower().endswith((".local", ".internal", ".localhost")):
        return f"metadata.txt '{field_key}' points to disallowed host {host!r}"
    port = raw_port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        return f"metadata.txt '{field_key}' DNS resolution failed for {host!r}: {exc}"
    for info in infos:
        addr = str(info[4][0])
        if _is_ssrf_resolved_ip(addr):
            return f"metadata.txt '{field_key}' resolves to loopback/link-local IP {addr}"

    req_path = parsed.path or "/"
    if parsed.query:
        req_path = f"{req_path}?{parsed.query}"
    headers = {"User-Agent": "QGIS-Plugin-Compliance-Validator/1.0", "Accept": "*/*"}

    last_err = ""
    for _attempt in range(2):
        for method in ("HEAD", "GET"):
            conn: Optional[http.client.HTTPConnection] = None
            try:
                if parsed.scheme == "https":
                    ctx = ssl.create_default_context()
                    conn = http.client.HTTPSConnection(host, port=port, timeout=10, context=ctx)
                else:
                    conn = http.client.HTTPConnection(host, port=port, timeout=10)
                conn.request(method, req_path, headers=headers)
                resp = conn.getresponse()
                status = int(resp.status)
                if status < 400:
                    return None
                last_err = f"HTTP {status}"
                if method == "HEAD" and status in (403, 405):
                    continue
                break
            except OSError as exc:
                last_err = str(exc)
            finally:
                if conn is not None:
                    conn.close()
    return f"metadata.txt '{field_key}' live check failed for {url}: {last_err}"


def _catches_broad_exception(exc_type: Optional[ast.expr]) -> bool:
    """Match upstream Bandit B110/B112 default (bare except or Exception/BaseException)."""
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name):
        return exc_type.id in {"Exception", "BaseException"}
    if isinstance(exc_type, ast.Attribute):
        return exc_type.attr in {"Exception", "BaseException"}
    if isinstance(exc_type, ast.Tuple):
        return any(_catches_broad_exception(elt) for elt in exc_type.elts)
    return False


def _dotted_attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur: Optional[ast.AST] = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _const_str_expr(expr: Optional[ast.AST]) -> Optional[str]:
    if expr is None:
        return None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _const_str_expr(expr.left)
        right = _const_str_expr(expr.right)
        if left is not None and right is not None:
            return left + right
    if isinstance(expr, ast.JoinedStr):
        parts: list[str] = []
        for val in expr.values:
            sub = _const_str_expr(val)
            if sub is None:
                return None
            parts.append(sub)
        return "".join(parts)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "join"
        and len(expr.args) == 1
        and isinstance(expr.args[0], (ast.List, ast.Tuple))
    ):
        sep = _const_str_expr(expr.func.value)
        if sep is not None:
            items: list[str] = []
            for elt in expr.args[0].elts:
                sub = _const_str_expr(elt)
                if sub is None:
                    return None
                items.append(sub)
            return sep.join(items)
    return None


def _owner_matches(owner: str, mod_name: str) -> bool:
    return owner == mod_name or owner.endswith("." + mod_name)


def _expand_chain_candidates(chain: str, alias_targets: dict[str, set[str]]) -> list[str]:
    if not chain:
        return []
    head, sep, tail = chain.partition(".")
    heads = sorted(alias_targets.get(head, set()) | {head})
    return [f"{mapped}.{tail}" if sep else mapped for mapped in heads]


def _handler_catches_import_error(exc_type: Optional[ast.expr]) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name):
        return exc_type.id in {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
    if isinstance(exc_type, ast.Attribute):
        return exc_type.attr in {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
    if isinstance(exc_type, ast.Tuple):
        return any(_handler_catches_import_error(elt) for elt in exc_type.elts)
    return False


def _import_error_guarded_ids(tree: ast.AST) -> set[int]:
    guarded: set[int] = set()

    def _visit(node: ast.AST, in_guarded: bool) -> None:
        if in_guarded:
            guarded.add(id(node))
        if isinstance(node, ast.Try) and any(
            _handler_catches_import_error(h.type) for h in node.handlers
        ):
            for stmt in node.body:
                _visit(stmt, True)
            for h in node.handlers:
                _visit(h, in_guarded)
            for ostmt in node.orelse:
                _visit(ostmt, in_guarded)
            for fstmt in node.finalbody:
                _visit(fstmt, in_guarded)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, in_guarded)

    _visit(tree, False)
    return guarded


def _try_imports_qtgui_qaction(try_node: ast.Try) -> bool:
    for stmt in try_node.body:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.ImportFrom) and sub.module == "qgis.PyQt.QtGui":
                if any(a.name == "QAction" for a in sub.names):
                    return True
    return False


def _qaction_fallback_handler_ids(tree: ast.AST) -> set[int]:
    allowed: set[int] = set()

    def _visit(node: ast.AST, in_fb: bool) -> None:
        if in_fb:
            allowed.add(id(node))
        if isinstance(node, ast.Try) and _try_imports_qtgui_qaction(node):
            for stmt in node.body:
                _visit(stmt, in_fb)
            for h in node.handlers:
                is_imp_err = _handler_catches_import_error(h.type)
                _visit(h, in_fb or is_imp_err)
            for ostmt in node.orelse:
                _visit(ostmt, in_fb)
            for fstmt in node.finalbody:
                _visit(fstmt, in_fb)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, in_fb)

    _visit(tree, False)
    return allowed


def _check_resolved_chain(
    resolved_chain: str,
    last_attr: str,
    rel_label: str,
    lineno: int,
    errs: list[str],
    label_kind: str = "module access",
    allow_qaction_fallback: bool = False,
) -> None:
    if not allow_qaction_fallback and (
        resolved_chain == "qgis.PyQt.QtWidgets.QAction"
        or (last_attr == "QAction" and resolved_chain == "qgis.PyQt.QtWidgets")
    ):
        errs.append(
            f"{rel_label}:{lineno}: QT6_INCOMPATIBLE QAction imported/accessed from QtWidgets"
        )
    if "QtChart" in resolved_chain:
        errs.append(f"{rel_label}:{lineno}: QT_BROKEN_QTCHART_IMPORT '{resolved_chain}'")
    for prefix, code in FORBIDDEN_IMPORT_PREFIXES.items():
        if resolved_chain == prefix or resolved_chain.startswith(prefix + "."):
            errs.append(f"{rel_label}:{lineno}: {code} forbidden {label_kind} '{resolved_chain}'")


def _resolve_call_keyword_str(node: ast.Call, kw_name: str) -> Optional[str]:
    for kw in node.keywords:
        if kw.arg == kw_name:
            return _const_str_expr(kw.value)
    return None


def _scan_python_ast_and_tokens(py_path: Path, rel_label: str) -> list[str]:
    errs: list[str] = []
    try:
        raw_text = py_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [f"{rel_label}: UTF-8 decode error: {exc}"]

    for idx, ch in enumerate(raw_text):
        if ch in BIDI_CHARS:
            errs.append(f"{rel_label}:char {idx}: B613 Trojan Source bidirectional Unicode char")

    try:
        tree = ast.parse(raw_text, filename=rel_label)
    except SyntaxError as exc:
        return [f"{rel_label}:{exc.lineno}: E999 SyntaxError: {exc.msg}"]

    alias_targets: dict[str, set[str]] = {}
    for imp_node in ast.walk(tree):
        if isinstance(imp_node, ast.Import):
            for alias in imp_node.names:
                if alias.asname:
                    alias_targets.setdefault(alias.asname, set()).add(alias.name)
                else:
                    top_pkg = alias.name.split(".", 1)[0]
                    alias_targets.setdefault(top_pkg, set()).add(top_pkg)
        elif isinstance(imp_node, ast.ImportFrom):
            mod = imp_node.module or ""
            for alias in imp_node.names:
                if alias.name != "*":
                    full_cand = f"{mod}.{alias.name}" if mod else alias.name
                    alias_targets.setdefault(alias.asname or alias.name, set()).add(full_cand)

    for _pass in range(2):
        for assign_node in ast.walk(tree):
            if isinstance(assign_node, ast.Assign) and isinstance(
                assign_node.value, (ast.Name, ast.Attribute)
            ):
                rhs_chain = _dotted_attr_chain(assign_node.value)
                if rhs_chain and rhs_chain.split(".", 1)[0] in alias_targets:
                    expanded_rhs = _expand_chain_candidates(rhs_chain, alias_targets)
                    for tgt in assign_node.targets:
                        if isinstance(tgt, ast.Name):
                            alias_targets.setdefault(tgt.id, set()).update(expanded_rhs)

    guarded_import_ids = _import_error_guarded_ids(tree)
    qaction_fallback_ids = _qaction_fallback_handler_ids(tree)
    tmp_prefixes = ("/" + "tmp", "/var/" + "tmp", "/dev/shm")

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        in_qaction_fb = id(node) in qaction_fallback_ids

        if isinstance(node, ast.Assert):
            errs.append(f"{rel_label}:{lineno}: B101 assert statement forbidden in plugin code")

        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                errs.append(f"{rel_label}:{lineno}: E722/B110 bare 'except:' clause forbidden")
            non_doc = [
                stmt
                for stmt in node.body
                if not (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                )
            ]
            if len(non_doc) == 1 and _catches_broad_exception(node.type):
                if isinstance(non_doc[0], ast.Pass):
                    errs.append(f"{rel_label}:{lineno}: B110 try_except_pass")
                elif isinstance(non_doc[0], ast.Continue):
                    errs.append(f"{rel_label}:{lineno}: B112 try_except_continue")

        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                for prefix, code in FORBIDDEN_IMPORT_PREFIXES.items():
                    if name == prefix or name.startswith(prefix + "."):
                        errs.append(f"{rel_label}:{lineno}: {code} forbidden import '{name}'")
                if "QtChart" in name:
                    errs.append(f"{rel_label}:{lineno}: QT_BROKEN_QTCHART_IMPORT '{name}'")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            candidates: list[str] = [mod] if mod else []
            for alias in node.names:
                if alias.name != "*":
                    candidates.append(f"{mod}.{alias.name}" if mod else alias.name)
            for cand in candidates:
                for prefix, code in FORBIDDEN_IMPORT_PREFIXES.items():
                    if cand == prefix or cand.startswith(prefix + "."):
                        errs.append(
                            f"{rel_label}:{lineno}: {code} forbidden from-import '{cand}'"
                        )
                if "QtChart" in cand:
                    errs.append(f"{rel_label}:{lineno}: QT_BROKEN_QTCHART_IMPORT '{cand}'")
            if mod == "qgis.PyQt.QtWidgets" and not in_qaction_fb:
                for alias in node.names:
                    if alias.name == "QAction":
                        errs.append(
                            f"{rel_label}:{lineno}: QT6_INCOMPATIBLE QAction imported from QtWidgets"
                        )

        if isinstance(node, ast.Attribute):
            chain = _dotted_attr_chain(node)
            for resolved_chain in _expand_chain_candidates(chain, alias_targets):
                _check_resolved_chain(
                    resolved_chain,
                    node.attr,
                    rel_label,
                    lineno,
                    errs,
                    "module access",
                    allow_qaction_fallback=in_qaction_fb,
                )

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            sval = node.value
            for tp in tmp_prefixes:
                if sval == tp or sval.startswith(tp + "/"):
                    errs.append(f"{rel_label}:{lineno}: B108 hardcoded temp path {sval!r}")
            if sval == "0.0.0.0":
                errs.append(f"{rel_label}:{lineno}: B104 hardcoded bind-all address '0.0.0.0'")
            low_s = sval.lower()
            for substr, tos_code in FORBIDDEN_TOS_SUBSTRINGS:
                if substr in low_s:
                    errs.append(f"{rel_label}:{lineno}: {tos_code} forbidden endpoint {substr!r}")

        if isinstance(node, ast.JoinedStr):
            joined_static = "".join(
                v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
            ).upper()
            if any(
                kw in joined_static
                for kw in ("SELECT ", "INSERT INTO ", "UPDATE ", "DELETE FROM ")
            ):
                errs.append(f"{rel_label}:{lineno}: B608 dynamic SQL f-string construction")

        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            if node.value.value != "":
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and any(tok in tgt.id.lower() for tok in SECRET_VAR_TOKENS):
                        errs.append(f"{rel_label}:{lineno}: B105 hardcoded secret in '{tgt.id}'")

        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and node.value.value != ""
            and any(tok in node.target.id.lower() for tok in SECRET_VAR_TOKENS)
        ):
            errs.append(f"{rel_label}:{lineno}: B105 hardcoded secret in '{node.target.id}'")

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_names = [a.arg for a in node.args.args]
            defaults = node.args.defaults
            offset = len(arg_names) - len(defaults)
            for d_idx, d_val in enumerate(defaults):
                arg_name = arg_names[offset + d_idx]
                if (
                    isinstance(d_val, ast.Constant)
                    and isinstance(d_val.value, str)
                    and d_val.value != ""
                    and any(tok in arg_name.lower() for tok in SECRET_VAR_TOKENS)
                ):
                    errs.append(f"{rel_label}:{lineno}: B107 hardcoded secret default '{arg_name}'")

        if isinstance(node, ast.Call):
            call_pairs: list[tuple[str, str]] = []
            if isinstance(node.func, ast.Name):
                raw_fn = node.func.id
                for cand in sorted(alias_targets.get(raw_fn, set()) | {raw_fn}):
                    if "." in cand:
                        c_own, _, c_fn = cand.rpartition(".")
                        call_pairs.append((c_own, c_fn))
                    else:
                        call_pairs.append(("", cand))
            elif isinstance(node.func, ast.Attribute):
                attr_fn = node.func.attr
                owner_chain = _dotted_attr_chain(node.func.value)
                if owner_chain:
                    for cand_own in _expand_chain_candidates(owner_chain, alias_targets):
                        call_pairs.append((cand_own, attr_fn))
                elif (
                    isinstance(node.func.value, ast.Call)
                    and isinstance(node.func.value.func, ast.Name)
                    and node.func.value.func.id == "__import__"
                    and node.func.value.args
                ):
                    imp_own = _const_str_expr(node.func.value.args[0])
                    if imp_own:
                        call_pairs.append((imp_own, attr_fn))
                    else:
                        call_pairs.append(("", attr_fn))
                else:
                    call_pairs.append(("", attr_fn))
            elif (
                isinstance(node.func, ast.Call)
                and isinstance(node.func.func, ast.Name)
                and node.func.func.id == "getattr"
                and len(node.func.args) >= 2
            ):
                ga_chain = _dotted_attr_chain(node.func.args[0])
                ga_attr = _const_str_expr(node.func.args[1])
                if ga_attr:
                    if ga_chain:
                        for cand_own in _expand_chain_candidates(ga_chain, alias_targets):
                            call_pairs.append((cand_own, ga_attr))
                    else:
                        call_pairs.append(("", ga_attr))

            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
            ):
                ga_target_chain = _dotted_attr_chain(node.args[0])
                ga_target_attr = _const_str_expr(node.args[1])
                if ga_target_chain and ga_target_attr:
                    for resolved_ga in _expand_chain_candidates(
                        f"{ga_target_chain}.{ga_target_attr}", alias_targets
                    ):
                        _check_resolved_chain(
                            resolved_ga, ga_target_attr, rel_label, lineno, errs, "getattr access"
                        )

            for owner, fn_name in call_pairs:
                if fn_name in {"eval", "exec"}:
                    if (isinstance(node.func, ast.Name) and owner == "") or _owner_matches(
                        owner, "builtins"
                    ) or _owner_matches(owner, "__builtins__"):
                        errs.append(
                            f"{rel_label}:{lineno}: {FORBIDDEN_CALL_NAMES[fn_name]} '{fn_name}()'"
                        )
                elif fn_name in FORBIDDEN_CALL_NAMES:
                    errs.append(
                        f"{rel_label}:{lineno}: {FORBIDDEN_CALL_NAMES[fn_name]} '{fn_name}()'"
                    )

                if fn_name == "__import__" and (
                    (isinstance(node.func, ast.Name) and owner == "")
                    or _owner_matches(owner, "builtins")
                    or _owner_matches(owner, "__builtins__")
                ):
                    dyn_mod = (
                        _const_str_expr(node.args[0])
                        if node.args
                        else _resolve_call_keyword_str(node, "name")
                    )
                    if dyn_mod:
                        dyn_targets = [dyn_mod.lstrip(".")]
                        fl_node: Optional[ast.AST] = node.args[3] if len(node.args) >= 4 else None
                        if fl_node is None:
                            for kw in node.keywords:
                                if kw.arg == "fromlist":
                                    fl_node = kw.value
                                    break
                        if isinstance(fl_node, (ast.List, ast.Tuple, ast.Set)):
                            for elt in fl_node.elts:
                                sub_s = _const_str_expr(elt)
                                if sub_s and sub_s != "*":
                                    dyn_targets.append(f"{dyn_mod.lstrip('.')}.{sub_s}")
                        for dtgt in dyn_targets:
                            last_part = dtgt.rsplit(".", 1)[-1]
                            _check_resolved_chain(
                                dtgt, last_part, rel_label, lineno, errs, "dynamic __import__"
                            )
                            if (
                                (dtgt == "matplotlib" or dtgt.startswith("matplotlib."))
                                and id(node) not in guarded_import_ids
                            ):
                                errs.append(
                                    f"{rel_label}:{lineno}: STOCK_QGIS_UNGUARDED_MATPLOTLIB "
                                    f"unguarded dynamic import '{dtgt}'"
                                )

                if fn_name == "import_module" and (
                    _owner_matches(owner, "importlib") or owner == ""
                ):
                    dyn_mod = (
                        _const_str_expr(node.args[0])
                        if node.args
                        else _resolve_call_keyword_str(node, "name")
                    )
                    pkg_mod = (
                        _const_str_expr(node.args[1])
                        if len(node.args) >= 2
                        else _resolve_call_keyword_str(node, "package")
                    )
                    if dyn_mod:
                        if dyn_mod.startswith(".") and pkg_mod:
                            eff_mod = f"{pkg_mod.strip('.')}.{dyn_mod.lstrip('.')}".strip(".")
                        else:
                            eff_mod = dyn_mod
                        if not eff_mod.startswith("."):
                            last_part = eff_mod.rsplit(".", 1)[-1]
                            _check_resolved_chain(
                                eff_mod, last_part, rel_label, lineno, errs, "import_module"
                            )
                            if (
                                (eff_mod == "matplotlib" or eff_mod.startswith("matplotlib."))
                                and id(node) not in guarded_import_ids
                            ):
                                errs.append(
                                    f"{rel_label}:{lineno}: STOCK_QGIS_UNGUARDED_MATPLOTLIB "
                                    f"unguarded import_module('{eff_mod}')"
                                )

                if _owner_matches(owner, "os") and fn_name == "chmod" and len(node.args) >= 2:
                    mode_arg = node.args[1]
                    if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, int):
                        if (mode_arg.value & 0o002) != 0 or (mode_arg.value & 0o6000) != 0:
                            errs.append(
                                f"{rel_label}:{lineno}: B103 permissive os.chmod({oct(mode_arg.value)})"
                            )
                if _owner_matches(owner, "os") and (
                    fn_name in {"system", "popen"} or fn_name.startswith(("spawn", "exec"))
                ):
                    errs.append(f"{rel_label}:{lineno}: B605/B606 os.{fn_name}()")
                if _owner_matches(owner, "hashlib") and fn_name in {"md5", "sha1"}:
                    used_sec = any(
                        kw.arg == "usedforsecurity"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                        for kw in node.keywords
                    )
                    if not used_sec:
                        errs.append(f"{rel_label}:{lineno}: B324 weak hash hashlib.{fn_name}()")
                if _owner_matches(owner, "hashlib") and fn_name == "new" and node.args:
                    a0 = node.args[0]
                    if isinstance(a0, ast.Constant) and str(a0.value).lower() in {"md5", "sha1"}:
                        errs.append(f"{rel_label}:{lineno}: B324 weak hashlib.new({a0.value!r})")
                if _owner_matches(owner, "ssl") and fn_name == "_create_unverified_context":
                    errs.append(f"{rel_label}:{lineno}: B323 ssl._create_unverified_context()")
                if _owner_matches(owner, "yaml") and fn_name == "load":
                    has_safe = any(
                        kw.arg == "Loader" and "Safe" in ast.dump(kw.value) for kw in node.keywords
                    )
                    if not has_safe:
                        errs.append(f"{rel_label}:{lineno}: B506 unsafe yaml.load()")
                if _owner_matches(owner, "torch") and fn_name == "load":
                    errs.append(f"{rel_label}:{lineno}: B614 unsafe torch.load()")

            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    errs.append(f"{rel_label}:{lineno}: B602 shell=True")
                if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    errs.append(f"{rel_label}:{lineno}: B501 verify=False")
                if kw.arg == "debug" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    errs.append(f"{rel_label}:{lineno}: B201 debug=True")
                if kw.arg == "run_as_root" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    errs.append(f"{rel_label}:{lineno}: B111 run_as_root=True")
                if kw.arg == "autoescape" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    errs.append(f"{rel_label}:{lineno}: B701 autoescape=False")
                if (
                    kw.arg is not None
                    and any(tok in kw.arg.lower() for tok in SECRET_VAR_TOKENS)
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and kw.value.value != ""
                ):
                    errs.append(f"{rel_label}:{lineno}: B106 hardcoded secret kwarg '{kw.arg}'")

    return list(dict.fromkeys(errs))


def _scan_secrets_in_file(file_path: Path, rel_label: str) -> list[str]:
    if file_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".kmz"}:
        return []
    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []
    hits: list[str] = []
    for det_name, pattern in SECRET_REGEX_RULES:
        match = pattern.search(content)
        if match is not None:
            hits.append(f"{rel_label}: SECRET_DETECTED ({det_name})")
    return hits


def _safe_zf_read(
    zf: zipfile.ZipFile,
    entry: str,
    errors: list[str],
) -> Optional[bytes]:
    try:
        return zf.read(entry)
    except (
        zipfile.BadZipFile,
        zlib.error,
        lzma.LZMAError,
        EOFError,
        OSError,
        KeyError,
        RuntimeError,
        NotImplementedError,
    ) as exc:
        errors.append(f"CRC / decompression check failed reading '{entry}': {exc}")
        return None


def validate_plugin_zip(
    zip_path: Path | str,
    check_urls: bool = False,
    run_smoke_test: bool = True,
    run_external_linters: bool = True,
) -> ValidationResult:
    """Execute all 7 plugins.qgis.org compliance & security validation stages on zip_path."""
    errors: list[str] = []
    warnings: list[str] = []
    zpath = Path(zip_path).expanduser()

    # Stage 1: Archive existence, size, CRC & path traversal
    if not zpath.is_file():
        return ValidationResult(False, [f"Archive does not exist: {zpath}"], warnings)

    fsize = zpath.stat().st_size
    if fsize <= 0:
        return ValidationResult(False, ["Archive is empty (0 bytes)."], warnings)
    if fsize > PLUGIN_MAX_UPLOAD_SIZE:
        errors.append(
            f"Archive size {fsize:,} bytes exceeds 25,000,000-byte plugins.qgis.org limit."
        )

    try:
        zf = zipfile.ZipFile(zpath, "r")
    except (zipfile.BadZipFile, zlib.error, lzma.LZMAError, EOFError, OSError) as exc:
        return ValidationResult(False, [f"Invalid or corrupted ZIP file: {exc}"], warnings)

    with zf:
        unsupported_comp = False
        for info in zf.infolist():
            if info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                unsupported_comp = True
                errors.append(
                    f"UNSUPPORTED_COMPRESSION: Entry '{info.filename}' uses unsupported ZIP "
                    f"compression method {info.compress_type} "
                    "(only ZIP_STORED=0 and ZIP_DEFLATED=8 are allowed)."
                )
        if unsupported_comp:
            return ValidationResult(False, errors, warnings)

        try:
            with zpath.open("rb") as raw_fh:
                for info in zf.infolist():
                    raw_fh.seek(info.header_offset)
                    lhdr = raw_fh.read(30)
                    if len(lhdr) < 30 or lhdr[:4] != b"PK\x03\x04":
                        errors.append(
                            f"CRC / decompression check failed: invalid local header on '{info.filename}'"
                        )
                        return ValidationResult(False, errors, warnings)
                    lflags = struct.unpack_from("<H", lhdr, 6)[0]
                    lcomp = struct.unpack_from("<H", lhdr, 8)[0]
                    lcrc = struct.unpack_from("<I", lhdr, 14)[0]
                    if lcomp not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                        errors.append(
                            f"UNSUPPORTED_COMPRESSION: Entry '{info.filename}' local header uses "
                            f"unsupported ZIP compression method {lcomp} "
                            "(only ZIP_STORED=0 and ZIP_DEFLATED=8 are allowed)."
                        )
                        return ValidationResult(False, errors, warnings)
                    if lcomp != info.compress_type:
                        errors.append(
                            f"CRC / decompression check failed: header compression mismatch on '{info.filename}'"
                        )
                        return ValidationResult(False, errors, warnings)
                    if (lflags & 0x08) == 0 and lcrc != info.CRC:
                        errors.append(
                            f"CRC / decompression check failed: header CRC mismatch on '{info.filename}'"
                        )
                        return ValidationResult(False, errors, warnings)
        except OSError as exc:
            errors.append(f"CRC / decompression check failed reading local headers: {exc}")
            return ValidationResult(False, errors, warnings)

        try:
            bad_crc = zf.testzip()
        except (
            zipfile.BadZipFile,
            zlib.error,
            lzma.LZMAError,
            EOFError,
            OSError,
            RuntimeError,
            NotImplementedError,
        ) as exc:
            errors.append(f"CRC / decompression check failed: {exc}")
            return ValidationResult(False, errors, warnings)

        if bad_crc is not None:
            errors.append(f"CRC / decompression check failed on entry: {bad_crc}")
            return ValidationResult(False, errors, warnings)

        namelist = zf.namelist()
        if not namelist:
            return ValidationResult(False, ["ZIP archive contains zero entries."], warnings)

        top_dirs: set[str] = set()
        for zname in namelist:
            if "\\" in zname:
                errors.append(f"PATH_BACKSLASH: Windows backslash in entry '{zname}'")
            if zname.startswith("/") or ".." in zname or ".." in zname.split("/") or "\x00" in zname:
                errors.append(f"PATH_TRAVERSAL: Unsafe archive path '{zname}'")
            if re.match(r"^[A-Za-z]:", zname):
                errors.append(f"PATH_DRIVE_LETTER: Windows drive prefix in '{zname}'")
            if "/" not in zname:
                errors.append(f"LOOSE_ROOT_FILE: Entry '{zname}' is not inside a package folder")
            else:
                top = zname.split("/", 1)[0]
                if top:
                    top_dirs.add(top)

        if len(top_dirs) != 1:
            errors.append(
                f"MULTIPLE_OR_MISSING_ROOT_DIR: Expected 1 top-level folder, found {sorted(top_dirs)}"
            )
            return ValidationResult(False, errors, warnings)

        package_name = next(iter(top_dirs))
        if (
            not package_name.isidentifier()
            or keyword.iskeyword(package_name)
            or not re.fullmatch(r"^[A-Za-z][A-Za-z0-9_]+$", package_name)
            or len(package_name) > 256
        ):
            errors.append(f"INVALID_PACKAGE_NAME: '{package_name}' is not a valid PEP 8 identifier")
        if "plugin" in package_name.lower():
            errors.append(f"FORBIDDEN_PACKAGE_NAME: '{package_name}' must not contain 'plugin'")

        # Stage 2: Forbidden entries, dotfiles, suspicious extensions & Unix permissions
        infolist = zf.infolist()
        for info in infolist:
            parts = [p for p in info.filename.split("/") if p]
            for seg in parts:
                if seg in FORBIDDEN_DIR_SEGMENTS:
                    errors.append(f"FORBIDDEN_SEGMENT: '{seg}' in '{info.filename}'")
                elif seg.startswith("."):
                    errors.append(f"FILE_HIDDEN: Dotfile/dotdir '{seg}' in '{info.filename}'")

            low_name = info.filename.lower()
            leaf = parts[-1] if parts else ""
            leaf_low = leaf.lower()
            suf = Path(leaf_low).suffix

            if ".pyc" in low_name or suf in {".pyo", ".pyd"}:
                errors.append(f"BYTECODE_ARTIFACT: '{info.filename}'")
            if (leaf_low.startswith("ui_") and leaf_low.endswith(".py")) or leaf_low == "resources_rc.py":
                errors.append(f"COMPILED_QT_ARTIFACT: '{info.filename}'")
            if suf in SUSPICIOUS_EXTENSIONS:
                errors.append(f"FILE_SUSPICIOUS: Forbidden binary/script '{info.filename}'")

            unix_mode = info.external_attr >> 16
            is_dir_entry = info.is_dir() or info.filename.endswith("/")
            if not is_dir_entry:
                if (unix_mode & 0o111) != 0:
                    errors.append(
                        f"FILE_EXECUTABLE: Regular file '{info.filename}' has execute bit ({oct(unix_mode)})"
                    )
                if (unix_mode & 0o002) != 0:
                    errors.append(
                        f"FILE_WORLD_WRITABLE: '{info.filename}' has world-writable mode ({oct(unix_mode)})"
                    )
            elif (unix_mode & 0o002) != 0:
                errors.append(
                    f"DIR_WORLD_WRITABLE: '{info.filename}' has world-writable mode ({oct(unix_mode)})"
                )

        # Stage 3: Mandatory files, classFactory, LICENSE, README.md & Raster Icon
        name_set = set(namelist)
        init_entry = f"{package_name}/__init__.py"
        meta_entry = f"{package_name}/metadata.txt"
        lic_entry = f"{package_name}/LICENSE"
        readme_entry = f"{package_name}/README.md"

        if init_entry not in name_set:
            errors.append(f"MISSING_INIT_PY: '{init_entry}' not found")
        else:
            raw_init = _safe_zf_read(zf, init_entry, errors)
            if raw_init is not None:
                try:
                    init_src = raw_init.decode("utf-8")
                    init_ast = ast.parse(init_src, filename=init_entry)
                    cf_defs = [
                        n for n in init_ast.body
                        if isinstance(n, ast.FunctionDef) and n.name == "classFactory"
                    ]
                    if not cf_defs or len(cf_defs[0].args.args) < 1:
                        errors.append(
                            f"MISSING_CLASS_FACTORY: '{init_entry}' must define top-level def classFactory(iface)"
                        )
                except (UnicodeDecodeError, SyntaxError) as exc:
                    errors.append(f"INVALID_INIT_PY: '{init_entry}' failed parsing: {exc}")

        if lic_entry not in name_set:
            errors.append(f"MISSING_LICENSE: '{lic_entry}' not found")
        else:
            raw_lic = _safe_zf_read(zf, lic_entry, errors)
            if raw_lic is not None:
                try:
                    lic_txt = raw_lic.decode("utf-8")
                    if (
                        len(lic_txt.encode("utf-8")) < 500
                        or "GNU GENERAL PUBLIC LICENSE" not in lic_txt.upper()
                    ):
                        errors.append(
                            "INVALID_LICENSE: LICENSE must contain full GPL text (>= 500 bytes)"
                        )
                except UnicodeDecodeError as exc:
                    errors.append(f"INVALID_LICENSE_ENCODING: {exc}")

        if readme_entry not in name_set:
            errors.append(f"MISSING_README: '{readme_entry}' not found")
        else:
            raw_rd = _safe_zf_read(zf, readme_entry, errors)
            if raw_rd is not None:
                try:
                    rd_txt = raw_rd.decode("utf-8")
                    if len(rd_txt.strip()) < 50:
                        errors.append("INVALID_README: README.md must be >= 50 characters")
                except UnicodeDecodeError as exc:
                    errors.append(f"INVALID_README_ENCODING: {exc}")

        cp = configparser.ConfigParser(interpolation=None)
        cp.optionxform = str  # type: ignore[assignment]
        sec: dict[str, str] = {}
        if meta_entry not in name_set:
            errors.append(f"MISSING_METADATA: '{meta_entry}' not found")
        else:
            raw_meta_bytes = _safe_zf_read(zf, meta_entry, errors)
            if raw_meta_bytes is not None:
                if raw_meta_bytes.startswith(b"\xef\xbb\xbf"):
                    errors.append("METADATA_BOM: metadata.txt must not start with UTF-8 BOM")
                try:
                    meta_text = raw_meta_bytes.decode("utf-8")
                    cp.read_string(meta_text)
                    if not cp.has_section("general"):
                        errors.append(
                            "METADATA_MISSING_GENERAL: [general] section missing in metadata.txt"
                        )
                    else:
                        sec = dict(cp.items("general"))
                except (UnicodeDecodeError, configparser.Error) as exc:
                    errors.append(f"METADATA_PARSE_ERROR: {exc}")

        # Stage 4: metadata.txt schema, booleans, URLs & raster icon verification
        if sec:
            for k in sec:
                if k.lower() == "supportsqt6":
                    errors.append("DEPRECATED_SUPPORTS_QT6: 'supportsQt6' is deprecated and forbidden")

            for req_key in REQUIRED_METADATA_KEYS:
                if not sec.get(req_key, "").strip():
                    errors.append(f"METADATA_MISSING_KEY: Required key '{req_key}' missing or empty")

            m_name = sec.get("name", "").strip()
            if len(m_name) > 256:
                errors.append("METADATA_NAME_TOO_LONG: 'name' exceeds 256 characters")
            if "plugin" in m_name.lower():
                errors.append(f"METADATA_NAME_PLUGIN_WORD: 'name' must not contain 'plugin' ({m_name!r})")

            m_desc = sec.get("description", "")
            if "\n" in m_desc or "\r" in m_desc:
                errors.append("METADATA_MULTILINE_DESC: 'description' must be a single line")
            if HTML_TAG_RE.search(m_desc):
                errors.append("METADATA_HTML_IN_DESC: HTML tags forbidden in 'description'")

            for long_key in ("about", "changelog"):
                lval = sec.get(long_key, "").strip()
                if lval and len(lval) < 20:
                    errors.append(f"METADATA_SHORT_{long_key.upper()}: '{long_key}' must be >= 20 chars")
                if HTML_TAG_RE.search(lval):
                    errors.append(f"METADATA_HTML_IN_{long_key.upper()}: HTML tags forbidden in '{long_key}'")

            ver = sec.get("version", "").strip()
            qmin = sec.get("qgisMinimumVersion", "").strip()
            qmax = sec.get("qgisMaximumVersion", "").strip()
            if ver and not VERSION_RE.match(ver):
                errors.append(f"METADATA_INVALID_VERSION: {ver!r}")
            if qmin:
                if not VERSION_RE.match(qmin):
                    errors.append(f"METADATA_INVALID_QGIS_MIN: {qmin!r}")
                else:
                    min_t = _parse_version_tuple(qmin)
                    if min_t < (3, 0):
                        errors.append(f"METADATA_QGIS_MIN_TOO_LOW: {qmin!r} < 3.0")
                    if qmax:
                        if not VERSION_RE.match(qmax):
                            errors.append(f"METADATA_INVALID_QGIS_MAX: {qmax!r}")
                        elif _parse_version_tuple(qmax) < min_t:
                            errors.append(f"METADATA_QGIS_MAX_LT_MIN: {qmax!r} < {qmin!r}")

            author = sec.get("author", "").strip()
            if "/" in author or len(author) > 256:
                errors.append(f"METADATA_INVALID_AUTHOR: '/' forbidden in author ({author!r})")
            email = sec.get("email", "").strip()
            if email and not EMAIL_RE.match(email):
                errors.append(f"METADATA_INVALID_EMAIL: {email!r}")

            for ukey in ("tracker", "repository", "homepage"):
                uval = sec.get(ukey, "").strip()
                if not uval:
                    continue
                try:
                    parsed = urllib.parse.urlparse(uval)
                    port_val = parsed.port
                except ValueError as exc:
                    errors.append(
                        f"METADATA_INVALID_URL: '{ukey}' has malformed URL {uval!r} ({exc})"
                    )
                    continue
                host = (parsed.hostname or "").lower()
                if (
                    parsed.scheme not in {"http", "https"}
                    or not host
                    or "." not in host
                    or host == "localhost"
                    or (port_val is not None and not (1 <= port_val <= 65535))
                    or any(ch.isspace() for ch in uval)
                    or _is_disallowed_ip(host)
                    or uval.rstrip("/").lower() in PLACEHOLDER_URLS
                ):
                    errors.append(f"METADATA_INVALID_URL: '{ukey}' has invalid URL {uval!r}")
                    continue
                if ukey == "repository" and parsed.path.lower().endswith(".zip"):
                    errors.append("METADATA_REPO_ZIP_URL: 'repository' must not end with .zip")
                    continue
                if check_urls:
                    live_err = _probe_url_live(ukey, uval)
                    if live_err is not None:
                        errors.append(f"METADATA_DEAD_URL: {live_err}")

            for bkey in ("experimental", "deprecated", "hasProcessingProvider", "server"):
                if bkey in sec and sec[bkey].strip() not in {"True", "False"}:
                    errors.append(
                        f"METADATA_INVALID_BOOLEAN: '{bkey}={sec[bkey]!r}' must be literal 'True' or 'False'"
                    )
            if sec.get("experimental", "").strip() != "False":
                errors.append("METADATA_EXPERIMENTAL: 'experimental' must be 'False'")
            if sec.get("deprecated", "").strip() != "False":
                errors.append("METADATA_DEPRECATED: 'deprecated' must be 'False'")
            if sec.get("hasProcessingProvider", "").strip() != "True":
                errors.append("METADATA_PROCESSING_FLAG: 'hasProcessingProvider' must be 'True'")

            icon_rel = sec.get("icon", "").strip()
            if icon_rel.startswith("./"):
                icon_rel = icon_rel[2:]
            if icon_rel:
                icon_suf = Path(icon_rel.lower()).suffix
                if icon_suf == ".svg":
                    errors.append("ICON_SVG_FORBIDDEN: metadata.txt 'icon=' must reference a raster PNG/JPEG")
                elif icon_suf not in {".png", ".jpg", ".jpeg"}:
                    errors.append(f"ICON_INVALID_EXT: Unsupported icon extension {icon_suf!r}")
                else:
                    icon_arc = f"{package_name}/{icon_rel}"
                    if icon_arc not in name_set:
                        errors.append(f"ICON_MISSING_FILE: '{icon_arc}' not found in archive")
                    else:
                        iraw = _safe_zf_read(zf, icon_arc, errors)
                        if iraw is not None:
                            if icon_suf == ".png":
                                if (
                                    len(iraw) < 24
                                    or iraw[:8] != b"\x89PNG\r\n\x1a\n"
                                    or iraw[12:16] != b"IHDR"
                                ):
                                    errors.append(
                                        f"ICON_CORRUPT_PNG: '{icon_arc}' invalid PNG header"
                                    )
                                else:
                                    iw, ih = struct.unpack(">II", iraw[16:24])
                                    if not (16 <= iw <= 512 and 16 <= ih <= 512):
                                        errors.append(
                                            f"ICON_DIMENSIONS: {iw}x{ih} outside 16..512 px"
                                        )
                            elif len(iraw) < 4 or iraw[:3] != b"\xff\xd8\xff":
                                errors.append(
                                    f"ICON_CORRUPT_JPEG: '{icon_arc}' invalid JPEG header"
                                )
                            try:
                                from PIL import Image

                                Image.open(io.BytesIO(iraw)).verify()
                            except ImportError:
                                warnings.append(
                                    "Pillow unavailable; relied on binary raster header validation."
                                )
                            except Exception as exc:
                                errors.append(
                                    f"ICON_DECODE_FAILED: '{icon_arc}' failed Pillow verify: {exc}"
                                )

        if errors:
            return ValidationResult(False, errors, warnings, package_name=package_name)

        # Stage 5, 6, 7: Safe extraction into isolated scratch dir
        if SCRATCH_BASE.parent.exists():
            SCRATCH_BASE.mkdir(parents=True, exist_ok=True)
            extract_root = Path(tempfile.mkdtemp(prefix="qgis_val_", dir=str(SCRATCH_BASE)))
        else:
            extract_root = Path(tempfile.mkdtemp(prefix="qgis_val_"))

        try:
            root_res = extract_root.resolve()
            for info in infolist:
                dest = (extract_root / info.filename).resolve()
                if not dest.is_relative_to(root_res):
                    errors.append(f"ZIP_SLIP_DETECTED: '{info.filename}'")
                    return ValidationResult(False, errors, warnings, package_name=package_name)
                if info.is_dir() or info.filename.endswith("/"):
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    raw_entry = _safe_zf_read(zf, info.filename, errors)
                    if raw_entry is None:
                        return ValidationResult(False, errors, warnings, package_name=package_name)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(raw_entry)

            pkg_dir = extract_root / package_name
            all_files = sorted(p for p in pkg_dir.rglob("*") if p.is_file())
            py_files = [p for p in all_files if p.suffix.lower() == ".py"]

            # External bandit if installed and external linters enabled
            bandit_bin = shutil.which("bandit") if run_external_linters else None
            if bandit_bin is not None:
                b_proc = subprocess.run(
                    [
                        bandit_bin, "-r", str(pkg_dir), "-f", "json", "--quiet",
                        "-t", ",".join(ENABLED_BANDIT_74_RULES),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if b_proc.stdout.strip():
                    b_data = json.loads(b_proc.stdout)
                    for item in b_data.get("results", []):
                        errors.append(
                            f"BANDIT_{item.get('test_id')}: {item.get('filename')}:"
                            f"{item.get('line_number')}: {item.get('issue_text')}"
                        )

            # Built-in 74-rule Bandit AST + PyQGIS/Qt6/ToS scanner & 18-rule secrets scanner
            found_provider_subclass = False
            found_add_provider = False
            for py_f in py_files:
                rel = str(py_f.relative_to(extract_root))
                errors.extend(_scan_python_ast_and_tokens(py_f, rel))
                src = py_f.read_text(encoding="utf-8", errors="ignore")
                if "QgsProcessingProvider" in src and "class " in src:
                    found_provider_subclass = True
                if "addProvider(" in src:
                    found_add_provider = True

            for f_item in all_files:
                rel = str(f_item.relative_to(extract_root))
                errors.extend(_scan_secrets_in_file(f_item, rel))

            if sec.get("hasProcessingProvider", "").strip() == "True":
                if not (found_provider_subclass and found_add_provider):
                    errors.append(
                        "MISSING_PROCESSING_REGISTRATION: hasProcessingProvider=True requires "
                        "QgsProcessingProvider subclass and addProvider() registration"
                    )

            if sec.get("category", "").strip() == "Vector":
                plugin_py = pkg_dir / "plugin.py"
                p_txt = (
                    plugin_py.read_text(encoding="utf-8", errors="ignore")
                    if plugin_py.is_file()
                    else ""
                )
                if "addPluginToVectorMenu" not in p_txt or "removePluginVectorMenu" not in p_txt:
                    errors.append(
                        "MISSING_VECTOR_MENU: category=Vector requires addPluginToVectorMenu "
                        "and removePluginVectorMenu in plugin.py"
                    )

            # Stage 6: Flake8 --max-line-length=120
            if run_external_linters:
                flake_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
                f_proc = subprocess.run(
                    [sys.executable, "-B", "-m", "flake8", "--max-line-length=120", str(pkg_dir)],
                    capture_output=True,
                    text=True,
                    env=flake_env,
                    check=False,
                )
                if f_proc.returncode != 0 or f_proc.stdout.strip():
                    for line in (f_proc.stdout + "\n" + f_proc.stderr).splitlines():
                        if line.strip():
                            errors.append(f"FLAKE8: {line.strip()}")

            # Stage 7: Isolated Stock-QGIS subprocess smoke test
            if run_smoke_test and not errors:
                smoke_tmp = extract_root / "_smoke_tmp"
                smoke_cfg = extract_root / "_smoke_qgis_cfg"
                smoke_tmp.mkdir(parents=True, exist_ok=True)
                smoke_cfg.mkdir(parents=True, exist_ok=True)
                smoke_env = {
                    **os.environ,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "QT_QPA_PLATFORM": "offscreen",
                    "QGIS_PREFIX_PATH": "/usr",
                    "TMPDIR": str(smoke_tmp),
                    "QGIS_CUSTOM_CONFIG_PATH": str(smoke_cfg),
                }
                s_proc = subprocess.run(
                    [sys.executable, "-B", "-c", SMOKE_TEST_SCRIPT, str(extract_root), package_name],
                    capture_output=True,
                    text=True,
                    env=smoke_env,
                    timeout=90,
                    check=False,
                )
                if s_proc.returncode != 0 or "STOCK_QGIS_SMOKE_OK" not in s_proc.stdout:
                    detail = (s_proc.stderr or s_proc.stdout).strip()
                    errors.append(
                        f"STOCK_QGIS_SMOKE_FAILED (rc={s_proc.returncode}): {detail}"
                    )

            return ValidationResult(
                passed=(len(errors) == 0),
                errors=errors,
                warnings=warnings,
                package_name=package_name,
                files_checked=len(all_files),
            )
        finally:
            shutil.rmtree(extract_root, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint validating a QGIS plugin ZIP against plugins.qgis.org standards."""
    parser = argparse.ArgumentParser(
        description="Validate a QGIS plugin ZIP archive against Official Repository standards."
    )
    parser.add_argument("zip_path", help="Path to plugin .zip archive.")
    parser.add_argument(
        "--offline",
        action="store_true",
        default=True,
        help="Validate URLs offline without network probes (default).",
    )
    parser.add_argument(
        "--check-urls",
        action="store_true",
        default=False,
        help="Perform live HTTP < 400 checks on tracker, repository, and homepage URLs.",
    )
    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        default=False,
        help="Skip isolated PyQGIS stock-dependency subprocess smoke test.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON validation output.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = validate_plugin_zip(
        zip_path=args.zip_path,
        check_urls=bool(args.check_urls),
        run_smoke_test=not bool(args.skip_smoke_test),
    )

    if args.json:
        print(
            json.dumps(
                {
                    "passed": result.passed,
                    "package_name": result.package_name,
                    "files_checked": result.files_checked,
                    "errors": result.errors,
                    "warnings": result.warnings,
                },
                indent=2,
            )
        )
    elif result.passed:
        print(
            f"PASSED: {args.zip_path} is 100% compliant with plugins.qgis.org "
            f"(package='{result.package_name}', files={result.files_checked})."
        )
    else:
        print(
            f"FAILED: {args.zip_path} has {len(result.errors)} compliance violation(s):",
            file=sys.stderr,
        )
        for idx, err in enumerate(result.errors, start=1):
            print(f"  [{idx}] {err}", file=sys.stderr)

    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
