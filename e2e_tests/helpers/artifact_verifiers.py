"""Physical output verifiers (GPKG, Vector PDF, SVG, PNG, HTML5, ZIP) and Bandit-74/Qt AST scanner."""

from __future__ import annotations

import ast
import os
import re
import sqlite3
import zipfile
import zlib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image

from e2e_tests.conftest import ensure_qgis_app


def verify_gpkg(
    gpkg_path: Path, expected_min_layers: int = 5, require_embedded_styles: bool = True
) -> dict[str, Any]:
    """Verify OGR spatial layers and SQLite layer_styles embedded QML inside a GeoPackage."""
    ensure_qgis_app()
    from osgeo import ogr
    from qgis.PyQt.QtXml import QDomDocument

    assert gpkg_path.is_file(), f"GeoPackage missing: {gpkg_path}"
    assert gpkg_path.stat().st_size > 4096, f"GeoPackage suspiciously small: {gpkg_path}"

    ds = ogr.Open(str(gpkg_path), 0)
    assert ds is not None, f"OGR failed to open GeoPackage: {gpkg_path}"
    layers_info: dict[str, dict[str, Any]] = {}
    total_features = 0
    for i in range(ds.GetLayerCount()):
        lyr = ds.GetLayerByIndex(i)
        name = lyr.GetName()
        if name == "layer_styles":
            continue
        fc = int(lyr.GetFeatureCount())
        total_features += fc
        srs = lyr.GetSpatialRef()
        layers_info[name] = {
            "feature_count": fc,
            "geom_type": int(lyr.GetGeomType()),
            "srs_wkt": srs.ExportToWkt() if srs is not None else "",
        }
    ds = None

    assert len(layers_info) >= expected_min_layers, (
        f"Expected >= {expected_min_layers} spatial layers in {gpkg_path}, got {list(layers_info)}"
    )
    assert total_features > 0, f"Zero spatial features across all layers in {gpkg_path}"

    styles_count = 0
    conn = sqlite3.connect(f"file:{gpkg_path}?mode=ro", uri=True)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if require_embedded_styles:
            assert "layer_styles" in tables, (
                f"Expected embedded QGIS 'layer_styles' table in {gpkg_path}, tables={tables}"
            )
            rows = conn.execute(
                "SELECT f_table_name, styleName, useAsDefault, styleQML FROM layer_styles"
            ).fetchall()
            assert len(rows) >= 1, "layer_styles table is empty"
            styles_count = len(rows)
            assert any(bool(r[2]) for r in rows), "No style marked useAsDefault=1 in layer_styles"
            valid_qml_found = False
            for _, _, _, qml_str in rows:
                if not qml_str:
                    continue
                doc = QDomDocument()
                ok = doc.setContent(str(qml_str))
                ok_flag = ok[0] if isinstance(ok, tuple) else bool(ok)
                if ok_flag and doc.elementsByTagName("renderer-v2").count() >= 1:
                    valid_qml_found = True
            assert valid_qml_found, "No valid <renderer-v2> QML XML found in layer_styles"
    finally:
        conn.close()

    return {
        "layers": layers_info,
        "total_features": total_features,
        "styles_count": styles_count,
    }


_PDF_STREAM_RE = re.compile(rb"stream(?:\r\n|\n)(.*?)(?:\r\n|\n)?endstream", re.DOTALL)
_PDF_VEC_OP_RE = re.compile(
    rb"(?:^|\s)-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?\s+(?:m|l|re)\b"
)
_PDF_IMG_DICT_RE = re.compile(rb"<<[^>]*?/Subtype\s*/Image[^>]*?>>", re.DOTALL)


def verify_vector_pdf(
    pdf_path: Path,
    min_size_bytes: int = 1500,
    full_page_px: Optional[tuple[int, int]] = None,
) -> dict[str, Any]:
    """Verify PDF header/EOF, decompressed vector path operators, fonts, and zero full-page rasterization."""
    assert pdf_path.is_file(), f"PDF file missing: {pdf_path}"
    raw = pdf_path.read_bytes()
    assert len(raw) >= min_size_bytes, (
        f"PDF too small ({len(raw)} < {min_size_bytes} bytes): {pdf_path}"
    )
    assert raw[:5] == b"%PDF-", f"Invalid PDF header in {pdf_path}"
    assert b"%%EOF" in raw[-2048:], f"Missing %%EOF trailer in {pdf_path}"

    decompressed_chunks: list[bytes] = []
    vector_op_count = 0
    for m in _PDF_STREAM_RE.finditer(raw):
        s_bytes = m.group(1)
        decoded: Optional[bytes] = None
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                decoded = zlib.decompress(s_bytes, wbits)
                break
            except Exception:
                try:
                    decoded = zlib.decompress(s_bytes.strip(), wbits)
                    break
                except Exception:
                    pass
        chunk = decoded if decoded is not None else s_bytes
        decompressed_chunks.append(chunk)
        vector_op_count += len(_PDF_VEC_OP_RE.findall(chunk))

    assert vector_op_count >= 10, (
        f"Expected >= 10 vector path operators in PDF streams, found {vector_op_count}"
    )
    font_count = raw.count(b"/Font")
    assert font_count >= 1, f"Expected >= 1 /Font dictionary in vector PDF {pdf_path}"

    image_dims: list[tuple[int, int]] = []
    for im_m in _PDF_IMG_DICT_RE.finditer(raw):
        dbytes = im_m.group(0)
        wm = re.search(rb"/Width\s+(\d+)", dbytes)
        hm = re.search(rb"/Height\s+(\d+)", dbytes)
        if wm and hm:
            image_dims.append((int(wm.group(1)), int(hm.group(1))))

    if full_page_px is not None:
        exp_w, exp_h = full_page_px
        for w, h in image_dims:
            is_full_raster = (abs(w - exp_w) <= 8 and abs(h - exp_h) <= 8) or (
                abs(w - exp_h) <= 8 and abs(h - exp_w) <= 8
            )
            assert not is_full_raster, (
                f"PDF contains full-page raster image ({w}x{h} ~ {exp_w}x{exp_h}); "
                "rasterizeWholeImage=False was violated!"
            )

    return {
        "size_bytes": len(raw),
        "vector_op_count": vector_op_count,
        "font_count": font_count,
        "image_dims": image_dims,
        "decompressed_bytes": sum(len(c) for c in decompressed_chunks),
    }


def verify_svg(
    svg_path: Path,
    min_primitives: int = 3,
    forbidden_phrases: tuple[str, ...] = ("QtCharts is not available",),
) -> dict[str, Any]:
    """Verify well-formed XML <svg>, vector primitive counts, and absence of fallback warning text."""
    ensure_qgis_app()
    from qgis.PyQt.QtXml import QDomDocument

    assert svg_path.is_file(), f"SVG file missing: {svg_path}"
    svg_text = svg_path.read_text(encoding="utf-8")
    low_text = svg_text.lower()
    for phrase in forbidden_phrases:
        assert phrase.lower() not in low_text, (
            f"Forbidden fallback phrase '{phrase}' found in {svg_path}"
        )

    doc = QDomDocument()
    res = doc.setContent(svg_text)
    if isinstance(res, tuple):
        ok, err_msg, err_line, err_col = res[0], res[1], res[2], res[3]
    else:
        ok, err_msg, err_line, err_col = bool(res), "", 0, 0
    assert ok, f"Invalid XML in SVG {svg_path}: {err_msg} (line {err_line}, col {err_col})"

    root_tag = doc.documentElement().tagName().lower()
    assert root_tag in ("svg", "svg:svg"), f"Unexpected SVG root element <{root_tag}>"

    primitive_tags = ("path", "polyline", "polygon", "line", "rect", "circle", "ellipse", "text")
    counts: dict[str, int] = {}
    for tag in primitive_tags:
        counts[tag] = doc.elementsByTagName(tag).count()
    total_primitives = sum(counts.values())
    assert total_primitives >= min_primitives, (
        f"Expected >= {min_primitives} SVG vector primitives in {svg_path}, got {total_primitives}"
    )

    text_nodes = doc.elementsByTagName("text")
    extracted_texts = [text_nodes.at(i).toElement().text() for i in range(text_nodes.count())]
    glyph_comments = [
        c.strip() for c in re.findall(r"<!--\s*([^\n<>]{1,80}?)\s*-->", svg_text) if c.strip()
    ]
    extracted_texts.extend(glyph_comments)
    text_content = "\n".join(extracted_texts)

    path_nodes = doc.elementsByTagName("path")
    path_ds = [path_nodes.at(i).toElement().attribute("d") for i in range(path_nodes.count())]
    poly_nodes = doc.elementsByTagName("polyline")
    poly_pts = [
        poly_nodes.at(i).toElement().attribute("points") for i in range(poly_nodes.count())
    ]

    return {
        "primitive_count": total_primitives,
        "counts_by_tag": counts,
        "text_elements": extracted_texts,
        "text_content": text_content,
        "raw_text": svg_text,
        "path_d_list": path_ds,
        "polyline_points_list": poly_pts,
    }


def verify_png(
    png_path: Path,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    px_tolerance: int = 3,
    min_rgb_std: float = 2.0,
) -> dict[str, Any]:
    """Verify PNG magic bytes, QImage/Pillow readability, dimensions, and non-blank RGB variance."""
    ensure_qgis_app()
    from qgis.PyQt.QtGui import QImage

    assert png_path.is_file(), f"PNG file missing: {png_path}"
    head = png_path.read_bytes()[:8]
    assert head == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic header in {png_path}"

    qimg = QImage(str(png_path))
    assert not qimg.isNull(), f"QImage failed to decode {png_path}"

    with Image.open(png_path) as pil_im:
        rgb_im = pil_im.convert("RGB")
        arr = np.asarray(rgb_im, dtype=np.float32)

    w, h = int(qimg.width()), int(qimg.height())
    if expected_width is not None:
        assert abs(w - expected_width) <= px_tolerance, (
            f"PNG width {w} != expected {expected_width} (±{px_tolerance}) for {png_path}"
        )
    if expected_height is not None:
        assert abs(h - expected_height) <= px_tolerance, (
            f"PNG height {h} != expected {expected_height} (±{px_tolerance}) for {png_path}"
        )

    rgb_std = float(arr.std())
    assert rgb_std >= min_rgb_std, (
        f"PNG appears blank/flat (RGB std {rgb_std:.3f} < {min_rgb_std}) in {png_path}"
    )
    flat_pixels = arr.reshape(-1, 3).astype(np.uint8)
    distinct_colors = int(len(np.unique(flat_pixels[:: max(1, len(flat_pixels) // 5000)], axis=0)))
    assert distinct_colors >= 4, f"Too few distinct colors ({distinct_colors}) in {png_path}"

    return {
        "width": w,
        "height": h,
        "rgb_std": rgb_std,
        "mean_luminance": float(
            0.2126 * arr[:, :, 0].mean()
            + 0.7152 * arr[:, :, 1].mean()
            + 0.0722 * arr[:, :, 2].mean()
        ),
        "distinct_colors": distinct_colors,
    }


class _OfflineHtmlAssetInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.external_urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        checked: list[str] = []
        if tag_l in ("script", "img", "iframe", "embed", "source"):
            checked.append(attr_map.get("src", ""))
        elif tag_l == "link":
            rel = attr_map.get("rel", "").lower()
            if "stylesheet" in rel or "icon" in rel or "preload" in rel or not rel:
                checked.append(attr_map.get("href", ""))
        elif tag_l == "object":
            checked.append(attr_map.get("data", ""))
        for url in checked:
            u = url.strip().lower()
            if u.startswith(("http://", "https://", "//")):
                self.external_urls.append(url)


def verify_html_report(html_path: Path, min_inline_svgs: int = 1) -> dict[str, Any]:
    """Verify UTF-8 offline HTML5 report with well-formed inline <svg> diagnostics and zero CDN links."""
    ensure_qgis_app()
    from qgis.PyQt.QtXml import QDomDocument

    assert html_path.is_file(), f"HTML report missing: {html_path}"
    text = html_path.read_bytes().decode("utf-8")
    low = text.lower()
    assert "<!doctype html>" in low, f"Missing <!DOCTYPE html> in {html_path}"
    assert "<html" in low and "</html>" in low, f"Incomplete <html> document in {html_path}"
    assert "qtcharts is not available" not in low, "Forbidden QtCharts fallback warning in HTML"

    svg_blocks = re.findall(r"<svg\b.*?</svg>", text, flags=re.IGNORECASE | re.DOTALL)
    assert len(svg_blocks) >= min_inline_svgs, (
        f"Expected >= {min_inline_svgs} inline <svg> blocks in {html_path}, found {len(svg_blocks)}"
    )
    for idx, blk in enumerate(svg_blocks):
        doc = QDomDocument()
        res = doc.setContent(blk)
        ok = res[0] if isinstance(res, tuple) else bool(res)
        assert ok, f"Malformed inline <svg> #{idx} in {html_path}"

    parser = _OfflineHtmlAssetInspector()
    parser.feed(text)
    css_imports = re.findall(
        r"@import\s+(?:url\()?['\"]?(https?://[^'\")\s]+)", text, flags=re.IGNORECASE
    )
    external_all = parser.external_urls + css_imports
    assert external_all == [], (
        f"HTML5 report is not offline self-contained; found external URLs: {external_all}"
    )

    return {
        "size_bytes": len(text.encode("utf-8")),
        "svg_count": len(svg_blocks),
        "text": text,
    }


def verify_plugin_zip(
    zip_path: Path,
    expected_root: str = "environmental_data_interpolator",
    max_bytes: int = 25_000_000,
) -> dict[str, Any]:
    """Verify plugins.qgis.org ZIP archive structure, size, permissions, and mandatory files."""
    assert zip_path.is_file(), f"Plugin ZIP missing: {zip_path}"
    size_bytes = zip_path.stat().st_size
    assert 0 < size_bytes <= max_bytes, (
        f"ZIP size {size_bytes} outside (0, {max_bytes}] bytes"
    )
    assert expected_root.isidentifier(), f"Root '{expected_root}' is not a PEP 8 identifier"

    forbidden_segments = {
        "__pycache__",
        ".git",
        "__MACOSX",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "tests",
        "e2e_tests",
    }
    forbidden_suffixes = (
        ".pyc",
        ".pyo",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".bat",
        ".sh",
        ".ps1",
        ".cmd",
    )
    forbidden_filenames = {".gitignore", ".gitattributes", ".DS_Store"}

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_crc = zf.testzip()
        assert bad_crc is None, f"Corrupt ZIP entry CRC: {bad_crc}"
        infos = zf.infolist()
        assert len(infos) >= 10, f"Too few entries in plugin ZIP: {len(infos)}"
        names = set(zf.namelist())

        for zinfo in infos:
            fn = zinfo.filename
            assert "\\" not in fn, f"Backslash path separator in ZIP: {fn}"
            assert not fn.startswith("/") and ".." not in fn.split("/"), (
                f"Unsafe path traversal in ZIP: {fn}"
            )
            assert fn.startswith(f"{expected_root}/"), (
                f"ZIP entry '{fn}' outside single root '{expected_root}/'"
            )
            parts = [p for p in fn.split("/") if p]
            for seg in parts[1:]:
                assert seg not in forbidden_segments, f"Forbidden directory/segment '{seg}' in {fn}"
            base = parts[-1] if parts else ""
            assert base not in forbidden_filenames, f"Forbidden file '{base}' in {fn}"
            if not zinfo.is_dir():
                assert not fn.lower().endswith(forbidden_suffixes), (
                    f"Forbidden file extension in ZIP: {fn}"
                )
                mode = (zinfo.external_attr >> 16) & 0o777
                assert (mode & 0o111) == 0, (
                    f"Executable bit set (mode={oct(mode)}) on regular file '{fn}'"
                )
                if mode != 0:
                    assert mode == 0o644, f"Expected 0644 mode on '{fn}', got {oct(mode)}"
            else:
                mode = (zinfo.external_attr >> 16) & 0o777
                assert mode in (0o755, 0), f"Expected 0755 mode on dir '{fn}', got {oct(mode)}"

        mandatory = {
            f"{expected_root}/__init__.py",
            f"{expected_root}/metadata.txt",
            f"{expected_root}/LICENSE",
            f"{expected_root}/README.md",
        }
        missing = mandatory - names
        assert not missing, f"Missing mandatory files in plugin ZIP: {sorted(missing)}"

    return {"size_bytes": size_bytes, "entry_count": len(infos)}


_UNSCOPED_QT5_ATTRS: dict[str, set[str]] = {
    "Qt": {
        "AlignLeft",
        "AlignRight",
        "AlignHCenter",
        "AlignVCenter",
        "AlignCenter",
        "KeepAspectRatio",
        "IgnoreAspectRatio",
        "SmoothTransformation",
        "LeftDockWidgetArea",
        "RightDockWidgetArea",
        "TopDockWidgetArea",
        "BottomDockWidgetArea",
        "Horizontal",
        "Vertical",
        "NoPen",
        "SolidLine",
        "DashLine",
        "DotLine",
        "NoBrush",
        "SolidPattern",
        "UserRole",
        "DisplayRole",
        "Checked",
        "Unchecked",
    },
    "QPainter": {"Antialiasing", "TextAntialiasing", "SmoothPixmapTransform"},
}


def _body_is_only_pass_or_continue(body: list[ast.stmt]) -> Optional[str]:
    stmts = [
        s
        for s in body
        if not (isinstance(s, ast.Expr) and isinstance(getattr(s, "value", None), ast.Constant))
    ]
    if len(stmts) == 1:
        if isinstance(stmts[0], ast.Pass):
            return "B110"
        if isinstance(stmts[0], ast.Continue):
            return "B112"
    return None


def audit_python_tree_bandit_74_and_qt_hygiene(root_dir: Path) -> list[str]:
    """AST scanner enforcing plugins.qgis.org Bandit-74 security rules & Qt5/Qt6 hygiene."""
    violations: list[str] = []
    py_files = sorted(root_dir.rglob("*.py"))
    assert len(py_files) >= 1, f"No Python files found under {root_dir}"

    banned_import_prefixes = (
        ("urllib.request", "B310"),
        ("pickle", "B403"),
        ("cPickle", "B403"),
        ("dill", "B403"),
        ("shelve", "B403"),
        ("marshal", "B403"),
        ("xml.etree", "B405"),
        ("xml.dom", "B408"),
        ("xml.sax", "B406"),
        ("xml.parsers.expat", "B407"),
        ("subprocess", "B404"),
        ("PyQt5", "QGS103_DIRECT_PYQT5"),
        ("PyQt6", "QGS103_DIRECT_PYQT6"),
        ("qgis.PyQt.QtChart", "BROKEN_QTCHART_IMPORT"),
    )

    for py_path in py_files:
        rel = py_path.relative_to(root_dir)
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))

        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            if isinstance(node, ast.Assert):
                violations.append(f"{rel}:{line}: B101 assert statement used in production code")

            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for pref, code in banned_import_prefixes:
                        if alias.name == pref or alias.name.startswith(pref + "."):
                            violations.append(f"{rel}:{line}: {code} forbidden import '{alias.name}'")

            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for pref, code in banned_import_prefixes:
                    if mod == pref or mod.startswith(pref + "."):
                        violations.append(f"{rel}:{line}: {code} forbidden from-import '{mod}'")
                if mod == "urllib" and any(a.name == "request" for a in node.names):
                    violations.append(f"{rel}:{line}: B310 forbidden 'from urllib import request'")
                if mod == "qgis.PyQt.QtWidgets" and any(a.name == "QAction" for a in node.names):
                    violations.append(
                        f"{rel}:{line}: V14 QAction imported from QtWidgets instead of QtGui"
                    )

            elif isinstance(node, ast.ExceptHandler):
                broad = False
                if node.type is None:
                    broad = True
                elif isinstance(node.type, ast.Name) and node.type.id in (
                    "Exception",
                    "BaseException",
                ):
                    broad = True
                elif isinstance(node.type, ast.Tuple) and any(
                    isinstance(el, ast.Name) and el.id in ("Exception", "BaseException")
                    for el in node.type.elts
                ):
                    broad = True
                if broad:
                    b_code = _body_is_only_pass_or_continue(node.body)
                    if b_code is not None:
                        violations.append(
                            f"{rel}:{line}: {b_code} silent broad try/except/{b_code}"
                        )

            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                sval = node.value
                if sval in ("/tmp", "/var/tmp", "/dev/shm") or sval.startswith(  # noqa: S108
                    ("/tmp/", "/var/tmp/", "/dev/shm/")  # noqa: S108
                ):
                    violations.append(
                        f"{rel}:{line}: B108 hardcoded temporary path '{sval}'"
                    )

            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in ("exec", "eval"):
                    violations.append(f"{rel}:{line}: B102/B307 builtin '{func.id}()' call")
                elif isinstance(func, ast.Attribute):
                    if func.attr in ("urlopen", "urlretrieve"):
                        violations.append(f"{rel}:{line}: B310 '{func.attr}()' network call")
                    elif func.attr == "processEvents":
                        violations.append(
                            f"{rel}:{line}: F17 forbidden 'processEvents()' UI-freeze call"
                        )
                    elif func.attr == "exec_":
                        violations.append(
                            f"{rel}:{line}: QT6_COMPAT deprecated '.exec_()' call"
                        )
                    elif (
                        isinstance(func.value, ast.Name)
                        and func.value.id == "os"
                        and func.attr in ("system", "popen")
                    ):
                        violations.append(f"{rel}:{line}: B605 os.{func.attr}() call")
                for kw in node.keywords:
                    if (
                        kw.arg == "verify"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                    ):
                        violations.append(f"{rel}:{line}: B501 TLS verify=False disabled")

            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                unscoped_set = _UNSCOPED_QT5_ATTRS.get(node.value.id)
                if unscoped_set and node.attr in unscoped_set:
                    violations.append(
                        f"{rel}:{line}: QT6_ENUM unscoped '{node.value.id}.{node.attr}'"
                    )

    return violations


def build_isolated_subprocess_env(
    scratch_dir: Path,
    extra_pythonpath: Optional[Sequence[str]] = None,
    include_workspace: bool = True,
) -> dict[str, str]:
    """Create a 100% isolated headless PyQGIS environment dict inside scratch_dir (zero /tmp writes)."""
    sub_tmp = scratch_dir / "sub_tmp"
    sub_qgis = scratch_dir / "sub_qgis_cfg"
    sub_xdg_cfg = scratch_dir / "sub_xdg_cfg"
    sub_xdg_cache = scratch_dir / "sub_xdg_cache"
    sub_mpl = scratch_dir / "sub_mpl_cfg"
    sub_runtime = scratch_dir / "sub_xdg_runtime"

    for d in (sub_tmp, sub_qgis, sub_xdg_cfg, sub_xdg_cache, sub_mpl, sub_runtime):
        d.mkdir(parents=True, exist_ok=True)
    os.chmod(sub_runtime, 0o700)

    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QGIS_PREFIX_PATH"] = "/usr"
    env["XDG_RUNTIME_DIR"] = str(sub_runtime)
    env["TMPDIR"] = str(sub_tmp)
    env["TMP"] = str(sub_tmp)
    env["TEMP"] = str(sub_tmp)
    env["QGIS_CUSTOM_CONFIG_PATH"] = str(sub_qgis)
    env["XDG_CONFIG_HOME"] = str(sub_xdg_cfg)
    env["XDG_CACHE_HOME"] = str(sub_xdg_cache)
    env["MPLCONFIGDIR"] = str(sub_mpl)

    ws_resolved = Path(__file__).resolve().parents[2].resolve()
    raw_candidates: list[str] = []
    if extra_pythonpath:
        raw_candidates.extend(str(p) for p in extra_pythonpath if p)
    for p in env.get("PYTHONPATH", "").split(os.pathsep):
        if p and (include_workspace or Path(p).resolve() != ws_resolved):
            raw_candidates.append(p)
    if include_workspace:
        raw_candidates.append(str(ws_resolved))

    py_paths: list[str] = []
    seen_resolved: set[Path] = set()
    for candidate in raw_candidates:
        resolved = Path(candidate).resolve()
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            py_paths.append(str(resolved))
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    return env
