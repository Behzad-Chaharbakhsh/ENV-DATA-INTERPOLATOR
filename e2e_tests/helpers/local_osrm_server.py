"""Ephemeral 127.0.0.1 HTTP OSRM API v1 server (/route/v1 & /match/v1) for zero-mock network E2E testing."""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional, Sequence
from urllib.parse import parse_qs, urlsplit

from e2e_tests.conftest import ensure_qgis_app


def _wgs84_distance_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Thread-safe pure-Python WGS84 ellipsoidal distance (Bowring/Gauss-mid-latitude, <1 mm error <50 km)."""
    a = 6378137.0
    e2 = 0.0066943799901413165
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    dphi = phi2 - phi1
    dlam = math.radians(float(lon2) - float(lon1))
    phi_m = 0.5 * (phi1 + phi2)
    sin_m = math.sin(phi_m)
    denom = math.sqrt(1.0 - e2 * sin_m * sin_m)
    m_rad = a * (1.0 - e2) / (denom * denom * denom)
    n_rad = a / denom
    dn = m_rad * dphi
    de = n_rad * math.cos(phi_m) * dlam
    return math.hypot(de, dn)


_OSRM_PATH_RE = re.compile(
    r"^/(?:(?P<prefix>routed-(?:foot|bike|car))/)?"
    r"(?P<endpoint>route|match)/v1/"
    r"(?P<profile>driving|walking|cycling|foot|bike|car)/"
    r"(?P<coords>[^?]+)$"
)

_PROFILE_SPEEDS_MPS: dict[str, float] = {
    "routed-foot": 1.4,
    "walking": 1.4,
    "foot": 1.4,
    "routed-bike": 4.5,
    "cycling": 4.5,
    "bike": 4.5,
    "routed-car": 11.0,
    "driving": 11.0,
    "car": 11.0,
}


def encode_polyline(coords_lon_lat: Sequence[tuple[float, float]], precision: int = 5) -> str:
    """Encode [(lon, lat), ...] into Google Polyline5 or Polyline6 string (lat, lon order per spec)."""
    factor = 10**precision
    output: list[str] = []
    prev_lat = 0
    prev_lon = 0

    def _encode_signed(val: int) -> None:
        v = ~(val << 1) if val < 0 else (val << 1)
        while v >= 0x20:
            output.append(chr((0x20 | (v & 0x1F)) + 63))
            v >>= 5
        output.append(chr(v + 63))

    for lon, lat in coords_lon_lat:
        ilat = int(round(float(lat) * factor))
        ilon = int(round(float(lon) * factor))
        _encode_signed(ilat - prev_lat)
        _encode_signed(ilon - prev_lon)
        prev_lat = ilat
        prev_lon = ilon
    return "".join(output)


@dataclass
class RecordedOsrmRequest:
    method: str
    raw_path: str
    endpoint: str
    profile_prefix: str
    osrm_profile: str
    coordinates: list[tuple[float, float]]
    query_params: dict[str, list[str]]
    headers: dict[str, str]
    user_agent: str


def _default_manhattan_dogleg(
    coords: Sequence[tuple[float, float]],
) -> tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]:
    """Build deterministic Manhattan street dogleg vertices between consecutive anchors."""
    if len(coords) < 2:
        pts = list(coords)
        return pts, [pts]

    all_vertices: list[tuple[float, float]] = [coords[0]]
    per_leg_vertices: list[list[tuple[float, float]]] = []
    for i in range(len(coords) - 1):
        lon1, lat1 = coords[i]
        lon2, lat2 = coords[i + 1]
        corner = (lon2, lat1)
        leg_pts: list[tuple[float, float]] = [(lon1, lat1)]
        if abs(lon2 - lon1) > 1e-9 and abs(lat2 - lat1) > 1e-9:
            # Subdivide horizontal and vertical legs for realistic street geometry
            mid_h = ((lon1 + lon2) * 0.5, lat1)
            mid_v = (lon2, (lat1 + lat2) * 0.5)
            leg_pts.extend([mid_h, corner, mid_v, (lon2, lat2)])
        else:
            mid = ((lon1 + lon2) * 0.5, (lat1 + lat2) * 0.5)
            leg_pts.extend([mid, (lon2, lat2)])
        per_leg_vertices.append(leg_pts)
        all_vertices.extend(leg_pts[1:])
    return all_vertices, per_leg_vertices


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class LocalOsrmServer:
    """Context-managed ephemeral 127.0.0.1:0 HTTP server speaking genuine OSRM v1 JSON."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: list[RecordedOsrmRequest] = []
        self._fail_status: Optional[int] = None
        self._remaining_failures: int = 0
        self._custom_route_fn: Optional[
            Callable[[str, str, list[tuple[float, float]]], list[tuple[float, float]]]
        ] = None
        self._httpd: Optional[_ReusableThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.base_url: str = ""

    def set_failure_mode(
        self, status_code: Optional[int] = 503, remaining_failures: int = 999999
    ) -> None:
        with self._lock:
            self._fail_status = status_code
            self._remaining_failures = remaining_failures if status_code is not None else 0

    def set_custom_route_fn(
        self,
        fn: Optional[Callable[[str, str, list[tuple[float, float]]], list[tuple[float, float]]]],
    ) -> None:
        with self._lock:
            self._custom_route_fn = fn

    def clear_requests(self) -> None:
        with self._lock:
            self.requests.clear()

    def __enter__(self) -> "LocalOsrmServer":
        ensure_qgis_app()
        server_ref = self

        class _OsrmHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlsplit(self.path)
                qparams = parse_qs(parsed.query)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                ua = hdrs.get("user-agent", "")

                m = _OSRM_PATH_RE.match(parsed.path)
                endpoint = "other"
                prefix = ""
                profile = ""
                coords: list[tuple[float, float]] = []

                if m is not None:
                    prefix = m.group("prefix") or ""
                    endpoint = m.group("endpoint")
                    profile = m.group("profile")
                    for pair in m.group("coords").split(";"):
                        parts = pair.split(",")
                        if len(parts) >= 2:
                            try:
                                coords.append((float(parts[0]), float(parts[1])))
                            except ValueError:
                                pass

                rec = RecordedOsrmRequest(
                    method="GET",
                    raw_path=self.path,
                    endpoint=endpoint,
                    profile_prefix=prefix,
                    osrm_profile=profile,
                    coordinates=coords,
                    query_params=qparams,
                    headers=hdrs,
                    user_agent=ua,
                )

                with server_ref._lock:
                    server_ref.requests.append(rec)
                    if (
                        server_ref._fail_status is not None
                        and server_ref._remaining_failures > 0
                    ):
                        server_ref._remaining_failures -= 1
                        fail_code = server_ref._fail_status
                    else:
                        fail_code = None
                    custom_fn = server_ref._custom_route_fn

                if fail_code is not None:
                    body = json.dumps(
                        {"code": "ServiceUnavailable", "message": "Simulated OSRM outage"}
                    ).encode("utf-8")
                    self.send_response(fail_code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if m is None or len(coords) < 2:
                    body = json.dumps(
                        {"code": "InvalidUrl", "message": f"Invalid OSRM request: {self.path}"}
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                eff_key = prefix if prefix in _PROFILE_SPEEDS_MPS else profile
                spd_mps = _PROFILE_SPEEDS_MPS.get(eff_key, 5.0)

                if custom_fn is not None:
                    full_coords = custom_fn(prefix, profile, coords)
                    per_leg = [full_coords]
                else:
                    full_coords, per_leg = _default_manhattan_dogleg(coords)

                legs_json = []
                total_dist = 0.0
                total_dur = 0.0
                for leg_pts in per_leg:
                    seg_dists: list[float] = []
                    seg_durs: list[float] = []
                    for j in range(len(leg_pts) - 1):
                        d = _wgs84_distance_m(
                            leg_pts[j][0], leg_pts[j][1], leg_pts[j + 1][0], leg_pts[j + 1][1]
                        )
                        dur = d / max(spd_mps, 0.1)
                        seg_dists.append(round(d, 3))
                        seg_durs.append(round(dur, 3))
                    leg_d = round(sum(seg_dists), 3)
                    leg_t = round(sum(seg_durs), 3)
                    total_dist += leg_d
                    total_dur += leg_t
                    legs_json.append(
                        {
                            "distance": leg_d,
                            "duration": leg_t,
                            "weight": leg_t,
                            "summary": "Synthetic Via Roma",
                            "steps": [],
                            "annotation": {
                                "distance": seg_dists,
                                "duration": seg_durs,
                            },
                        }
                    )

                geom_fmt = (qparams.get("geometries", ["polyline"])[0] or "polyline").lower()
                if geom_fmt == "geojson":
                    geom_obj: object = {
                        "type": "LineString",
                        "coordinates": [[round(x, 7), round(y, 7)] for x, y in full_coords],
                    }
                elif geom_fmt == "polyline6":
                    geom_obj = encode_polyline(full_coords, precision=6)
                else:
                    geom_obj = encode_polyline(full_coords, precision=5)

                route_entry = {
                    "geometry": geom_obj,
                    "distance": round(total_dist, 3),
                    "duration": round(total_dur, 3),
                    "weight": round(total_dur, 3),
                    "weight_name": "routability",
                    "legs": legs_json,
                }

                if endpoint == "match":
                    route_entry["confidence"] = 0.95
                    payload = {
                        "code": "Ok",
                        "matchings": [route_entry],
                        "tracepoints": [
                            {
                                "location": [round(lon, 7), round(lat, 7)],
                                "matchings_index": 0,
                                "waypoint_index": idx,
                                "alternatives_count": 0,
                                "distance": 0.8,
                                "name": "Synthetic Via Roma",
                            }
                            for idx, (lon, lat) in enumerate(coords)
                        ],
                    }
                else:
                    payload = {
                        "code": "Ok",
                        "routes": [route_entry],
                        "waypoints": [
                            {
                                "location": [round(lon, 7), round(lat, 7)],
                                "name": "Synthetic Via Roma",
                                "distance": 0.5,
                            }
                            for lon, lat in coords
                        ],
                    }

                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = _ReusableThreadingHTTPServer(("127.0.0.1", 0), _OsrmHandler)
        host, port = self._httpd.server_address[:2]
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


EphemeralOsrmServer = LocalOsrmServer
