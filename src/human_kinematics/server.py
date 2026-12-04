"""Zero-dependency HTTP API and static Motion Lab server.

Runs a stdlib :class:`http.server.ThreadingHTTPServer` bound to loopback
(``127.0.0.1:8780`` by default) serving live Python simulations alongside
built static frontend assets from ``web/dist/`` when present:

  * ``GET  /api/health``
  * ``POST /api/simulate/reach``
  * ``POST /api/simulate/typing``
  * ``GET  /api/benchmark?reaches=40&seed=42``
"""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .benchmark import MODELS, benchmark_models, simulate_single_reach, simulate_typing

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "create_server",
    "run_server",
]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8780

_ALLOWED_ORIGINS = frozenset({
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8780",
    "http://127.0.0.1:8780",
})


def _default_static_dir() -> Path | None:
    """Locate ``web/dist`` relative to the repository root if built."""
    repo_root = Path(__file__).resolve().parents[2]
    dist = repo_root / "web" / "dist"
    return dist if dist.is_dir() else None


def _make_handler(static_dir: Path | None) -> type[BaseHTTPRequestHandler]:
    resolved_static = static_dir.resolve() if static_dir is not None and static_dir.is_dir() else None

    class MotionLabHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server stdout quiet during automated tests and CLI use.
            return

        def _cors_origin(self) -> str:
            origin = self.headers.get("Origin", "")
            if origin in _ALLOWED_ORIGINS:
                return origin
            return "http://localhost:5173"

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", self._cors_origin())
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(int(status))
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError as exc:
                raise ValueError("invalid Content-Length header") from exc
            if length <= 0:
                return {}
            if length > 2 * 1024 * 1024:
                raise ValueError("request body too large")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                self._send_json({
                    "ok": True,
                    "status": "ok",
                    "package": "human-kinematics",
                    "engine": "human-kinematics Python Engine",
                    "version": "1.0.0",
                    "models": list(MODELS),
                })
                return

            if path == "/api/benchmark":
                qs = parse_qs(parsed.query)
                try:
                    reaches = int(qs.get("reaches", ["40"])[0])
                    personas = int(qs.get("personas", ["8"])[0])
                    seed = int(qs.get("seed", ["42"])[0])
                except (ValueError, IndexError):
                    self._send_json({"ok": False, "error": "invalid query parameters"}, HTTPStatus.BAD_REQUEST)
                    return
                reaches = max(6, min(200, reaches))
                personas = max(2, min(24, personas))
                report = benchmark_models(n_reaches=reaches, n_personas=personas, seed=seed)
                self._send_json(report)
                return

            if path.startswith("/api/"):
                self._send_json({"ok": False, "error": "endpoint not found"}, HTTPStatus.NOT_FOUND)
                return

            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/trajectory":
                try:
                    body = self._read_json_body()
                    raw_start = body.get("start", {"x": 120.0, "y": 540.0})
                    raw_target = body.get("target", body.get("end", {"x": 860.0, "y": 240.0}))
                    start = (
                        (float(raw_start["x"]), float(raw_start["y"]))
                        if isinstance(raw_start, dict)
                        else (float(raw_start[0]), float(raw_start[1]))
                    )
                    target = (
                        (float(raw_target["x"]), float(raw_target["y"]))
                        if isinstance(raw_target, dict)
                        else (float(raw_target[0]), float(raw_target[1]))
                    )
                    target_width = float(body.get("target_width", 40.0))
                    poll_hz = float(body.get("polling_rate_hz", body.get("poll_hz", 500.0)))
                    seed = int(body.get("seed", 42))
                    persona_id = str(body.get("persona_id", "subject_01"))
                    alias_map = {
                        "linear": "linear_robot",
                        "windmouse": "windmouse",
                        "sigma-lognormal": "sigma_lognormal_v4",
                    }
                    out: dict[str, Any] = {}
                    for web_key, py_model in alias_map.items():
                        sim = simulate_single_reach(
                            py_model,
                            start,
                            target,
                            persona_id=persona_id,
                            version="v4",
                            seed=seed,
                            poll_hz=poll_hz,
                            target_width=target_width,
                        )
                        out[web_key] = {
                            "points": [
                                {"x": p["x"], "y": p["y"], "t_ms": round(p["t"] * 1000.0, 3)}
                                for p in sim["points"]
                            ],
                            "metrics": sim["metrics"],
                        }
                except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(out)
                return

            if path == "/api/simulate/reach":
                try:
                    body = self._read_json_body()
                    model = str(body.get("model", "sigma_lognormal_v4"))
                    raw_start = body.get("start", [120.0, 540.0])
                    raw_end = body.get("end", [860.0, 240.0])
                    start = (float(raw_start[0]), float(raw_start[1]))
                    end = (float(raw_end[0]), float(raw_end[1]))
                    persona_id = str(body.get("persona_id", "subject_01"))
                    version = str(body.get("version", "v4"))
                    seed = int(body.get("seed", 42))
                    poll_hz = float(body.get("poll_hz", 500.0))
                    target_width = float(body.get("target_width", 40.0))
                    result = simulate_single_reach(
                        model,
                        start,
                        end,
                        persona_id=persona_id,
                        version=version,
                        seed=seed,
                        poll_hz=poll_hz,
                        target_width=target_width,
                    )
                except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(result)
                return

            if path == "/api/simulate/typing":
                try:
                    body = self._read_json_body()
                    text = str(body.get("text", "The quick brown fox jumps over the lazy dog."))
                    if len(text) > 2000:
                        raise ValueError("text exceeds 2000 character limit")
                    persona_id = str(body.get("persona_id", "subject_01"))
                    version = str(body.get("version", "v4"))
                    seed = int(body.get("seed", 42))
                    result = simulate_typing(
                        text, persona_id=persona_id, seed=seed, version=version
                    )
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(result)
                return

            self._send_json({"ok": False, "error": "endpoint not found"}, HTTPStatus.NOT_FOUND)

        def _serve_static(self, url_path: str) -> None:
            if resolved_static is None:
                self._send_json(
                    {
                        "ok": True,
                        "message": "human-kinematics Motion Lab API running; build web/ to serve static UI.",
                        "endpoints": [
                            "GET /api/health",
                            "GET /api/benchmark?reaches=40&seed=42",
                            "POST /api/simulate/reach",
                            "POST /api/simulate/typing",
                        ],
                    }
                )
                return

            rel = unquote(url_path).lstrip("/\\") or "index.html"
            if "\x00" in rel:
                self._send_json({"ok": False, "error": "forbidden"}, HTTPStatus.FORBIDDEN)
                return
            candidate = (resolved_static / rel).resolve()
            if not candidate.is_relative_to(resolved_static):
                self._send_json({"ok": False, "error": "forbidden"}, HTTPStatus.FORBIDDEN)
                return
            if not candidate.is_file():
                candidate = resolved_static / "index.html"
            if not candidate.is_file():
                self._send_json({"ok": False, "error": "not found"}, HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(candidate))
            data = candidate.read_bytes()
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return MotionLabHandler


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    static_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured :class:`ThreadingHTTPServer` instance without blocking."""
    resolved = static_dir if static_dir is not None else _default_static_dir()
    handler = _make_handler(resolved)
    return ThreadingHTTPServer((host, int(port)), handler)


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    static_dir: Path | None = None,
) -> None:
    """Start the Motion Lab HTTP server and serve until interrupted."""
    server = create_server(host=host, port=port, static_dir=static_dir)
    actual_host, actual_port = server.server_address[:2]
    print(f"human-kinematics Motion Lab listening on http://{actual_host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
