from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .matching import MatchService

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = PACKAGE_ROOT / "interfaccia" / "web"


class _HieraticaHandler(BaseHTTPRequestHandler):
    service: MatchService

    def log_message(self, format: str, *args) -> None:
        print(f"[hieratica] {self.address_string()} - {format % args}")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        if path == "/api/codes":
            self._json_response(self.service.list_codes())
            return

        if path == "/api/signs":
            code = (query.get("code") or [None])[0]
            if not code:
                self._error(HTTPStatus.BAD_REQUEST, "code is required")
                return
            self._json_response(self.service.list_signs(code))
            return

        if path == "/api/sample":
            try:
                limit = int((query.get("limit") or ["40"])[0])
            except ValueError:
                self._error(HTTPStatus.BAD_REQUEST, "Invalid limit")
                return
            self._json_response(self.service.sample_signs(limit=max(1, min(limit, 200))))
            return

        if path == "/api/meta":
            self._json_response(
                {
                    "dataset_size": self.service.dataset.size,
                    "n_codes": len(self.service.list_codes()),
                    "qualities": [
                        {"id": "fast", "label": "fast (v3)", "mode": "plus_v3"},
                        {
                            "id": "accurate",
                            "label": "accurate (v4 multi-scala)",
                            "mode": "plus_v4",
                        },
                    ],
                }
            )
            return

        if path.startswith("/media/"):
            parts = path.strip("/").split("/")
            if len(parts) == 2 and parts[1].endswith(".png"):
                stem = parts[1][:-4]
                try:
                    index = int(stem)
                except ValueError:
                    self._error(HTTPStatus.BAD_REQUEST, "Invalid image index")
                    return
                try:
                    png = self.service.render_png(index)
                except KeyError:
                    self._error(HTTPStatus.NOT_FOUND, "Sign not found")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(png)
                return

        if path in ("", "/"):
            self._file_response(WEB_DIR / "index.html")
            return

        static = WEB_DIR / path.lstrip("/")
        resolved = static.resolve()
        if resolved.is_file() and resolved.is_relative_to(WEB_DIR.resolve()):
            self._file_response(resolved)
            return

        self._error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/match":
            self._error(HTTPStatus.NOT_FOUND, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            self._error(HTTPStatus.BAD_REQUEST, "Invalid JSON body")
            return

        query_index = payload.get("query_index")
        if not isinstance(query_index, int):
            self._error(HTTPStatus.BAD_REQUEST, "query_index (int) is required")
            return

        quality = payload.get("quality", "fast")
        if not isinstance(quality, str):
            self._error(HTTPStatus.BAD_REQUEST, "quality must be a string")
            return

        top_k = payload.get("top_k", 10)
        if not isinstance(top_k, int) or top_k < 1 or top_k > 50:
            self._error(HTTPStatus.BAD_REQUEST, "top_k must be an int in 1..50")
            return

        try:
            result = self.service.match(query_index, quality=quality, top_k=top_k)
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, f"Sign not found: {query_index}")
            return
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return

        self._json_response(self.service.result_to_dict(result))

    def _json_response(self, payload: object, *, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _file_response(self, path: Path) -> None:
        content = path.read_bytes()
        mime = "text/html; charset=utf-8"
        if path.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif path.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif path.suffix == ".png":
            mime = "image/png"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json_response({"error": message}, status=status)


def run_server(*, host: str = "127.0.0.1", port: int = 8094, data_root: Path | None = None) -> None:
    resolved = data_root if data_root is not None else Path("data")
    if not resolved.is_absolute():
        resolved = PACKAGE_ROOT / resolved

    if not WEB_DIR.is_dir():
        raise SystemExit(f"Cartella interfaccia mancante: {WEB_DIR}")

    print("Caricamento dataset Tabin…", flush=True)
    service = MatchService(data_root=resolved)
    print(
        f"Dataset: {service.dataset.size} segni · {len(service.list_codes())} codici Gardiner",
        flush=True,
    )

    handler = type(
        "Handler",
        (_HieraticaHandler,),
        {"service": service},
    )
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/"
    print(f"Hieratica UI → {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStop.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interfaccia web Hieratica: identificazione segni Gardiner (top-10)."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Cartella data (default: data/ nel progetto).",
    )
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, data_root=args.data_root)


if __name__ == "__main__":
    main()
