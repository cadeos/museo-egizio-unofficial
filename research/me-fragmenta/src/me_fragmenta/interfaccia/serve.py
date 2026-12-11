from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from ..config import Settings
from .matching import MatchService

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = PACKAGE_ROOT / "interfaccia" / "web"


class _FragmentaHandler(BaseHTTPRequestHandler):
    service: MatchService

    def log_message(self, format: str, *args) -> None:
        print(f"[fragmenta] {self.address_string()} - {format % args}")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path == "/api/samples":
            self._json_response(self.service.list_samples())
            return

        if path.startswith("/api/match/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                sample_id = parts[2]
                try:
                    result = self.service.match_document(sample_id)
                except KeyError:
                    self._error(HTTPStatus.NOT_FOUND, f"Sample not found: {sample_id}")
                    return
                self._json_response(self.service.result_to_dict(result))
                return

            if len(parts) == 5 and parts[3] == "fragments":
                sample_id = parts[2]
                try:
                    query_id = int(parts[4])
                except ValueError:
                    self._error(HTTPStatus.BAD_REQUEST, "Invalid fragment id")
                    return
                try:
                    neighbors = self.service.top_neighbors(sample_id, query_id)
                except KeyError:
                    self._error(HTTPStatus.NOT_FOUND, "Sample or fragment not found")
                    return
                self._json_response(
                    {
                        "sample_id": sample_id,
                        "query_id": query_id,
                        "neighbors": [
                            {
                                "candidate": item.candidate,
                                "score": round(item.score, 4),
                                "file": item.file,
                                "is_ground_truth": item.is_ground_truth,
                            }
                            for item in neighbors
                        ],
                    }
                )
                return

        if path.startswith("/media/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                _, sample_id, filename = parts
                try:
                    image_path = self.service.fragment_path(sample_id, filename)
                except (KeyError, FileNotFoundError):
                    self._error(HTTPStatus.NOT_FOUND, "Image not found")
                    return
                self._file_response(image_path)
                return

        if path in ("", "/"):
            self._file_response(WEB_DIR / "index.html")
            return

        static = WEB_DIR / path.lstrip("/")
        if static.is_file():
            self._file_response(static)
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

        sample_id = payload.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            self._error(HTTPStatus.BAD_REQUEST, "sample_id is required")
            return

        force = bool(payload.get("force", False))
        try:
            result = self.service.match_document(sample_id, force=force)
        except KeyError:
            self._error(HTTPStatus.NOT_FOUND, f"Sample not found: {sample_id}")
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
        mime, _ = mimetypes.guess_type(str(path))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json_response({"error": message}, status=status)


def run_server(*, host: str = "127.0.0.1", port: int = 8093, data_root: Path | None = None) -> None:
    package_root = PACKAGE_ROOT
    resolved_root = data_root
    if resolved_root is None:
        default = Settings.from_env().data_root
        resolved_root = package_root / default if not default.is_absolute() else default
        if not resolved_root.exists() and (package_root / "data").exists():
            resolved_root = package_root / "data"
    elif not resolved_root.is_absolute():
        resolved_root = package_root / resolved_root

    if not WEB_DIR.is_dir():
        raise SystemExit(f"Cartella interfaccia mancante: {WEB_DIR}")

    service = MatchService(data_root=resolved_root)
    if not service.list_samples():
        print(
            "ATTENZIONE: nessun campione sintetico trovato. "
            "Esegui prima: me-fragmenta generate ..."
        )

    handler = type(
        "Handler",
        (_FragmentaHandler,),
        {"service": service},
    )
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/"
    print(f"Fragmenta UI → {url}")
    print(f"Campioni disponibili: {len(service.list_samples())}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStop.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interfaccia web Fragmenta: top-5 vicini per frammento."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8093)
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
