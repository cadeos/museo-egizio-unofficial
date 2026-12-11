from __future__ import annotations

import argparse
from pathlib import Path

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = PACKAGE_ROOT / "web"


class _DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:
        print(f"[me-gods] {self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Egyptian gods geographic dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8092)
    args = parser.parse_args()

    if not (PACKAGE_ROOT / "data" / "attestations.json").exists():
        print(
            "ATTENZIONE: data/attestations.json non trovato. "
            "Esegui prima: me-gods-bootstrap"
        )

    data_link = WEB_DIR / "data"
    data_target = PACKAGE_ROOT / "data"
    if data_link.is_symlink():
        if data_link.resolve() != data_target.resolve():
            data_link.unlink()
            data_link.symlink_to(data_target)
    elif not data_link.exists():
        data_link.symlink_to(data_target)

    server = ThreadingHTTPServer((args.host, args.port), _DashboardHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Gods dashboard → {url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStop.")


if __name__ == "__main__":
    main()
