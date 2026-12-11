from __future__ import annotations

import argparse
from pathlib import Path

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = PACKAGE_ROOT / "web"


class _TreasureHuntHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:
        print(f"[treasure-hunt] {self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Museo Egizio treasure hunt demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()

    data_link = WEB_DIR / "data"
    if not data_link.exists():
        data_link.symlink_to(PACKAGE_ROOT / "data")

    server = ThreadingHTTPServer((args.host, args.port), _TreasureHuntHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Treasure hunt demo → {url}")
    print("Apri da smartphone sulla stessa rete usando l'IP del computer.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStop.")


if __name__ == "__main__":
    main()
