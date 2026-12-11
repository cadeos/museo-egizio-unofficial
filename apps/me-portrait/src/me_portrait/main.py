from __future__ import annotations

import logging

import uvicorn

from .api.app import create_app
from .config import AppConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def run() -> None:
    config = AppConfig.load()
    app = create_app(config)
    url_host = "127.0.0.1" if config.host == "0.0.0.0" else config.host
    print(f"ME Portrait → http://{url_host}:{config.port}/")
    if config.host == "0.0.0.0":
        print("In rete locale usa l'IP del computer per il QR (o imposta public_base_url in config.yaml).")
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")


if __name__ == "__main__":
    run()
