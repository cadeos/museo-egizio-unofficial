from __future__ import annotations

import logging

import uvicorn

from .api.app import create_app
from .config import AppConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def run() -> None:
    config = AppConfig.load()
    if config.dev_mode:
        uvicorn.run(
            "me_chatbot.api.app:create_app",
            factory=True,
            host=config.host,
            port=config.port,
            log_level="info",
            reload=True,
        )
    else:
        app = create_app(config)
        uvicorn.run(app, host=config.host, port=config.port, log_level="info")


if __name__ == "__main__":
    run()
