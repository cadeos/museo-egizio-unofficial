from __future__ import annotations

import base64
import io
import logging

import httpx
from openai import OpenAI
from PIL import Image

from ..config import AppConfig

logger = logging.getLogger(__name__)


class DefaultImageProvider:
    """Adapter di default per API image-to-image (POC / test)."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._client = OpenAI(api_key=config.llm_api_key)

    def generate_portrait(self, photo_bytes: bytes, prompt: str) -> Image.Image:
        photo = Image.open(io.BytesIO(photo_bytes))
        if photo.mode not in ("RGB", "RGBA"):
            photo = photo.convert("RGB")
        if photo.mode == "RGBA":
            background = Image.new("RGB", photo.size, (255, 255, 255))
            background.paste(photo, mask=photo.split()[3])
            photo = background

        buf = io.BytesIO()
        photo.save(buf, format="PNG")
        buf.seek(0)
        buf.name = "portrait-input.png"

        logger.info(
            "Generazione immagine provider=%s model=%s",
            self._config.llm_provider,
            self._config.image_model,
        )
        response = self._client.images.edit(
            model=self._config.image_model,
            image=buf,
            prompt=prompt,
            size="1024x1024",
        )

        if not response.data:
            raise RuntimeError("Il provider non ha restituito immagini.")

        item = response.data[0]
        if item.b64_json:
            raw = base64.b64decode(item.b64_json)
            return Image.open(io.BytesIO(raw))

        if item.url:
            with httpx.Client(timeout=60.0) as client:
                resp = client.get(item.url)
                resp.raise_for_status()
                return Image.open(io.BytesIO(resp.content))

        raise RuntimeError("Risposta del provider senza immagine.")
