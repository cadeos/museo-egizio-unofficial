from __future__ import annotations

from typing import Protocol

from PIL import Image

from ..config import AppConfig


class ImageProvider(Protocol):
    def generate_portrait(self, photo_bytes: bytes, prompt: str) -> Image.Image: ...


def create_image_provider(config: AppConfig) -> ImageProvider:
    if config.llm_provider in ("default", "openai"):
        from .openai import DefaultImageProvider

        return DefaultImageProvider(config)
    raise ValueError(f"Provider LLM non supportato: {config.llm_provider!r}")
