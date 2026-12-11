from __future__ import annotations

import logging

from .config import EGYPTIAN_PROMPT, AppConfig
from .providers import create_image_provider
from .story_frame import compose_instagram_story

logger = logging.getLogger(__name__)


class PortraitGenerator:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._provider = create_image_provider(config)

    def generate_story_png(self, photo_bytes: bytes) -> bytes:
        portrait = self._provider.generate_portrait(photo_bytes, EGYPTIAN_PROMPT)
        return compose_instagram_story(portrait)
