from __future__ import annotations

import secrets
import time
from dataclasses import dataclass


@dataclass
class ShareEntry:
    token: str
    image_png: bytes
    created_at: float
    expires_at: float


class ShareStore:
    """Memoria volatile per condivisione temporanea (nessuna persistenza su disco)."""

    def __init__(self, ttl_seconds: int = 7200) -> None:
        self._ttl = ttl_seconds
        self._entries: dict[str, ShareEntry] = {}

    def put(self, image_png: bytes) -> str:
        self._purge_expired()
        token = secrets.token_urlsafe(16)
        now = time.time()
        self._entries[token] = ShareEntry(
            token=token,
            image_png=image_png,
            created_at=now,
            expires_at=now + self._ttl,
        )
        return token

    def get(self, token: str) -> ShareEntry | None:
        self._purge_expired()
        entry = self._entries.get(token)
        if entry is None or entry.expires_at <= time.time():
            return None
        return entry

    def _purge_expired(self) -> None:
        now = time.time()
        expired = [k for k, v in self._entries.items() if v.expires_at <= now]
        for key in expired:
            del self._entries[key]
