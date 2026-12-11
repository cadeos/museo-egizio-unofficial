from __future__ import annotations

import json
import time
from pathlib import Path

from .config import Settings


class DataPaths:
    def __init__(self, settings: Settings) -> None:
        self.root = settings.data_root
        self.catalog = self.root / "catalog"
        self.raw_apis = self.root / "raw" / "apis"
        self.raw_tpop = self.root / "raw" / "tpop"
        self.synthetic = self.root / "synthetic"

    def ensure(self) -> None:
        for path in (
            self.catalog,
            self.raw_apis,
            self.raw_tpop,
            self.synthetic,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def catalog_file(self, name: str) -> Path:
        return self.catalog / f"{name}.jsonl"

    def raw_image_path(self, source: str, catalog_id: str, ext: str = ".jpg") -> Path:
        safe = catalog_id.replace("/", "_").replace(" ", "_")
        base = self.raw_apis if source == "apis_michigan" else self.raw_tpop
        return base / f"{safe}{ext}"

    def synthetic_dir(self, synthetic_id: str) -> Path:
        return self.synthetic / synthetic_id


class JsonlCatalog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write_all(self, records: list[dict]) -> None:
        with self.path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def append(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows: list[dict] = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def index_by_id(self) -> dict[str, dict]:
        return {row["catalog_id"]: row for row in self.load_all()}


class RateLimiter:
    """Simple synchronous polite rate limiter."""

    def __init__(
        self,
        *,
        min_interval_seconds: float = 1.0,
        max_interval_jitter_seconds: float = 0.5,
        max_requests_per_minute: int = 20,
        max_requests_per_hour: int = 300,
    ) -> None:
        import random

        self._random = random
        self.min_interval_seconds = min_interval_seconds
        self.max_interval_jitter_seconds = max_interval_jitter_seconds
        self.max_requests_per_minute = max_requests_per_minute
        self.max_requests_per_hour = max_requests_per_hour
        self._last_request = 0.0
        self._minute_window: list[float] = []
        self._hour_window: list[float] = []

    def wait(self) -> None:
        now = time.monotonic()
        self._minute_window = [t for t in self._minute_window if now - t < 60]
        self._hour_window = [t for t in self._hour_window if now - t < 3600]

        if len(self._minute_window) >= self.max_requests_per_minute:
            sleep_for = 60 - (now - self._minute_window[0]) + 0.05
            if sleep_for > 0:
                time.sleep(sleep_for)
        if len(self._hour_window) >= self.max_requests_per_hour:
            sleep_for = 3600 - (now - self._hour_window[0]) + 0.05
            if sleep_for > 0:
                time.sleep(sleep_for)

        elapsed = time.monotonic() - self._last_request
        jitter = self._random.uniform(0, self.max_interval_jitter_seconds)
        delay = self.min_interval_seconds + jitter - elapsed
        if delay > 0:
            time.sleep(delay)

        stamp = time.monotonic()
        self._last_request = stamp
        self._minute_window.append(stamp)
        self._hour_window.append(stamp)
