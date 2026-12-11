#!/usr/bin/env python3
"""Download god images via Wikimedia thumbnail URLs (avoids upload 429 limits)."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "web" / "images" / "gods"
API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "me-gods/0.1 (research POC)"
DOWNLOAD_INTERVAL = 1.2
CHUNK_SIZE = 40

GOD_WIKIMEDIA_FILES: dict[int, str] = {
    6: "Amun.svg",
    102: "Amun.svg",
    103: "Antinous Braschi Massimo.jpg",
    104: "Venus de Milo Louvre Ma399 n4.jpg",
    12: "Apis bull statue Louvre.jpg",
    105: "Apollo of the Belvedere.jpg",
    107: "Artemis with a hind Louvre Ma589.jpg",
    16: "Atum.svg",
    17: "Banebdjedet.svg",
    233: "Bastet.svg",
    111: "Dionysos mosaic from Pella.jpg",
    722: "Eileithyia NAMA7720.jpg",
    23: "Hapy tying.svg",
    655: "Horus.svg",
    31: "Heryshaf.svg",
    607: "Horus.svg",
    27: "Hathor.svg",
    114: "Helios Louvre Ma526.jpg",
    117: "Farnese Hercules 11.jpg",
    118: "Hermes Ingenui Pio-Clementino Inv544.jpg",
    32: "Horus.svg",
    39: "Isis.svg",
    122: "Leto Delos.jpg",
    51: "Montu.svg",
    125: "Nile god Hapi Louvre N1562.jpg",
    65: "Standing Osiris edit1.svg",
    127: "Pan and Daphnis - Pompeii.jpg",
    71: "Ptah.svg",
    67: "Ra-Horakhty.svg",
    130: "Serapis head.png",
    166: "Set.svg",
    82: "Sobek.svg",
    202: "Sol Invictus coin.jpg",
    93: "Taweret.svg",
    96: "Isis.svg",
    98: "Wadjet.svg",
    131: "Zeus Ammon Louvre Ma526.jpg",
}


def api_get(params: dict) -> dict:
    query = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(f"{API_URL}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def batch_thumb_urls(files: list[str], width: int = 420) -> dict[str, str | None]:
    unique = list(dict.fromkeys(files))
    resolved: dict[str, str | None] = {name: None for name in unique}
    for start in range(0, len(unique), CHUNK_SIZE):
        chunk = unique[start : start + CHUNK_SIZE]
        titles = "|".join(f"File:{name}" for name in chunk)
        data = api_get(
            {
                "action": "query",
                "titles": titles,
                "prop": "imageinfo",
                "iiprop": "thumburl|mime|url",
                "iiurlwidth": str(width),
            }
        )
        for page in data.get("query", {}).get("pages", {}).values():
            if page.get("missing"):
                continue
            title = page.get("title", "")
            if not title.startswith("File:"):
                continue
            filename = title[5:]
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            resolved[filename] = info.get("thumburl") or info.get("url")
        time.sleep(1.0)
    return resolved


def ext_from_url(url: str, fallback: str = ".jpg") -> str:
    path = urllib.parse.urlparse(url).path.lower()
    for ext in (".jpg", ".jpeg", ".png", ".svg", ".webp"):
        if path.endswith(ext):
            return ext
    return fallback


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=90) as resp:
        dest.write_bytes(resp.read())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = 0

    preferred = list(GOD_WIKIMEDIA_FILES.values())
    print(f"Resolving thumbnails for {len(set(preferred))} files…")
    urls = batch_thumb_urls(preferred)

    for god_id, wikimedia in sorted(GOD_WIKIMEDIA_FILES.items()):
        url = urls.get(wikimedia)
        if not url:
            print(f"  missing god-{god_id} ({wikimedia})")
            continue

        ext = ext_from_url(url, Path(wikimedia).suffix or ".jpg")
        local_name = f"god-{god_id}{ext}"
        dest = OUT_DIR / local_name

        if dest.exists() and dest.stat().st_size > 400:
            print(f"  skip {local_name}")
        else:
            print(f"  fetch {local_name}")
            try:
                download(url, dest)
                downloaded += 1
            except Exception as exc:
                print(f"    FAILED: {exc}")
                continue
            time.sleep(DOWNLOAD_INTERVAL)

    print(f"Done — {downloaded} new files in {OUT_DIR}")
    print("Aggiorna i riferimenti file in data/god_profiles.json se necessario.")


if __name__ == "__main__":
    main()
