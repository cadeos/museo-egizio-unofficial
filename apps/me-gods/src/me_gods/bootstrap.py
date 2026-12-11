from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PACKAGE_ROOT / "data"

USER_AGENT = (
    "me-gods/0.1 "
    "(research POC; polite Trismegistos TM Places bootstrap)"
)
GEO_RESPONDER_URL = (
    "https://www.trismegistos.org/dataservices/georesponder/georesponder.php?id={tm_geo_id}"
)
REQUEST_INTERVAL_SECONDS = 2.5


def _load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _jitter_coords(
    lat: float, lon: float, attestation_id: str, jitter_km: float
) -> tuple[float, float]:
    if jitter_km <= 0:
        return lat, lon
    digest = hashlib.sha256(attestation_id.encode()).digest()
    angle = int.from_bytes(digest[:4], "big") / 2**32 * 2 * math.pi
    radius_km = (int.from_bytes(digest[4:6], "big") / 2**16) * jitter_km
    dlat = (radius_km / 111.0) * math.cos(angle)
    dlon = (radius_km / (111.0 * math.cos(math.radians(lat)))) * math.sin(angle)
    return round(lat + dlat, 5), round(lon + dlon, 5)


def _fetch_place_geo(tm_geo_id: int) -> dict | None:
    url = GEO_RESPONDER_URL.format(tm_geo_id=tm_geo_id)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        print(f"      GeoResponder non disponibile per TM Geo {tm_geo_id}: {exc}", flush=True)
        return None

    props = data.get("properties") or {}
    country = props.get("country")
    if country and country != "Egypt":
        print(f"      TM Geo {tm_geo_id} fuori Egitto ({country}), saltato", flush=True)
        return None

    geometry = data.get("geometry") or {}
    coords = geometry.get("coordinates") or []
    if len(coords) < 2:
        print(f"      TM Geo {tm_geo_id}: coordinate assenti", flush=True)
        return None

    lon, lat = float(coords[0]), float(coords[1])
    label = data.get("title") or f"TM Geo {tm_geo_id}"
    return {
        "tm_geo_id": tm_geo_id,
        "label": label,
        "lat": lat,
        "lon": lon,
        "country": country or "Egypt",
        "uri": data.get("uri") or f"https://www.trismegistos.org/place/{tm_geo_id}",
    }


def _record_from_place_god(
    place_seed: dict,
    geo: dict,
    god: dict,
    *,
    jitter_km: float,
) -> dict:
    tm_geo_id = int(place_seed["tm_geo_id"])
    god_id = int(god["god_id"])
    attestation_id = f"tm-place-{tm_geo_id}-god-{god_id}"
    lat, lon = _jitter_coords(
        float(geo["lat"]),
        float(geo["lon"]),
        attestation_id,
        jitter_km,
    )

    place_label = place_seed.get("place_label") or geo["label"]
    return {
        "attestation_id": attestation_id,
        "god_id": god_id,
        "god_name": god["god_name"],
        "god_variant": god.get("god_variant"),
        "text_id": None,
        "tm_geo_id": tm_geo_id,
        "place_label": place_label,
        "lat": lat,
        "lon": lon,
        "role": "god_in_toponym",
        "source_type": "gods_in_toponym",
        "publication": place_seed.get("note"),
        "source_url": geo["uri"],
        "god_source_url": f"https://www.trismegistos.org/god/{god_id}",
    }


def run_bootstrap(*, force: bool = False, fetch_geo: bool = True) -> Path:
    out_path = DATA_DIR / "attestations.json"
    if out_path.exists() and not force:
        existing = _load_json(out_path)
        if isinstance(existing, dict) and existing.get("total", 0) > 0:
            print(
                f"Dataset già presente ({existing['total']} attestazioni). "
                "Usa --force per rigenerare."
            )
            return out_path

    place_gods_path = DATA_DIR / "place_gods.json"

    place_gods_data = _load_json(place_gods_path)
    place_seeds = place_gods_data.get("places") or []

    print(
        f"Bootstrap da TM Places ({len(place_seeds)} luoghi, GeoResponder: "
        f"{'sì' if fetch_geo else 'no'})…",
        flush=True,
    )

    geo_cache: dict[int, dict] = {}
    records: list[dict] = []

    for i, place_seed in enumerate(place_seeds, start=1):
        tm_geo_id = int(place_seed["tm_geo_id"])
        gods = place_seed.get("gods") or []
        if not gods:
            continue

        print(
            f"  [{i}/{len(place_seeds)}] TM Geo {tm_geo_id} · "
            f"{place_seed.get('place_label', '')} ({len(gods)} dei) …",
            flush=True,
        )

        if tm_geo_id not in geo_cache:
            if (
                place_seed.get("lat") is not None
                and place_seed.get("lon") is not None
            ):
                geo_cache[tm_geo_id] = {
                    "tm_geo_id": tm_geo_id,
                    "label": place_seed.get("place_label") or f"TM Geo {tm_geo_id}",
                    "lat": place_seed["lat"],
                    "lon": place_seed["lon"],
                    "country": "Egypt",
                    "uri": f"https://www.trismegistos.org/place/{tm_geo_id}",
                }
            elif fetch_geo:
                geo_cache[tm_geo_id] = _fetch_place_geo(tm_geo_id)
                time.sleep(REQUEST_INTERVAL_SECONDS)
            else:
                geo_cache[tm_geo_id] = None

        geo = geo_cache.get(tm_geo_id)
        if not geo and place_seed.get("lat") is not None and place_seed.get("lon") is not None:
            geo = {
                "tm_geo_id": tm_geo_id,
                "label": place_seed.get("place_label") or f"TM Geo {tm_geo_id}",
                "lat": place_seed["lat"],
                "lon": place_seed["lon"],
                "country": "Egypt",
                "uri": f"https://www.trismegistos.org/place/{tm_geo_id}",
            }
        if not geo:
            print(f"      salto luogo {tm_geo_id}: coordinate non disponibili", flush=True)
            continue

        jitter_km = float(place_seed.get("jitter_km", 3 if len(gods) == 1 else 5))
        for god in gods:
            records.append(
                _record_from_place_god(
                    place_seed, geo, god, jitter_km=jitter_km
                )
            )

    gods_index: dict[int, dict] = {}
    for record in records:
        gid = record["god_id"]
        if gid not in gods_index:
            gods_index[gid] = {
                "god_id": gid,
                "god_name": record["god_name"],
                "god_variant": record.get("god_variant"),
                "source_url": record["god_source_url"],
                "attestation_count": 0,
            }
        gods_index[gid]["attestation_count"] += 1

    payload = {
        "catalogue": "trismegistos.org",
        "source": "trismegistos_place_gods_bootstrap",
        "generated_at": datetime.now(UTC).isoformat(),
        "total": len(records),
        "places_total": len({r["tm_geo_id"] for r in records}),
        "gods_index": sorted(gods_index.values(), key=lambda g: g["god_name"]),
        "attestations": sorted(
            records, key=lambda r: (r["place_label"], r["god_name"], r["attestation_id"])
        ),
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Salvate {payload['total']} attestazioni "
        f"({payload['places_total']} luoghi, {len(gods_index)} dei) in {out_path}",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepara attestations.json da luoghi TM Places con dei collegati "
            "(data/place_gods.json + GeoResponder)."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rigenera attestations.json anche se già presente.",
    )
    parser.add_argument(
        "--no-fetch-geo",
        action="store_true",
        help="Non interrogare GeoResponder (utile solo per test offline).",
    )
    args = parser.parse_args()
    try:
        run_bootstrap(force=args.force, fetch_geo=not args.no_fetch_geo)
    except KeyboardInterrupt:
        print("\nInterrotto.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
