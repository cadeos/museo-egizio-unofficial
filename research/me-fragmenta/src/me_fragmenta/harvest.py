from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from urllib.parse import urljoin

import httpx

from .config import Settings
from .models import CatalogEntry, CatalogImage, ImageSide, SourceKind
from .storage import DataPaths, JsonlCatalog, RateLimiter

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}
_GITHUB_API = "https://api.github.com"
_RAW_GITHUB = "https://raw.githubusercontent.com"
_MEDIA_RE = re.compile(
    r'(/media/[^"\s\'<>]+\.(?:jpg|jpeg|png|tif|tiff))',
    re.IGNORECASE,
)
_DOC_ID_RE = re.compile(r"/document/(\d+)/?")


def _pick_best_graphic_url(urls: list[str]) -> str | None:
    if not urls:
        return None
    # Prefer legacy umdl thumb paths (often less restricted than quod large TIFF).
    for url in urls:
        if "/a/apis/thumb/" in url and "umdl.umich.edu" in url:
            return url
    for url in urls:
        if "quality=large" in url:
            return url
    for url in urls:
        if "quality=medium" in url:
            return url
    return urls[-1]


def parse_apis_xml(xml_text: str, *, apis_id: str) -> CatalogEntry | None:
    root = ET.fromstring(xml_text)
    graphic_urls = [
        node.attrib["url"]
        for node in root.findall(".//tei:graphic", TEI_NS)
        if node.attrib.get("url")
    ]
    image_url = _pick_best_graphic_url(graphic_urls)
    if not image_url:
        return None

    title = root.findtext(".//tei:titleStmt/tei:title", default="", namespaces=TEI_NS)
    inv = root.findtext(".//tei:msIdentifier/tei:idno", default="", namespaces=TEI_NS)
    summary = root.findtext(
        ".//tei:msContents/tei:summary", default="", namespaces=TEI_NS
    )

    return CatalogEntry(
        catalog_id=apis_id,
        source=SourceKind.APIS_MICHIGAN,
        title=title or None,
        inventory_number=inv or None,
        page_url=f"https://papyri.info/apis/{apis_id}",
        image=CatalogImage(url=image_url, side=ImageSide.RECTO),
        metadata={"summary": summary or None, "graphic_urls": graphic_urls},
    )


def list_michigan_apis_xml_paths(
    client: httpx.Client,
    settings: Settings,
    *,
    limit: int | None = None,
) -> list[str]:
    """List XML paths in papyri/idp.data for Michigan APIS."""
    paths: list[str] = []
    page = 1
    base_path = settings.idp_data_apis_path

    while True:
        url = (
            f"{_GITHUB_API}/repos/{settings.idp_data_repo}/contents/"
            f"{base_path}?ref={settings.idp_data_branch}&per_page=100&page={page}"
        )
        response = client.get(url)
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        for item in batch:
            name = item.get("name", "")
            if name.endswith(".xml"):
                paths.append(f"{base_path}/{name}")
                if limit is not None and len(paths) >= limit:
                    return paths
        if len(batch) < 100:
            break
        page += 1
    return paths


def fetch_apis_xml(
    client: httpx.Client,
    settings: Settings,
    xml_path: str,
) -> str:
    url = (
        f"{_RAW_GITHUB}/{settings.idp_data_repo}/"
        f"{settings.idp_data_branch}/{xml_path}"
    )
    response = client.get(url)
    response.raise_for_status()
    return response.text


def apis_id_from_path(xml_path: str) -> str:
    stem = xml_path.rsplit("/", 1)[-1].removesuffix(".xml")
    return stem.replace("_", ".")


def build_apis_catalog(
    settings: Settings,
    *,
    limit: int | None = 200,
    rate_limiter: RateLimiter | None = None,
) -> list[CatalogEntry]:
    limiter = rate_limiter or RateLimiter(
        min_interval_seconds=settings.min_interval_seconds,
        max_interval_jitter_seconds=settings.max_interval_jitter_seconds,
        max_requests_per_minute=settings.max_requests_per_minute,
        max_requests_per_hour=settings.max_requests_per_hour,
    )
    entries: list[CatalogEntry] = []

    with httpx.Client(
        timeout=settings.http_timeout_seconds,
        headers={"User-Agent": settings.user_agent},
        follow_redirects=True,
    ) as client:
        xml_paths = list_michigan_apis_xml_paths(client, settings, limit=limit)
        for xml_path in xml_paths:
            limiter.wait()
            apis_id = apis_id_from_path(xml_path)
            try:
                xml_text = fetch_apis_xml(client, settings, xml_path)
                entry = parse_apis_xml(xml_text, apis_id=apis_id)
            except Exception as exc:  # noqa: BLE001 — harvest continues on bad records
                print(f"[WARN] skip {apis_id}: {exc}")
                continue
            if entry is not None:
                entries.append(entry)
    return entries


def download_catalog_images(
    entries: list[CatalogEntry],
    paths: DataPaths,
    settings: Settings,
    *,
    rate_limiter: RateLimiter | None = None,
    skip_existing: bool = True,
    max_dimension: int = 4096,
) -> list[CatalogEntry]:
    limiter = rate_limiter or RateLimiter(
        min_interval_seconds=settings.min_interval_seconds,
        max_interval_jitter_seconds=settings.max_interval_jitter_seconds,
        max_requests_per_minute=settings.max_requests_per_minute,
        max_requests_per_hour=settings.max_requests_per_hour,
    )
    updated: list[CatalogEntry] = []

    with httpx.Client(
        timeout=settings.http_timeout_seconds,
        headers={"User-Agent": settings.user_agent},
        follow_redirects=True,
    ) as client:
        for entry in entries:
            source_key = entry.source.value
            dest = paths.raw_image_path(source_key, entry.catalog_id)
            if skip_existing and dest.exists() and dest.stat().st_size > 0:
                image = entry.image.model_copy(
                    update={
                        "local_path": str(dest),
                        "downloaded": True,
                    }
                )
                updated.append(entry.model_copy(update={"image": image}))
                continue

            limiter.wait()
            try:
                response = client.get(entry.image.url)
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if "html" in content_type.lower():
                    raise RuntimeError("received HTML instead of image (blocked?)")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(response.content)

                import cv2

                bgr = cv2.imread(str(dest), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError("opencv could not decode image")
                h, w = bgr.shape[:2]
                longest = max(h, w)
                if longest > max_dimension:
                    scale = max_dimension / longest
                    new_w, new_h = int(w * scale), int(h * scale)
                    bgr = cv2.resize(
                        bgr, (new_w, new_h), interpolation=cv2.INTER_AREA
                    )
                    cv2.imwrite(str(dest), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    w, h = new_w, new_h

                image = entry.image.model_copy(
                    update={
                        "local_path": str(dest),
                        "width": w,
                        "height": h,
                        "downloaded": True,
                    }
                )
                updated.append(entry.model_copy(update={"image": image}))
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] download failed {entry.catalog_id}: {exc}")
                updated.append(entry)
    return updated


def save_catalog(entries: list[CatalogEntry], catalog: JsonlCatalog) -> None:
    catalog.write_all([entry.model_dump(mode="json") for entry in entries])


def parse_tpop_document_html(
    html: str,
    *,
    document_id: int,
    page_url: str,
    base_url: str,
) -> list[CatalogEntry]:
    """Extract papyrus photo URLs from a TPOP document page."""
    entries: list[CatalogEntry] = []
    seen: set[str] = set()

    for match in _MEDIA_RE.finditer(html):
        rel = match.group(1)
        if "/.jsesh/" in rel.lower():
            continue
        full = urljoin(base_url, rel)
        if full in seen:
            continue
        seen.add(full)

        lower = full.lower()
        if any(x in lower for x in ("_vs", "verso", "vs.", "vs_")):
            side = ImageSide.VERSO
        elif any(x in lower for x in ("_rt", "recto", "rt.", "rt_")):
            side = ImageSide.RECTO
        else:
            side = ImageSide.UNKNOWN

        catalog_id = f"tpop.{document_id}.{side.value}"
        entries.append(
            CatalogEntry(
                catalog_id=catalog_id,
                source=SourceKind.TPOP_OPEN,
                page_url=page_url,
                image=CatalogImage(url=full, side=side),
                metadata={"document_id": document_id},
            )
        )
    return entries


def parse_tpop_sitemap(xml: str, base_url: str) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for match in _DOC_ID_RE.finditer(xml):
        doc_id = int(match.group(1))
        if doc_id not in seen:
            seen.add(doc_id)
            ids.append(doc_id)
    ids.sort()
    return ids


def build_tpop_catalog(
    settings: Settings,
    *,
    limit: int | None = None,
    rate_limiter: RateLimiter | None = None,
) -> list[CatalogEntry]:
    limiter = rate_limiter or RateLimiter(
        min_interval_seconds=settings.min_interval_seconds,
        max_interval_jitter_seconds=settings.max_interval_jitter_seconds,
        max_requests_per_minute=8,
        max_requests_per_hour=60,
    )
    base = settings.base_url_tpop.rstrip("/")
    entries: list[CatalogEntry] = []

    with httpx.Client(
        timeout=settings.http_timeout_seconds,
        headers={"User-Agent": settings.user_agent},
        follow_redirects=True,
    ) as client:
        limiter.wait()
        sitemap = client.get(f"{base}/sitemap.xml")
        sitemap.raise_for_status()
        doc_ids = parse_tpop_sitemap(sitemap.text, base)
        if limit is not None:
            doc_ids = doc_ids[:limit]

        for doc_id in doc_ids:
            limiter.wait()
            page_url = f"{base}/{settings.locale_tpop}/document/{doc_id}/"
            try:
                html = client.get(page_url)
                html.raise_for_status()
                entries.extend(
                    parse_tpop_document_html(
                        html.text,
                        document_id=doc_id,
                        page_url=page_url,
                        base_url=base,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] skip TPOP doc {doc_id}: {exc}")
    return entries
