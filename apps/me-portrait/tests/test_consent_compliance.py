from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from me_portrait.api.app import create_app
from me_portrait.config import AppConfig
from me_portrait.share_store import ShareStore
from me_portrait.story_frame import STORY_HEIGHT, STORY_WIDTH, compose_instagram_story

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


@pytest.fixture
def client():
    config = AppConfig(
        llm_api_key="test-key",
        llm_provider="default",
        image_model="gpt-image-1",
        host="127.0.0.1",
        port=8092,
        public_base_url="http://test.local:8092",
        share_ttl_minutes=120,
    )
    return TestClient(create_app(config))


def test_generate_rejects_without_consent(client):
    png = _tiny_png()
    res = client.post(
        "/api/generate",
        data={"consent_accepted": "false", "consent_version": "1"},
        files={"photo": ("photo.png", png, "image/png")},
    )
    assert res.status_code == 403


def test_generate_rejects_missing_consent_field(client):
    png = _tiny_png()
    res = client.post(
        "/api/generate",
        files={"photo": ("photo.png", png, "image/png")},
    )
    assert res.status_code == 422


def test_app_js_blocks_camera_without_consent():
    source = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert "consentGiven = false" in source
    assert "getUserMedia" in source
    assert "Consent required" in source
    assert re.search(r"if\s*\(\s*!consentGiven\s*\)", source)


def test_index_html_has_consent_before_app():
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    consent_pos = html.index("consent-overlay")
    app_pos = html.index('id="app"')
    assert consent_pos < app_pos
    assert "fornitore di servizi AI" in html
    assert "fuori dello Spazio Economico Europeo" in html or "al di fuori dello Spazio Economico Europeo" in html or "extra-UE" in html


def test_story_frame_dimensions():
    portrait = Image.new("RGB", (800, 800), (180, 140, 90))
    png = compose_instagram_story(portrait)
    out = Image.open(__import__("io").BytesIO(png))
    assert out.size == (STORY_WIDTH, STORY_HEIGHT)


def test_share_store_expiry():
    store = ShareStore(ttl_seconds=1)
    token = store.put(b"png-data")
    assert store.get(token) is not None
    import time

    time.sleep(1.1)
    assert store.get(token) is None


def _tiny_png() -> bytes:
    import io

    img = Image.new("RGB", (32, 32), (200, 180, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
