from __future__ import annotations

import base64
import io
import logging

import qrcode
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import AppConfig
from ..generator import PortraitGenerator
from ..share_store import ShareStore

from ..config import PROJECT_ROOT

logger = logging.getLogger(__name__)

_WEB_DIR = PROJECT_ROOT / "web"


class GenerateResponse(BaseModel):
    share_token: str
    share_url: str
    image_base64: str = Field(description="PNG story in base64")


def create_app(config: AppConfig | None = None) -> FastAPI:
    config = config or AppConfig.load()
    share_store = ShareStore(ttl_seconds=config.share_ttl_minutes * 60)

    app = FastAPI(
        title="ME Portrait",
        description="Ritratto parietale egizio da webcam — POC marketing",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if (_WEB_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=_WEB_DIR / "assets"), name="assets")

    def _public_base(request: Request) -> str:
        if config.public_base_url:
            return config.public_base_url
        scheme = request.headers.get("x-forwarded-proto", request.url.scheme)
        host = request.headers.get("x-forwarded-host", request.headers.get("host", "127.0.0.1"))
        return f"{scheme}://{host}".rstrip("/")

    @app.get("/styles.css")
    async def styles():
        path = _WEB_DIR / "styles.css"
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="text/css")

    @app.get("/app.js")
    async def app_js():
        path = _WEB_DIR / "app.js"
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="application/javascript")

    @app.get("/share.js")
    async def share_js():
        path = _WEB_DIR / "share.js"
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="application/javascript")

    @app.get("/")
    async def index():
        index_path = _WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(404, "UI non trovata")
        return FileResponse(index_path)

    @app.get("/share/{token}")
    async def share_page(token: str):
        entry = share_store.get(token)
        if entry is None:
            raise HTTPException(404, "Link scaduto o non valido")
        share_html = _WEB_DIR / "share.html"
        if not share_html.exists():
            raise HTTPException(404, "Pagina share non trovata")
        return FileResponse(share_html)

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "llm_provider": config.llm_provider,
            "image_model": config.image_model,
            "llm_configured": bool(config.llm_api_key),
            "share_ttl_minutes": config.share_ttl_minutes,
        }

    @app.get("/api/session-url")
    async def session_url(request: Request):
        return {"url": f"{_public_base(request)}/"}

    @app.get("/api/qr")
    async def qr_code(data: str, request: Request):
        if not data:
            raise HTTPException(400, "Parametro data obbligatorio")
        base = _public_base(request)
        if data.startswith("/"):
            data = f"{base}{data}"
        img = qrcode.make(data)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.get("/api/share/{token}/meta")
    async def share_meta(token: str, request: Request):
        entry = share_store.get(token)
        if entry is None:
            raise HTTPException(404, "Link scaduto o non valido")
        base = _public_base(request)
        return {
            "token": token,
            "image_url": f"{base}/api/share/{token}/image",
            "expires_at": entry.expires_at,
        }

    @app.get("/api/share/{token}/image")
    async def share_image(token: str):
        entry = share_store.get(token)
        if entry is None:
            raise HTTPException(404, "Link scaduto o non valido")
        return Response(
            content=entry.image_png,
            media_type="image/png",
            headers={
                "Content-Disposition": f'inline; filename="museo-egizio-ritratto-{token[:8]}.png"',
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/generate", response_model=GenerateResponse)
    async def generate(
        request: Request,
        photo: UploadFile = File(...),
        consent_accepted: str = Form(...),
        consent_version: str = Form(default="1"),
    ):
        if consent_accepted.lower() not in ("true", "1", "yes"):
            raise HTTPException(
                403,
                "Consenso al trattamento dati non fornito. "
                "È necessario accettare prima di procedere.",
            )

        try:
            config.validate()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        if not photo.content_type or not photo.content_type.startswith("image/"):
            raise HTTPException(400, "Il file caricato deve essere un'immagine.")

        photo_bytes = await photo.read()
        if len(photo_bytes) == 0:
            raise HTTPException(400, "Immagine vuota.")
        if len(photo_bytes) > 8 * 1024 * 1024:
            raise HTTPException(400, "Immagine troppo grande (max 8 MB).")

        logger.info(
            "Generazione ritratto consent_version=%s size=%d",
            consent_version,
            len(photo_bytes),
        )

        try:
            generator = PortraitGenerator(config)
            story_png = generator.generate_story_png(photo_bytes)
        except Exception as exc:
            logger.exception("generazione fallita")
            raise HTTPException(500, f"Generazione non riuscita: {exc}") from exc

        token = share_store.put(story_png)
        base = _public_base(request)
        share_url = f"{base}/share/{token}"

        return GenerateResponse(
            share_token=token,
            share_url=share_url,
            image_base64=base64.b64encode(story_png).decode("ascii"),
        )

    return app
