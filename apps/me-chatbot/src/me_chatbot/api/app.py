from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..agent.runtime import AgentRuntime
from ..config import AppConfig, PROJECT_ROOT

logger = logging.getLogger(__name__)

_WEB_DIR = PROJECT_ROOT / "web"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    stream: bool = True


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    stop_reason: str | None = None


def create_app(config: AppConfig | None = None) -> FastAPI:
    config = config or AppConfig.load()
    runtime = AgentRuntime(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            config.validate_mcp()
            runtime.start()
            yield
        finally:
            runtime.stop()

    app = FastAPI(
        title="Museo Egizio Chat",
        description="Chatbot POC con Strands + MCP (papiri, reperti, sito)",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if (_WEB_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=_WEB_DIR / "assets"), name="assets")

    @app.get("/")
    async def index():
        index_path = _WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(404, "UI non trovata")
        return FileResponse(index_path)

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "model": config.openai_model,
            "dev_mode": config.dev_mode,
            "sources": [
                "collezionepapiri.museoegizio.it",
                "collezioni.museoegizio.it",
                "museoegizio.it",
            ],
            "open_access_only": True,
            "openai_configured": bool(config.openai_api_key),
        }

    @app.post("/api/chat")
    async def chat(body: ChatRequest):
        try:
            config.validate()
            if body.stream:
                return StreamingResponse(
                    _sse_stream(runtime, body.message, body.session_id),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )
            result = runtime.chat(body.message, body.session_id)
            return ChatResponse(**result)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            logger.exception("chat error")
            raise HTTPException(500, str(exc)) from exc

    return app


async def _sse_stream(runtime: AgentRuntime, message: str, session_id: str | None):
    try:
        async for event in runtime.chat_stream(message, session_id):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
