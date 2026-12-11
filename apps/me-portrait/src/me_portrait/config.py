from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = _ROOT
CHATBOT_ROOT = _ROOT.parent / "me-chatbot"

EGYPTIAN_PROMPT = (
    "Transform this person into an ancient Egyptian tomb wall painting "
    "(pittura parietale, New Kingdom XVIII dynasty style). "
    "Strict profile view facing left, half-bust from chest upward. "
    "Flat perspective, bold black outlines, limited earth-tone palette "
    "(ochre, terracotta, teal, cream, burnt sienna). "
    "Stylized Egyptian artistic convention but keep the person recognizable "
    "from the reference photo. No modern clothing, jewelry, or objects. "
    "Limestone wall texture background. Museum-quality archaeological illustration."
)


@dataclass(frozen=True)
class AppConfig:
    llm_api_key: str
    llm_provider: str
    image_model: str
    host: str
    port: int
    public_base_url: str
    share_ttl_minutes: int

    @classmethod
    def load(cls, config_path: Path | None = None) -> AppConfig:
        load_dotenv(_ROOT / ".env")
        path = config_path or _ROOT / "config.yaml"
        if not path.exists():
            path = _ROOT / "config.example.yaml"

        raw: dict[str, Any] = {}
        if path.exists():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        llm_cfg = raw.get("llm", raw.get("openai", {}))
        server_cfg = raw.get("server", {})
        share_cfg = raw.get("share", {})

        api_key = cls._resolve_api_key(llm_cfg.get("api_key") or "")

        return cls(
            llm_api_key=api_key,
            llm_provider=llm_cfg.get("provider", "default"),
            image_model=llm_cfg.get("image_model", "gpt-image-1"),
            host=server_cfg.get("host", "0.0.0.0"),
            port=int(server_cfg.get("port", 8092)),
            public_base_url=(server_cfg.get("public_base_url") or "").rstrip("/"),
            share_ttl_minutes=int(share_cfg.get("ttl_minutes", 120)),
        )

    @staticmethod
    def _resolve_api_key(config_key: str) -> str:
        for candidate in (
            os.getenv("LLM_API_KEY"),
            os.getenv("IMAGE_API_KEY"),
            config_key,
            os.getenv("OPENAI_API_KEY"),
        ):
            if candidate and str(candidate).strip():
                return str(candidate).strip()
        chatbot_config = CHATBOT_ROOT / "config.yaml"
        if chatbot_config.exists():
            raw = yaml.safe_load(chatbot_config.read_text(encoding="utf-8")) or {}
            llm_cfg = raw.get("llm", raw.get("openai", {}))
            return (llm_cfg.get("api_key") or "").strip()
        return ""

    def validate(self) -> None:
        if not self.llm_api_key:
            raise ValueError(
                "LLM_API_KEY mancante. Impostala in .env o in config.yaml (llm.api_key)."
            )
