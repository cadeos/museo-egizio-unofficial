from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = _ROOT


@dataclass(frozen=True)
class McpServerConfig:
    command: str
    args: list[str] = field(default_factory=list)

    def resolved_command(self) -> str:
        path = Path(self.command)
        if path.is_absolute():
            return str(path)
        return str((_ROOT / path).resolve())


@dataclass(frozen=True)
class AppConfig:
    openai_api_key: str
    openai_model: str
    openai_temperature: float
    host: str
    port: int
    dev_mode: bool
    pricing_models: dict[str, dict[str, float]]
    mcp_papiri: McpServerConfig
    mcp_collezioni: McpServerConfig
    mcp_sito: McpServerConfig

    @classmethod
    def load(cls, config_path: Path | None = None) -> AppConfig:
        load_dotenv(_ROOT / ".env")
        path = config_path or _ROOT / "config.yaml"
        if not path.exists():
            path = _ROOT / "config.example.yaml"

        raw: dict[str, Any] = {}
        if path.exists():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        openai_cfg = raw.get("openai", {})
        server_cfg = raw.get("server", {})
        pricing_cfg = raw.get("pricing", {})
        mcp_cfg = raw.get("mcp", {})

        api_key = os.getenv("OPENAI_API_KEY") or openai_cfg.get("api_key") or ""
        papiri = mcp_cfg.get("papiri", {})
        collezioni = mcp_cfg.get("collezioni", {})
        sito = mcp_cfg.get("sito", {})

        return cls(
            openai_api_key=api_key.strip(),
            openai_model=openai_cfg.get("model", "gpt-5"),
            openai_temperature=float(openai_cfg.get("temperature", 0.3)),
            host=server_cfg.get("host", "127.0.0.1"),
            port=int(server_cfg.get("port", 8080)),
            dev_mode=bool(server_cfg.get("dev", False)),
            pricing_models={
                str(key): {
                    "input": float(values.get("input", 0)),
                    "output": float(values.get("output", 0)),
                }
                for key, values in (pricing_cfg.get("models") or {}).items()
                if isinstance(values, dict)
            },
            mcp_papiri=McpServerConfig(
                command=papiri.get(
                    "command",
                    "../me-papiri-mcp/.venv/bin/me-papiri-mcp",
                ),
                args=list(papiri.get("args", [])),
            ),
            mcp_collezioni=McpServerConfig(
                command=collezioni.get(
                    "command",
                    "../me-collezioni-mcp/.venv/bin/me-collezioni-mcp",
                ),
                args=list(collezioni.get("args", [])),
            ),
            mcp_sito=McpServerConfig(
                command=sito.get(
                    "command",
                    "../me-sito-mcp/.venv/bin/me-sito-mcp",
                ),
                args=list(sito.get("args", [])),
            ),
        )

    def validate_mcp(self) -> None:
        for label, cfg in [
            ("papiri", self.mcp_papiri),
            ("collezioni", self.mcp_collezioni),
            ("sito", self.mcp_sito),
        ]:
            cmd = Path(cfg.resolved_command())
            if not cmd.exists():
                raise FileNotFoundError(
                    f"MCP {label} non trovato: {cmd}. Installa il pacchetto MCP corrispondente."
                )

    def validate(self) -> None:
        if not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY mancante. Impostala in .env o in config.yaml (openai.api_key)."
            )
        self.validate_mcp()
