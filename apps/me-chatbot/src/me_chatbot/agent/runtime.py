from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass

from mcp import StdioServerParameters, stdio_client
from strands import Agent
from strands.models.openai import OpenAIModel
from strands.tools.mcp import MCPClient

from ..config import AppConfig
from .prompts import SYSTEM_PROMPT
from .sources import describe_tool
from .usage import build_usage_report

logger = logging.getLogger(__name__)


@dataclass
class ChatSession:
    session_id: str
    agent: Agent


class AgentRuntime:
    """Gestisce connessioni MCP persistenti e sessioni chat Strands."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._papiri_mcp = MCPClient(
            lambda: stdio_client(
                StdioServerParameters(
                    command=config.mcp_papiri.resolved_command(),
                    args=config.mcp_papiri.args,
                )
            ),
            prefix="papiri",
        )
        self._collezioni_mcp = MCPClient(
            lambda: stdio_client(
                StdioServerParameters(
                    command=config.mcp_collezioni.resolved_command(),
                    args=config.mcp_collezioni.args,
                )
            ),
        )
        self._sito_mcp = MCPClient(
            lambda: stdio_client(
                StdioServerParameters(
                    command=config.mcp_sito.resolved_command(),
                    args=config.mcp_sito.args,
                )
            ),
        )
        self._started = False
        self._lock = threading.Lock()
        self._sessions: dict[str, ChatSession] = {}

    def start(self) -> None:
        if self._started:
            return
        logger.info("Avvio MCP papiri…")
        self._papiri_mcp.__enter__()
        logger.info("Avvio MCP collezioni…")
        self._collezioni_mcp.__enter__()
        logger.info("Avvio MCP sito…")
        self._sito_mcp.__enter__()
        self._started = True
        logger.info("MCP pronti.")

    def stop(self) -> None:
        if not self._started:
            return
        self._sito_mcp.__exit__(None, None, None)
        self._collezioni_mcp.__exit__(None, None, None)
        self._papiri_mcp.__exit__(None, None, None)
        self._started = False
        self._sessions.clear()

    def _all_tools(self) -> list:
        return (
            self._papiri_mcp.list_tools_sync()
            + self._collezioni_mcp.list_tools_sync()
            + self._sito_mcp.list_tools_sync()
        )

    def _openai_params(self) -> dict:
        model = self.config.openai_model
        if model.startswith("gpt-5") or model.startswith("o"):
            return {"reasoning_effort": "low"}
        return {"temperature": self.config.openai_temperature}

    def _build_agent(self) -> Agent:
        model = OpenAIModel(
            client_args={"api_key": self.config.openai_api_key},
            model_id=self.config.openai_model,
            params=self._openai_params(),
        )
        return Agent(
            model=model,
            tools=self._all_tools(),
            system_prompt=SYSTEM_PROMPT,
        )

    def get_or_create_session(self, session_id: str | None) -> ChatSession:
        if not self._started:
            raise RuntimeError("AgentRuntime non avviato.")

        with self._lock:
            sid = session_id or str(uuid.uuid4())
            existing = self._sessions.get(sid)
            if existing:
                return existing

            session = ChatSession(session_id=sid, agent=self._build_agent())
            self._sessions[sid] = session
            return session

    def chat(self, message: str, session_id: str | None) -> dict:
        session = self.get_or_create_session(session_id)
        result = session.agent(message)
        return {
            "session_id": session.session_id,
            "reply": _extract_text(result),
            "stop_reason": str(result.stop_reason),
        }

    async def chat_stream(self, message: str, session_id: str | None):
        session = self.get_or_create_session(session_id)
        announced_tools: set[str] = set()
        agent_result = None
        reasoning_active = False

        yield {"type": "status", "phase": "processing"}

        async for event in session.agent.stream_async(message):
            if isinstance(event, dict) and "result" in event:
                agent_result = event["result"]

            if _is_reasoning_event(event):
                if not reasoning_active:
                    reasoning_active = True
                    yield {"type": "status", "phase": "reasoning"}
                continue

            for source_event in _extract_source_events(event, announced_tools):
                if reasoning_active:
                    reasoning_active = False
                    yield {"type": "status", "phase": "tools"}
                yield source_event

            chunk = _extract_text_chunk(event)
            if chunk:
                if reasoning_active:
                    reasoning_active = False
                    yield {"type": "status", "phase": "responding"}
                yield {"type": "token", "content": chunk}

        reply = _extract_text(agent_result) if agent_result else ""
        done: dict = {
            "type": "done",
            "session_id": session.session_id,
            "reply": reply,
        }
        usage_report = build_usage_report(
            agent_result,
            model=self.config.openai_model,
            custom_pricing=self.config.pricing_models or None,
        )
        if usage_report:
            done["usage"] = usage_report
        yield done


def _extract_text(result) -> str:
    message = result.message
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        content = message.get("content", [])
        return "".join(block.get("text", "") for block in content if block.get("text"))
    if hasattr(message, "content"):
        parts = []
        for block in message.content or []:
            if isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
            elif hasattr(block, "text"):
                parts.append(block.text)
        return "".join(parts)
    return str(message)


def _is_reasoning_event(event) -> bool:
    if not isinstance(event, dict):
        return False
    return bool(event.get("reasoning")) and (
        event.get("reasoningText") is not None or "reasoningContent" in (event.get("delta") or {})
    )


def _extract_text_chunk(event) -> str | None:
    if not isinstance(event, dict):
        return None
    if event.get("type") == "tool_use_stream":
        return None
    if _is_reasoning_event(event):
        return None
    # ModelStreamChunkEvent (chiave "event") duplica TextStreamEvent: ignorare.
    if "event" in event:
        return None
    if "data" not in event or not isinstance(event["data"], str):
        return None
    delta = event.get("delta")
    if not isinstance(delta, dict) or "text" not in delta:
        return None
    return event["data"]


def _extract_source_events(event, announced_tools: set[str]) -> list[dict]:
    events: list[dict] = []
    tool_name = _tool_name_from_event(event)
    if not tool_name or tool_name in announced_tools:
        return events

    described = describe_tool(tool_name)
    if not described:
        return events

    announced_tools.add(tool_name)
    events.append({"type": "source", **described})
    return events


def _tool_name_from_event(event) -> str | None:
    if isinstance(event, dict):
        if event.get("type") == "tool_use_stream":
            current = event.get("current_tool_use") or {}
            name = current.get("name")
            return str(name) if name else None

        nested = event.get("event")
        if isinstance(nested, dict):
            start = nested.get("contentBlockStart", {}).get("start", {})
            tool_use = start.get("toolUse") if isinstance(start, dict) else None
            if isinstance(tool_use, dict) and tool_use.get("name"):
                return str(tool_use["name"])

        message = event.get("message")
        if isinstance(message, dict):
            for block in message.get("content", []):
                if isinstance(block, dict) and block.get("toolUse"):
                    return str(block["toolUse"].get("name", "")) or None
        return None

    if hasattr(event, "current_tool_use"):
        current = event.current_tool_use
        if isinstance(current, dict) and current.get("name"):
            return str(current["name"])
    return None
