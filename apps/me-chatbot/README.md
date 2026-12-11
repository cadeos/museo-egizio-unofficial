# me-chatbot

_(già `museo-egizio-chatbot`)_

Chatbot web con agente [Strands](https://strandsagents.com/) model-agnostic (OpenAI GPT) che usa tre MCP:

- **Papiri** → [`connectors/me-papiri-mcp`](../../connectors/me-papiri-mcp)
- **Reperti** → [`connectors/me-collezioni-mcp`](../../connectors/me-collezioni-mcp)
- **Sito istituzionale** → [`connectors/me-sito-mcp`](../../connectors/me-sito-mcp)

Solo contenuti **open access**, senza registrazione.

## Setup

```bash
# 1. MCP già installati nelle cartelle sorelle
cd ../../connectors/me-papiri-mcp && python -m venv .venv && .venv/bin/pip install -e .
cd ../../connectors/me-collezioni-mcp && python -m venv .venv && .venv/bin/pip install -e .

# 2. Chatbot
cd ../../apps/me-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 3. Configurazione
cp config.example.yaml config.yaml
cp .env.example .env
# Inserisci OPENAI_API_KEY in .env
```

## Avvio

```bash
source .venv/bin/activate
me-chatbot
# oppure: python -m me_chatbot.main
```

Apri http://127.0.0.1:8080

## Struttura

```
apps/me-chatbot/
├── config.yaml          # chiave GPT + path MCP
├── src/me_chatbot/
│   ├── agent/           # Strands + runtime MCP (vedi agent/SYSTEM_PROMPT.md)
│   ├── api/             # FastAPI
│   └── config.py
└── web/                 # UI chat (stile portali museo)
```

## API

- `GET /api/health`
- `GET /api/catalogues`
- `POST /api/chat` — `{ "message": "...", "catalogue": "papiri|collezioni|both", "session_id": null }`
