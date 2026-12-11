# me-sito-mcp — Museo Egizio sito istituzionale MCP

MCP server per contenuti editoriali e istituzionali da **museoegizio.it** (API WordPress su `api.museoegizio.it`).

## Tool

- `sito_search_content` — ricerca testuale (storia, ricerca, notizie, pagine tematiche)
- `sito_get_content` — testo completo di una pagina
- `sito_list_content_types` — sezioni disponibili
- `sito_rate_limit_status`

## Installazione

```bash
cd connectors/me-sito-mcp
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Test

```bash
pytest
LIVE_TESTS=1 pytest -m live
```
