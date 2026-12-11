from __future__ import annotations

# Etichette comprensibili per l'utente (mai "MCP" o nomi tecnici tool).

_SOURCE_BY_PREFIX = {
    "papiri_": "Catalogo papiri",
    "collezioni_": "Collezione reperti",
    "sito_": "Sito del Museo Egizio",
}

_ACTION_LABELS: dict[str, str] = {
    "papiri_search_papyri": "Ricerca tra i papiri",
    "papiri_get_papyrus": "Lettura scheda papiro",
    "papiri_list_public_papyri": "Elenco papiri open access",
    "papiri_list_search_filters": "Consultazione filtri di ricerca",
    "collezioni_search_objects": "Ricerca tra i reperti",
    "collezioni_get_object": "Lettura scheda reperto",
    "collezioni_list_objects": "Elenco reperti",
    "collezioni_list_search_filters": "Consultazione filtri di ricerca",
    "sito_search_content": "Ricerca sul sito istituzionale",
    "sito_get_content": "Lettura pagina del sito",
    "sito_list_content_types": "Consultazione sezioni del sito",
}

_HIDDEN_TOOLS = frozenset(
    {
        "papiri_rate_limit_status",
        "collezioni_rate_limit_status",
        "sito_rate_limit_status",
    }
)


def describe_tool(tool_name: str) -> dict[str, str] | None:
    if tool_name in _HIDDEN_TOOLS:
        return None

    action = _ACTION_LABELS.get(tool_name)
    source = None
    for prefix, label in _SOURCE_BY_PREFIX.items():
        if tool_name.startswith(prefix):
            source = label
            break

    if not source:
        return None

    if not action:
        action = "Consultazione in corso"

    return {"source": source, "action": action, "tool": tool_name}
