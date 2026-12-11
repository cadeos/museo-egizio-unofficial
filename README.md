# Museo Egizio Toolkit (Unofficial)

> [!IMPORTANT]
> **Independent, unofficial project.** It is not affiliated with, endorsed by, or sponsored by the Museo Egizio (Turin).
> "Museo Egizio" is named only to say which public catalogues this code works with.

Small, self-contained prototypes built around the **open access catalogues of the [Museo Egizio](https://www.museoegizio.it/)**: visitor experiences, computer-vision research on papyri and hieratic signs, and [MCP](https://modelcontextprotocol.io/) servers that let AI agents search the catalogues.

*Prototipi indipendenti e non ufficiali, costruiti sui cataloghi open access del Museo Egizio di Torino.*

## Why

Digital humanities work on large, messy corpora: fragmentary papyri, hieratic signs, museum catalogues. AI is most useful here not to replace the expert (papyrologist, curator, philologist) but to **narrow the search space** and show what to look at first.

The whole repository was built end-to-end with AI agents, from catalogue exploration to method design, implementation, benchmarks and this documentation.

## What's inside

```
apps/         visitor-facing demos
research/     computer-vision experiments
connectors/   MCP servers for the catalogues
```

### Apps
| Module | What it does |
|---|---|
| [me-chatbot](apps/me-chatbot/) | Chat agent that answers questions using the three MCP connectors. |
| [me-gods](apps/me-gods/) | Dashboard of where Egyptian deities are attested, plus a syncretism graph ([Trismegistos](https://www.trismegistos.org/)). |
| [me-quest](apps/me-quest/) | Mobile treasure hunt along a museum visit path. |
| [me-portrait](apps/me-portrait/) | Wall-painting-style portrait from a webcam photo. |

### Research
| Module | Problem | Key result |
|---|---|---|
| [me-hieratica](research/me-hieratica/) | Recognising **hieratic** signs (Gardiner codes), extending PaPYrus (Tabin 2022). | A multi-scale IDM beats the reference IDM on pred@1, ret@1 and ret@10 (McNemar-significant). |
| [me-fragmenta](research/me-fragmenta/) | Matching **papyrus fragments**. | Coarse-to-fine triage on CPU, ~350× faster than the neural baseline; fracture geometry lifts query-hit@5 from ~0.55 to ~0.61. |

### Connectors (MCP)
| Module | Catalogue |
|---|---|
| [me-papiri-mcp](connectors/me-papiri-mcp/) | [Papyrus collection](https://collezionepapiri.museoegizio.it/): papyri, manuscripts, ostraca |
| [me-collezioni-mcp](connectors/me-collezioni-mcp/) | [Object collection](https://collezioni.museoegizio.it/) (CC0 images) |
| [me-sito-mcp](connectors/me-sito-mcp/) | [museoegizio.it](https://www.museoegizio.it/): institutional content |

The connectors make targeted queries only: strict rate limits, caching, no bulk scraping. Please respect the museum's access policies when you use them.

## Quick start

Every module is standalone, with its own `pyproject.toml` and README:

```bash
cd <module-folder>
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Modules that need an API key (for example `me-chatbot`) read it from a local `.env` or `config.yaml`. Copy the `*.example` template and add your own key. Never commit it.

## Data

Heavy datasets and model weights are **not** in the repository. Each module explains how to download or generate them (`me-hieratica fetch-data`, `me-fragmenta generate`, …). Small benchmark result files are kept as documentation.

## License

Code is released under the [MIT License](LICENSE). Copyright © 2026 cadeos. You can use, modify and redistribute it, as long as you keep the copyright notice.

Images and data keep their own licenses, listed in [THIRD_PARTY.md](THIRD_PARTY.md). Catalogue content belongs to the Museo Egizio.
