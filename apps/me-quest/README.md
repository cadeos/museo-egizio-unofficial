# Museo Egizio — Quest

*Modulo `me-quest` (già `me-treasure-hunt`).*

Demo mobile-first di caccia al tesoro nel percorso di visita del [Museo Egizio](https://www.museoegizio.it/).

L'utente sceglie un percorso (italiano o inglese), legge indizi in rima e inserisce password trovate osservando reperti e papiri in esposizione. I percorsi sono definiti in JSON con schema dedicato per validazione.

## Percorsi POC

| ID | Lingua | Indizi | Tema |
|----|--------|--------|------|
| `sentiero-drovetti` | IT | 8 | Percorso di visita ufficiale, cronologico |
| `drovetti-trail` | EN | 8 | Stesso percorso in inglese |

**Ordine di visita rispettato:** Piano 3 (Galleria della Scrittura) → Piano 2 (Predinastica / Iti e Neferu) → Piano 1 (Kha, Canone Reale, Maya) → Piano Terra (Galleria dei Re).

**Tipi di indizio variati:** grafia, tipo di mummificazione, animale in pittura, nome proprio, conteggio, pigmento, regina, divinità — nessuna ripetizione dello schema «quale materiale».

I reperti sono verificati sui cataloghi open access (`collezioni.museoegizio.it`, `collezionepapiri.museoegizio.it`) tramite MCP.

## Installazione

```bash
cd apps/me-quest
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Validazione percorsi

```bash
me-quest-validate
```

Verifica schema JSON, sequenza step, password e flag `on_display`.

## Avvio demo

```bash
me-quest
```

Apri http://127.0.0.1:8091/ — ottimizzato per smartphone (max-width 480px, safe areas).

## Formato JSON

Ogni percorso (`data/paths/*.json`) contiene:

```json
{
  "version": 1,
  "id": "sentiero-drovetti",
  "locale": "it",
  "title": "...",
  "clues": [
    {
      "id": "clue-01",
      "step": 1,
      "room": "Piano -1 · Sala 01",
      "riddle": "Indizio in rima…",
      "password": "steatite",
      "accept": ["steatite", "pietra verde"],
      "hint": "Suggerimento opzionale",
      "success": "Messaggio dopo risposta corretta",
      "source": {
        "catalog": "collezioni",
        "inventory_number": "Cat. 23",
        "material_id": "Cat_23",
        "title": "Statuetta del dio Osiride",
        "location": "Museo / Piano -1 / Sala 01 / Vetrina 04",
        "on_display": true
      }
    }
  ]
}
```

La validazione password nel browser normalizza maiuscole/minuscole e accenti; `accept` elenca sinonimi ammessi.

## Licenza

Prototipo di ricerca — dati e immagini del Museo Egizio. Vedi [README principale](../README.md).
