# ME Portrait

Demo marketing: da una foto frontale del visitatore genera un **ritratto parietale egizio** (profilo rigoroso, mezzo busto) incastonato in un'immagine **9:16 stile Instagram Stories**, con **QR code** per scaricare e ricondividere dal telefono.

## Privacy e consenso

Prima di attivare la webcam l'interfaccia mostra un **consent overlay** obbligatorio che informa su:

- trattamento del volto come dato personale;
- invio a un **fornitore di servizi AI** (cloud, possibilmente extra-UE);
- assenza di archiviazione permanente (link di share temporaneo).

La fotocamera e l'API di generazione sono bloccate finché l'utente non accetta esplicitamente (checkbox + pulsante).

## Setup

```bash
cd apps/me-portrait
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp config.example.yaml config.yaml
cp .env.example .env
# Inserisci LLM_API_KEY in .env (solo per test POC)
```

## Avvio

```bash
me-portrait
```

Apri http://127.0.0.1:8092/

Per il QR in sala, imposta in `config.yaml`:

```yaml
server:
  host: "0.0.0.0"
  public_base_url: "http://192.168.x.x:8092"
```

## Provider LLM

Il modulo è **agnostico rispetto al provider**: la generazione passa da un adapter configurabile (`llm.provider` in `config.yaml`). È incluso un adapter di default per i test POC; in produzione si può sostituire con qualsiasi backend image-to-image.

## Flusso visitatore

1. Legge e accetta l'informativa privacy
2. Scansiona il QR (opzionale) per aprire l'esperienza sul telefono
3. Scatta un selfie frontale
4. Conferma **Genera ritratto** (generazione remota a pagamento)
5. Riceve l'immagine Stories + QR per scaricare/condividere

## Test (senza chiamate al provider)

```bash
pytest
```

## Struttura

```
me-portrait/
├── src/me_portrait/
│   ├── api/app.py          # FastAPI + QR + share
│   ├── generator.py        # Orchestrazione generazione
│   ├── providers/          # Adapter LLM (sostituibili)
│   ├── story_frame.py      # Composizione 1080×1920
│   └── share_store.py      # Link temporanei in memoria
└── web/                    # UI webcam + pagina download
```
