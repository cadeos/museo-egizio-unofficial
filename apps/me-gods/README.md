# Museo Egizio — Gods Dashboard

Dashboard interattiva delle **attestazioni di divinità egizie per luogo**, da [Trismegistos TM Places](https://www.trismegistos.org/geo/): per ogni luogo con la sezione «Gods in this toponym», un punto sulla mappa e grafo di sincretismo per area.

Stile grafico: mappa fisica, accenti dorati, pannello grafo a destra.

## Setup

```bash
cd apps/me-gods
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Bootstrap dati

Prepara `data/attestations.json` da `data/place_gods.json` (luoghi TM Places con dei collegati), scaricando le coordinate via **GeoResponder** (API pubblica):

```bash
me-gods-bootstrap
# oppure senza richieste di rete (fallirà senza coordinate cached):
me-gods-bootstrap --no-fetch-geo
```

### Estendere i dati

1. Apri una scheda TM Place, es. [place/2312](https://www.trismegistos.org/place/2312) (Dendera → Hathor)
2. Copia TM Geo ID, nome luogo e dio dalla sezione **Gods in this toponym**
3. Aggiungi una voce in `data/place_gods.json`
4. Rigenera: `me-gods-bootstrap --force`

## Avvio dashboard

```bash
me-gods
```

Apri http://127.0.0.1:8092

## Layout

| Zona | Contenuto |
|------|-----------|
| Sinistra | Mappa Egitto (tile fisica Esri) + slider raggio selezione |
| Destra | Grafo di sincretismo + scheda divinità selezionata |

## Struttura

| File / cartella | Ruolo |
|-----------------|--------|
| `data/place_gods.json` | Luoghi TM Places con dei collegati (curato da schede web) |
| `data/attestations.json` | Dataset generato dal bootstrap (attestazioni luogo ↔ dio) |
| `data/syncretism_edges.json` | Grafo curato di sincretismo tra divinità (riferimenti TM Gods) |
| `data/god_profiles.json` | Schede descrittive e immagini per il pannello dettaglio |
| `scripts/fetch_god_images.py` | Utility: scarica illustrazioni da Wikimedia Commons |
| `web/` | Frontend statico (Leaflet + grafo) |
| `web/images/gods/` | Illustrazioni locali referenziate da `god_profiles.json` |

## Fonti dati

- **Attestazioni geografiche:** [TM Places](https://www.trismegistos.org/geo/) — sezione «Gods in this toponym» + GeoResponder
- **Grafo sincretismo:** curato manualmente, con link alle schede [TM Gods](https://www.trismegistos.org/god/about.php)
- **Illustrazioni:** [Wikimedia Commons](https://commons.wikimedia.org/) (pubblic domain / CC)

## Note

- Non è un prodotto ufficiale del museo né di Trismegistos.
- Le liste complete su TM Places possono richiedere abbonamento; il bootstrap usa la sezione «Gods in this toponym» curata manualmente in `place_gods.json`.
- GeoResponder (`dataservices/georesponder/`) è l'API usata per coordinate e metadati luogo.
- Per aggiornare i dati: `me-gods-bootstrap --force`
- Licenza dati Trismegistos: [CC BY-SA](https://www.trismegistos.org/dataservices/)
