# Hieratica

*Riconoscimento di segni **ieratici** (già "PaPYrus+"). Modulo research.*

Minimal POC: **potenziamento metodologico** del workflow PaPYrus (Tabin 2022) sul dataset pubblico CC-BY ([Harvard Dataverse](https://doi.org/10.7910/dvn/d8cwvz)).

## Metodologia: MSMF-PR v4

**Multi-Scale Morphological Fusion + Prototype Reranking + PLUS/IDM ensemble + IDM multi-scala**

| Stage | Baseline | Hieratica |
|-------|----------|----------|
| 1. Filtering | aspect ratio ±0.15 (Tabin) | aspect (+ **FFT** opzionale via `PLUS_FFT` / IDM) |
| 2. Scoring | SSD su griglia 20×20 px | RRF su rank SSD a 16/20/25 px (`k=40`) |
| 3. Decision | miglior match immagine | **ensemble PLUS/IDM** (prototipo + gate IDM multi-scala + tiebreak rank) |
| 4. Retrieval | — | **IDM multi-scala 16/20/25** + MSMF, RRF su top-500 (peso IDM=3) |

**Novità v4:** l'IDM di Tabin gira a singola risoluzione (20×20). v4 lo calcola a **tre risoluzioni** (16/20/25, deformation window scalata warp 3/4/5) e fonde i ranking con RRF — sia nel retrieval boost sia nel gate di decisione. Attivabile con `MatcherMode.PLUS_V4` o `MatchConfig(idm_scales=(16,20,25))`.

Nessun training, nessun dato Museo Egizio: solo metriche precalcolate Tabin.

## Setup rapido

```bash
cd research/me-hieratica
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

me-hieratica fetch-data
me-hieratica benchmark --sample-size 500 --output data/benchmark/report.json

# profilo accuratezza: 'fast' (v3, default) o 'accurate' (v4 IDM multi-scala)
me-hieratica benchmark --sample-size 500 --quality accurate
```

`--sample-size 0` esegue LOO sull'intero dataset (~13k, più lento).

`--quality` sceglie il compromesso velocità/accuratezza: **`fast`** (v3, IDM a scala singola, ~20 min full LOO) è il default; **`accurate`** (v4, IDM multi-scala 16/20/25, ~73 min) migliora il retrieval in modo statisticamente significativo (vedi [REPORT.md](REPORT.md)). Disponibile su `benchmark` e `report`.

## Risultati (500 segni LOO, seed 42)

| Metodo | prediction top-1 | retrieval top-10 | Tempo (~500) |
|--------|------------------|------------------|--------------|
| SSD baseline 20px | 68.80% | 85.40% | ~0.6 s |
| **Hieratica MSMF-PR v3** | **76.00%** | **88.20%** | ~23 s |
| PaPYrus IDM riprodotto (no FFT) | 74.00% | 88.00% | ~5 min |
| Tabin precalc IDM+FFT (498 query) | 70.48% | 83.94% | — (riferimento) |

**Δ vs SSD (500 LOO):** +7.2 pp prediction, +2.4 pp retrieval top-10.  
**Δ vs IDM (500 LOO):** **+2.0 pp** prediction; ret@10 −0.4 pp sul campione (non rappresentativo).

**Full LOO 13.133 (v4 finale):**

| Metodo | pred@1 | ret@1 | ret@10 | Tempo |
|--------|--------|-------|--------|-------|
| **Hieratica v4 (IDM multi-scala)** | **73.57%** | **73.90%** | **86.87%** | ~73 min |
| Hieratica v3 | 73.68% | 73.59% | 86.64% | ~20 min |
| IDM riprodotto (no FFT) | 72.85% | 72.85% | 86.47% | ~55 min |
| SSD | 68.69% | — | 83.30% | ~15 s |

**Δ v4 vs IDM (McNemar appaiato, N=13133):** +0.72 pp pred (p=0.021), **+1.05 pp ret@1 (p=0.0002)**, **+0.40 pp ret@10 (p=0.0011)** — tutti significativi.

**Perché v4, non v3:** su v3 il vantaggio ret@10 vs IDM (+0.17 pp) era **statisticamente non significativo** (p=0.14, pareggio). L'IDM multi-scala trasforma quel pareggio in una vittoria significativa (v4 vs v3 su ret@10: +0.23 pp, p=0.0037) senza perdere prediction (−0.11 pp vs v3, non significativo). Dettagli in [REPORT.md](REPORT.md).

Artefatti: `data/benchmark/full_loo_plus_v4_13133.json` (v4), `full_loo_plus_v3_13133.json` (v3).

Comandi: `me-hieratica benchmark --sample-size 0` · `me-hieratica experiment --leave-text-out`

## Riferimento

Tabin (2022) riporta ~72% top-1 LOO con IDM completo (deformazione + FFT).  
Questo POC usa SSD sulle metriche precalcolate come baseline leggera; l'obiettivo è mostrare **Δ positivo** con MSMF-PR sulla stessa valutazione.

## Interfaccia dimostrativa

UI web nello stile ThothLib: si sceglie un’istanza Tabin e si esplorano predizione Gardiner + top-10 retrieval.

```bash
me-hieratica ui
# oppure: me-hieratica-ui --port 8094
```

Apri **http://127.0.0.1:8094/** · richiede `fetch-data` già eseguito.

| Area | Contenuto |
|------|-----------|
| Codice Gardiner / istanza | Query LOO sul dataset pubblico |
| Profilo | `fast` (v3) o `accurate` (v4 multi-scala) |
| Pannello sinistro | Griglia 20×20 del segno + predizione |
| Griglia a destra | Top-10 candidati (bordo verde = stessa classe GT) |

## Licenze

- Codice: stesso repo ME (POC ricerca)
- Dataset Tabin: CC-BY-4.0 — estensioni da pubblicare (come richiesto da PaPYrus)
