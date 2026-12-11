# PaPYrus+ — Report critico di confronto

Generato: 2026-07-16 (full LOO 13k v4 multi-scala IDM + validazione statistica McNemar)

Dataset Tabin: **13 133** segni

## Confronto diretto full LOO (13 133)

| Metodo | pred@1 | ret@1 | ret@3 | ret@10 | Singleton-excl. pred | Tempo |
|--------|--------|-------|-------|--------|----------------------|-------|
| SSD baseline | 68.69% | — | — | 83.30% | 71.83% | ~15 s |
| PaPYrus IDM (no FFT) | 72.85% | 72.85% | 82.00% | 86.47% | 76.18% | ~55 min |
| PaPYrus+ v3 | 73.68% | 73.59% | 82.17% | 86.64% | 77.05% | ~20 min |
| **PaPYrus+ v4 (IDM multi-scala 16/20/25)** | **73.57%** | **73.90%** | **82.21%** | **86.87%** | 76.94% | ~73 min |

Artefatto: `data/benchmark/full_loo_plus_v4_13133.json`
Config v4: `idm_scales=(16,20,25)` (RRF-fuse per-scala), `depth=500`, `retrieval_idm_weight=3`, `use_meta_stacking=True` (= config v3 + IDM multi-scala).

## Validazione statistica (McNemar appaiato, N=13 133)

Confronto per-query appaiato — è il punto chiave del report, perché i margini sono sottili.

### v3 vs IDM (stato precedente)

| Metrica | Δ (v3−IDM) | p McNemar | Verdetto |
|---------|-----------|-----------|----------|
| pred@1 | +0.83 pp | 0.0024 | **significativo** |
| ret@1 | +0.75 pp | 0.0040 | **significativo** |
| ret@3 | +0.17 pp | 0.35 | non significativo |
| ret@10 | +0.17 pp | 0.14 | **non significativo (pari)** |

→ Il claim "v3 batte IDM su ret@10" **non reggeva**: pareggio statistico (110 vs 88 discordanti).

### v4 vs IDM (dopo IDM multi-scala)

| Metrica | Δ (v4−IDM) | p McNemar | discordanti (v4-only / idm-only) | Verdetto |
|---------|-----------|-----------|----------------------------------|----------|
| pred@1 | +0.72 pp | 0.021 | 873 / 778 | **significativo** |
| ret@1 | +1.05 pp | 0.00024 | 764 / 626 | **altamente significativo** |
| ret@3 | +0.21 pp | 0.28 | 322 / 294 | non significativo |
| ret@10 | +0.40 pp | 0.0011 | 149 / 97 | **significativo** |

### v4 vs v3 (effetto della sola modifica IDM multi-scala)

| Metrica | Δ (v4−v3) | p McNemar | Verdetto |
|---------|-----------|-----------|----------|
| pred@1 | −0.11 pp | 0.61 | invariato (rumore) |
| ret@1 | +0.31 pp | 0.13 | positivo, ns |
| ret@10 | +0.23 pp | 0.0037 | **miglioramento significativo** |

## Cosa ha ottenuto la modifica

L'IDM di Tabin girava a **singola risoluzione (griglia 20×20)**. MSMF già dimostrava che la fusione multi-scala 16/20/25 batte l'SSD a scala singola; v4 applica lo stesso principio all'IDM (deformation window scalata: warp 3/4/5) fondendo i ranking per-scala con RRF, sia nel retrieval boost sia nel gate di decisione.

**Risultato:** il punto debole di v3 — ret@10 statisticamente pari a IDM — diventa una **vittoria significativa** (+0.40 pp su IDM, p=0.0011; +0.23 pp su v3, p=0.0037), senza costare accuratezza di prediction (−0.11 pp vs v3, non significativo; +0.72 pp vs IDM, p=0.021).

## Valutazione critica

**PaPYrus+ v4 batte l'IDM in modo statisticamente significativo su pred@1, ret@1 e ret@10** (3 metriche su 4; ret@3 positivo ma non significativo). A differenza di v3, la superiorità su ret@10 non è più un pareggio.

Costo: ~73 min (3× l'IDM sul head per le 3 scale) contro ~20 min di v3 e ~55 min dell'IDM completo. Il trade-off è accuratezza di retrieval significativa contro tempo; v3 resta l'opzione veloce quando conta solo la prediction.

Claim legittimo sul dataset Tabin pubblico CC-BY. Nessun training, nessun dato Museo Egizio.

## Limiti / passi successivi

- ret@3 resta un pareggio (p=0.28): il guadagno multi-scala si concentra su ret@1 e sulla coda ret@10.
- Non testato: k-reciprocal re-ranking sul head (atteso ulteriore guadagno retrieval), prior di metadati (provenienza/scriba) — vedi discussione strategie.
