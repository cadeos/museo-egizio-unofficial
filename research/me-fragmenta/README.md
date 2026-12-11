# Fragmenta

*Ricomposizione di frammenti di papiro (già "ThothLib"). Modulo research.*

**Prova di concetto (POC)** per aiutare a ricomporre frammenti di papiro: genera dataset sintetici da immagini open e propone **Fragmenta**, una libreria veloce che suggerisce quali pezzi potrebbero combaciare.

---

## Per chi non è tecnico

### Il problema

Molti papiri antichi ci arrivano in **centinaia di frammenti** sciolti. Ricomporli “a mano” confrontando ogni pezzo con ogni altro è lentissimo. Servono strumenti che **restringano le possibilità** e mostrino i candidati più plausibili.

### L’idea in una frase

Invece di confrontare tutte le coppie possibili (costo quadratico), **Fragmenta** lavora in due tempi:

1. **Ricerca rapida** — individua pochi candidati promettenti guardando forma, bordi e texture.
2. **Verifica accurata** — su quei candidati controlla se i bordi di frattura e l’aspetto visivo “continuano” come in un puzzle.

È un po’ come cercare prima le viti giuste nel cassetto giusto, e solo dopo provare l’accoppiamento preciso.

### Punti di forza dell’approccio

| Punto di forza | Cosa significa in pratica |
|----------------|---------------------------|
| **Velocità su hardware modesto** | Funziona su **CPU** comune, senza GPU obbligatoria. 544 frammenti sintetici in circa **54 secondi** totali. |
| **Riduzione drastica del lavoro** | Su documenti grandi analizza circa **6.000 coppie** invece di **15.800** possibili (−62%). |
| **Segnali complementari** | Combina **profondità del bordo di frattura** (la forma del taglio, segnale principale), luminanza lungo la frattura, texture delle fibre e coerenza tra vicini. |
| **Trasparenza** | Non è una “scatola nera” unica: si possono leggere metriche intermedie (quanti join veri entrano nei candidati, quanti finiscono in top-5). |
| **Percorso verso dati reali** | Il dataset sintetico nasce da **papiri open** (Michigan APIS e TPOP del Museo Egizio), non da immagini inventate. |
| **Interfaccia per il ricercatore** | Partendo da un frammento, mostra subito i **5 candidati più plausibili** con anteprima visiva — senza dover scorrere l’intera collezione. |

### A cosa serve al ricercatore (papirologo, curatore, filologo)

Il sistema **non decide** al posto dell’esperto: **restringe lo spazio di ricerca** e mette in evidenza le coppie da guardare per prime.

| Senza strumento | Con Fragmenta + interfaccia |
|-----------------|----------------------------|
| Confronto mentale o visivo tra molti pezzi | Shortlist di **5 candidati** per ogni frammento scelto |
| Tempo speso su accostamenti improbabili | Più tempo sulla **verifica filologica** dei casi promettenti |
| Difficile tenere traccia di cosa è già stato escluso | Lista ordinata per **punteggio di affinità** (geometria + texture) |

**Flusso di lavoro tipico (POC):**

1. Si apre un **documento** (oggi: campione sintetico da TPOP open).
2. Si sceglie il **frammento di partenza** — ad esempio un pezzo isolato da ricomporre.
3. Il sistema propone **5 vicini** ordinati per probabilità di join.
4. Il ricercatore **confronta visivamente** bordi, fibre del papiro, continuità del testo e dello scriba.
5. Se un candidato è convincente, si approfondisce con gli strumenti usuali (trascrizione, confronto con edizioni, archivio fotografico).

In sintesi: Fragmenta è un **assistente di triage** — come un indice che suggerisce “guarda prima qui”, non una ricostruzione automatica del rotolo.

### Cosa **non** è (onestà sulla POC)

- È un **esperimento di ricerca in fase iniziale**: utile per esplorare idee e fare demo, ma **non ancora validato** su materiali reali annotati da esperti né integrato nei flussi di lavoro del museo.
- I test usano **frammenti sintetici**: fratture simulate da immagini digitali, con ground truth derivata dalle maschere esportate — non da ricostruzioni filologiche certificate.
- Le performance su **documenti molto grandi** (70–80 frammenti) restano **modeste**: spesso il sistema non mette il vicino vero tra i primi 5 suggerimenti.
- **Non sostituisce** il giudizio di un papirologo: propone candidati da verificare.

### Potenzialità (dove può andare)

- **Dati reali del museo**: taratura e validazione su frammenti annotati da curatori.
- **Ibrido con modelli esistenti** (es. [papyrus-matching](https://github.com/mesnico/papyrus-matching)): Fragmenta come filtro veloce + rete neurale solo sui candidati migliori.
- **Supporto alla ricomposizione**: interfaccia già disponibile per esplorare “questo frammento → 5 vicini probabili”, estendibile con anteprima dell’accostamento e note del curatore.
- **Scala**: la struttura coarse-to-fine è pensata per collezioni più grandi di quanto oggi testiamo in POC.

---

## Risultati attuali (benchmark sintetico)

Suite: **12 documenti**, **544 frammenti**, **1.270 join** noti (TPOP open, difficoltà L2).  
Hardware di riferimento: CPU, Fragmenta **v0.6.0**. Report completo: [`data/benchmark/fragmenta_suite.json`](data/benchmark/fragmenta_suite.json).

| Metrica | Valore | Significato intuitivo |
|---------|--------|------------------------|
| **Query hit @ 5** | **~61%** | Per la maggioranza dei frammenti, *almeno un* vicino vero compare tra i 5 suggerimenti. |
| Recall @ 5 (micro) | ~14% | Quota di coppie vere recuperate in top-5 (più severa: un frammento può avere più vicini). |
| MRR (primo vicino) | ~0.32 | Il primo vicino vero compare mediamente intorno al rango 3. |
| Coarse recall | ~0.57 | Quota di join veri che entrano nel pool candidati. |
| Tempo totale suite | ~60 s | Tutti i documenti, senza GPU. |
| Riduzione coppie | ~56% | Coppie effettivamente valutate vs tutte le combinazioni. |

> Nota: le metriche hanno un rumore run-to-run di ~±0.01 (matmul float32 multithread nello stage LSH; il kernel C fine è deterministico).

**Dove funziona meglio:** documenti piccoli e medi (fino a ~30 frammenti), con query hit @ 5 spesso tra **60% e 88%**.  
**Dove è più debole:** documenti molto frammentati (70+ pezzi), dove la *coarse recall* resta il tetto (molti join veri hanno geometria di frattura degradata).

---

## Interfaccia per il ricercatore

L’interfaccia web (`interfaccia/`) è il modo più immediato per **provare il sistema come lo userebbe un umano**: si parte da un frammento concreto e si esplorano i suggerimenti, non solo numeri di benchmark.

### Avvio

```bash
me-fragmenta ui
# oppure: me-fragmenta-ui --port 8093
```

Apri nel browser: **http://127.0.0.1:8093/**

### Cosa si vede

| Area | Contenuto |
|------|-----------|
| **Documento sintetico** | Elenco dei campioni generati da papiri TPOP open (es. `tpop.17.unknown_L2`, 8 frammenti). |
| **Frammento di partenza** | Il pezzo su cui si vuole trovare vicini — come quando si tiene in mano un frammento isolato. |
| **Pannello sinistro** | Anteprima del frammento selezionato. |
| **Griglia a destra** | I **5 candidati più affini**, con immagine e punteggio. |
| **Barra in basso** | Statistiche del documento (tempo di analisi, query hit@5 sul campione). |

### Come usarla (passo per passo)

1. **Scegli il documento** dal menu a tendina.
2. Clicca **Analizza documento** — Fragmenta elabora tutti i frammenti (pochi secondi su documenti piccoli, fino a ~15 s su quelli grandi).
3. **Seleziona un frammento** dal secondo menu.
4. Osserva i **5 suggerimenti**: ordinati dal più plausibile al meno plausibile.
5. Valuta a occhio continuità di **bordo**, **texture**, **inchiostro** e, dove visibile, **testo**.

### Legenda

- **Punteggio (score)** — indice interno di affinità (forma del bordo, profilo di frattura, aspetto visivo). Più alto = più plausibile per il sistema; **non** è una certezza filologica.
- **Bordo verde** — nella demo su dati sintetici, indica un vicino **corretto** secondo il ground truth automatico. Serve a **valutare** il comportamento del motore; su materiali reali questa informazione non ci sarebbe.

### Perché è utile al ricercatore umano

- **Riduce la fatica cognitiva**: invece di N−1 confronti possibili, si concentrano su 5 ipotesi.
- **Supporta l’esplorazione**: si può cambiare frammento di partenza e vedere subito come cambiano i suggerimenti.
- **Trasparente**: ogni candidato è visibile; il ricercatore mantiene il controllo della decisione finale.
- **Veloce da mostrare** in riunione o demo con il museo: nessuna riga di comando, solo browser.

### Limiti dell’interfaccia (POC)

- Funziona sui **campioni sintetici** già presenti in `data/synthetic/`.
- Non mostra ancora l’**accostamento geometrico** dei due pezzi fianco a fianco (solo anteprime separate).
- Non salva annotazioni del ricercatore (“accettato / scartato”) — estensione naturale per una fase successiva.

---

## Per sviluppatori e ricercatori

### Struttura del progetto

```
research/me-fragmenta/
├── src/fragmenta/                # Fragmenta: matcher + kernel C11
├── interfaccia/web/              # UI statica (HTML/CSS/JS)
├── src/me_fragmenta/
│   ├── interfaccia/              # API HTTP + servizio match
│   ├── benchmark/                # metriche e confronti
│   ├── synth.py                  # generazione fratture sintetiche
│   └── cli.py                    # comando me-fragmenta
└── data/
    ├── synthetic/                # frammenti + ground_truth.json
    └── benchmark/                # report JSON
```

| Modulo | Ruolo |
|--------|--------|
| **Fragmenta** (`src/fragmenta/`) | Matcher coarse-to-fine: indice LSH, profili di frattura, kernel C. |
| **interfaccia** | Server HTTP leggero + UI web: scelta frammento → top-5 vicini per il ricercatore. |
| **PapySyn-Bench** (`museo_egizio_fragmenta/`) | Harvest, sintesi, benchmark. |

### Architettura Fragmenta

```
Immagini RGBA (frammenti)
        │
        ▼
┌───────────────────┐
│ Descrittori 80-D  │  globale + 4 lati + fibre (C)
│ Profili bordo 128 │  texture lungo la frattura
│ Profili prof. 128 │  geometria di profondità del taglio
└─────────┬─────────┘
          ▼
┌───────────────────┐     N < 25 frammenti
│ Coarse retrieval  │────► scoring fine esaustivo + blend profilo
│ LSH complementare │     25 ≤ N ≤ 32 frammenti
│ + union profili   │────► fine esaustivo + blend + boost strutturali
└─────────┬─────────┘     N > 32 frammenti
          ▼               pool candidati + RRF + boost strutturali
    Top-K vicini per frammento
```

**Novità v0.5.4:** i boost strutturali (graph-consistency + mutual-NN) erano riservati ai documenti grandi (N>32). L'analisi diagnostica mostrava che nei documenti medi (26–27 frammenti) i join veri erano *già* nel pool (`coarse_recall=1.0`) ma il ranking fine li piazzava fuori dai primi 5 (`rank@5|gated` ~0.16–0.19). Estendere i boost ai documenti medi (N≥25) alza `query_hit@5` senza toccare i documenti piccoli/puliti né la velocità.

**Novità v0.6.0 — segnale geometrico di frattura.** Il kernel C esponeva già `geometric_complementary_score` (profilo di *profondità* del bordo di frattura) ma **non era usato** nella pipeline Python. Sondando i singoli segnali sui documenti grandi, la geometria di frattura ranka i join veri **~2× meglio** dei descrittori di lato/profilo usati finora (recall@5 ~0.13 vs ~0.06). Ora è integrata in due punti:

1. **Union geometrica**: il pool candidati dei documenti grandi viene arricchito con le migliori coppie per profondità di frattura → `coarse_recall` **0.48 → 0.57**.
2. **Fusione pesata**: la geometria entra nella RRF con peso 5 (segnale più preciso) su documenti medi e grandi.

A/B appaiato (3 run, geometria off vs on): **query_hit@5 0.566 → 0.606**, **recall@5 0.128 → 0.140**, **MRR 0.283 → 0.322** (il run peggiore della nuova versione supera il migliore della vecchia). Costo: +~10% tempo e riduzione coppie 62% → 56% (la union aggiunge candidati).

> ⚠️ **Cautela sul dato sintetico.** Sulle fratture sintetiche i bordi sono complementi *esatti* del taglio, quindi la geometria di frattura è particolarmente forte — più di quanto sarà su papiri reali (erosione, materiale mancante). È comunque un segnale fisicamente valido; il peso è alto ma non esclusivo (fine + profilo + coarse restano nella fusione). Da ritarare su frammenti reali annotati. Disattivabile con `geometric_fusion_weight=0`.

### Installazione

```bash
cd research/me-fragmenta
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Opzionale — benchmark contro [papyrus-matching](https://github.com/mesnico/papyrus-matching):

```bash
pip install -e ".[dev,pm]"
```

### Uso rapido

```bash
me-fragmenta status
me-fragmenta generate --source tpop_open --difficulty L2 --limit 5
me-fragmenta benchmark-thoth
me-fragmenta ui
```

**API Python:**

```python
from fragmenta import FragmentMatcher, load_rgba

paths = ["data/synthetic/tpop.17.unknown_L2/fragments/frag_00.png", ...]
run = FragmentMatcher().match_paths(paths)

for match in run.rankings[0][:5]:
    print(match.candidate, match.score)
```

### Harvest dati sorgente

| Split | Fonte | Ruolo |
|-------|-------|-------|
| Train/dev sintetico | [APIS Michigan](https://github.com/papyri/idp.data) | Volume, greco |
| Validazione POC | **TPOP open** (~130 doc. Museo Egizio) | Demo, papiri egizi |

```bash
me-fragmenta harvest-apis --limit 100
me-fragmenta harvest-tpop
```

### API interfaccia (per integrazioni)

Oltre alla UI, il server espone JSON utili per tool esterni:

| Endpoint | Metodo | Descrizione |
|----------|--------|-------------|
| `/api/samples` | GET | Elenco documenti sintetici disponibili |
| `/api/match` | POST | Analisi Fragmenta su un documento (`{"sample_id": "..."}`) |
| `/api/match/{id}/fragments/{n}` | GET | Top-5 vicini per il frammento `n` |
| `/media/{sample}/{file}` | GET | Immagine PNG del frammento |

Esempio da terminale:

```bash
curl -s http://127.0.0.1:8093/api/samples | python3 -m json.tool
```

### Metriche benchmark

- **query_hit_rate_at_5** — metrica principale per la demo: almeno un join vero in top-5 per query.
- **coarse_recall** — frazione di join veri presenti nel pool candidati.
- **recall_at_k / MRR** — metriche classiche di retrieval.

### Test

```bash
pytest tests/ -q
```

### Limitazioni tecniche

- Ground truth da **prossimità maschere** nella sintesi, non da edizione critica.
- Nessuna dipendenza GPU nel percorso standard.
- Michigan: alcune reti bloccano il download (Cloudflare); eseguire harvest in locale.

---

## Licenze dati

- **APIS Michigan**: public domain  
- **TPOP open (Museo Egizio)**: [CC0](https://collezionepapiri.museoegizio.it/en-GB/section/Papyrus-Database/Policy-on-access-and-publication-of-papyri/)

Il codice del progetto segue la licenza del repository host.
