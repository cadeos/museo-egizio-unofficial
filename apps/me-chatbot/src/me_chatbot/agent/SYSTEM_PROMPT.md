# System prompt del chatbot

Il system prompt è definito in [`prompts.py`](prompts.py) e viene passato all'agente Strands all'avvio di ogni sessione. Non è un modulo software autonomo: è l'insieme di istruzioni che guida *come* l'agente interroga i tre MCP (papiri, reperti, sito) e *come* presenta i risultati.

Questo documento spiega la logica del prompt e i disguidi tipici della ricerca egittologica che cerca di evitare, con esempi reali verificati sui cataloghi open access del Museo Egizio.

## Cosa fa il chatbot oggi

L'agente dispone di tool MCP per:

| Fonte | Sito | Uso tipico |
|-------|------|------------|
| Papiri | [collezionepapiri.museoegizio.it](https://collezionepapiri.museoegizio.it/) | Testi, script, tipologia, traduzione parziale |
| Reperti | [collezioni.museoegizio.it](https://collezioni.museoegizio.it/) | Oggetti fisici, materiali, sala, bibliografia |
| Sito | [museoegizio.it](https://www.museoegizio.it/) | Storia della collezione, ricerca, notizie |

Il prompt non sostituisce i cataloghi: li disciplina. Impone citazioni, distinzione tra fonti, rispetto dei rate limit e — soprattutto — modi di ragionare che riducono errori concettuali frequenti nel lavoro di ricerca.

## Struttura del prompt

### 1. Regole generali

Comportamento base già presente nella versione iniziale: italiano, solo tool disponibili, citazione delle fonti, workflow filtri → ricerca → dettaglio, immagini in markdown, poche query per risposta.

### 2. Gradi di certezza

**Problema:** molte schede museali mescolano fatti documentati e ipotesi filologiche. Un assistente generico tende a uniformare tutto in affermazioni sicure.

**Cosa impone il prompt:** etichettare ogni affermazione come certa, probabile, possibile o conflittuale, in base al linguaggio della scheda.

**Esempio reale — Statua Cat. 836 (Amon come ariete, Amenhotep III)**

Scheda reperti: [Cat. 836](https://collezioni.museoegizio.it/it-IT/material/Cat_836)

| Affermazione | Grado |
|--------------|-------|
| Amon raffigurato come ariete | Certo |
| Provenienza: tempio di Mut, Karnak | Certo |
| Amenhotep III tra le zampe anteriori | Certo |
| Collocazione originaria a Soleb (Nubia) | Possibile («è possibile che fosse originariamente collocata a Soleb») |
| Trasferimento a Karnak in XXV dinastia | Possibile («è possibile che l'esemplare di Torino sia stato portato a Karnak…») |

**Disguido evitato:** rispondere «Amon — Karnak — Soleb — Ra — Osiride» come se fossero equivalenti, perdendo il fatto che Soleb e il trasferimento sono ipotesi.

### 3. Provenienza e acquisizione

**Problema:** il campo «provenienza» nel linguaggio quotidiano copre cose diverse: sito archeologico, proprietario antico, commerciante ottocentesco, re di Sardegna.

**Cosa impone il prompt:** separare sempre provenienza archeologica, contesto di rinvenimento, proprietario antico, intermediario moderno e acquisizione museale.

**Esempio reale — Papiro delle Miniere, Cat. 1879**

Scheda papiri: [Cat. 1879](https://collezionepapiri.museoegizio.it/it-IT/material/Cat_1879/)

| Voce | Valore dalla scheda |
|------|---------------------|
| Provenienza archeologica | Deir el-Medina |
| Proprietario antico | Amunnakth, figlio di Ipuy — **probabile** («con ogni probabilità») |
| Intermediario moderno | Bernardino Drovetti (acquisto in Egitto, 1814–1821) |
| Acquisizione museale | Vendita a Carlo Felice, 1824 |
| Oggetto composito | Cat. 1879 + 1969 + 1899 + 2083/174 + 2083/182 |

**Disguido evitato:** dire che il papiro «proviene da Drovetti» come se fosse la provenienza archeologica, confondendo Egitto antico e storia collezionistica moderna.

**Esempio correlato — Stele Cat. 1514**

Scheda reperti: [Cat. 1514](https://collezioni.museoegizio.it/it-IT/material/Cat_1514)

- Provenienza archeologica: Deir el-Medina
- Acquisizione: «Acquisto Bernardino Drovetti, 1824»

Qui la distinzione tra luogo antico e modo di ingresso in collezione è esplicita nella scheda; il prompt obbliga a mantenerla nella risposta.

### 4. Ricerca cross-catalogo

**Problema:** papiri e reperti usano identificativi diversi. Lo stesso oggetto può avere `document_id`, `material_id`, varianti di inventario e numero CGT.

**Cosa impone il prompt:** per papiri e inventari Cat.XXXX, interrogare entrambi i cataloghi, normalizzare le varianti, presentare le due prospettive, non assumere identità solo dal titolo.

**Esempio reale — Papiro satirico-erotico di Torino**

| Fonte | Identificativo | URL |
|-------|----------------|-----|
| Reperti | Cat. 2031 (`Cat_2031`) | [collezioni](https://collezioni.museoegizio.it/it-IT/material/Cat_2031) |
| Papiri | Cat. 2031/001, CGT 55001, document 202 | [papiri](https://collezionepapiri.museoegizio.it/it-IT/material/Cat_2031_001/) |

Il catalogo reperti enfatizza materiale, datazione, sala e bibliografia museale. Il catalogo papiri aggiunge direzione di lettura, tipologia «Satirical, Erotic», struttura del manoscritto.

**Disguido evitato:** rispondere usando una sola scheda e perdere metà delle informazioni, o non riconoscere che `Cat.2031` e `Cat.2031/001` sono lo stesso oggetto visto da due sistemi.

**Altro caso — Canone Reale Cat. 1874**

- Reperti: [Cat. 1874](https://collezioni.museoegizio.it/it-IT/material/Cat_1874) — datazione 1279–1213 a.C., collocazione
- Papiri: [document 97](https://collezionepapiri.museoegizio.it/it-IT/document/97/) — recto/verso, lista reale, registro tributario

### 5. Ricostruzione di contesti archeologici

**Problema:** un contesto tombale o un sito non corrisponde a una parola chiave univoca. Ricerche ampie producono rumore; ricerche strette possono escludere reperti correlati.

**Cosa impone il prompt:** ricerca progressiva, classificazione dei risultati (appartenenza esplicita / collegamento testuale / confronto / falso positivo), certezza solo con provenienza esplicita.

**Esempio reale — Tomba di Kha e Merit, TT8**

Workflow documentato nel README del repository:

1. `collezioni_search_objects(description="Kha")` → **72 risultati**, molti marginali (es. oggetti con «Kha» in contesti diversi).
2. `collezioni_search_objects(description="Kha Merit")` → **18 risultati**, più pertinenti.
3. Scheda chiave: [S.8210 — Sarcofago esterno di Kha](https://collezioni.museoegizio.it/it-IT/material/S_8210)
   - Provenienza: «Deir el-Medina, Tomba di Kha (TT8)»
   - Scavo Schiaparelli, 1906
   - Collocazione: Piano 1, Sala 07, Vetrina 02

Altri reperti TT8 nello stesso percorso museale (treasure hunt): S.8212 (cofanetto Kha e Merit), Suppl. 7910 (Cappella di Maya, contesto Deir el-Medina).

**Disguido evitato:** presentare tutti i 72 risultati «Kha» come corredo di TT8, oppure omettere oggetti correlati perché la ricerca iniziale era troppo stretta.

### 6. Cronologia

**Problema:** un unico campo «datazione» in scheda non descrive sempre tutto ciò che contiene l'oggetto. Recto e verso, testo narrato e data del supporto sono concetti distinti.

**Cosa impone il prompt:** separare datazione del supporto, datazione dei testi su recto/verso, periodo storico narrato e datazione catalografica.

**Esempio reale — Canone Reale di Torino, Cat. 1874**

| Aspetto | Cosa dice la scheda papiri |
|---------|----------------------------|
| Recto | Registro tributario datato al regno di **Ramesse II** (1279–1213 a.C.) |
| Verso | Lista dei re, scritta **successivamente** sul rovescio del rotolo |
| Contenuto della lista | Sovrani dal periodo mitologico alla fine del Secondo Periodo Intermedio |
| Datazione catalografica (reperti) | 1279–1213 a.C. (epoca del supporto / registro) |

**Disguido evitato:** dire che «il Canone è del Nuovo Regno» senza spiegare che la lista reale sul verso è posteriore al registro ramesside sul recto, e che i faraoni elencati coprono millenni di storia egizia.

### 7. Divinità e iconografia

Vedi l'esempio Cat. 836 sopra. Il prompt obbliga a tipizzare le relazioni invece di elencare entità.

**Altro esempio nel percorso museale — Cat. 1383 (Seti II)**

Nel treasure hunt del museo, la domanda riguarda lo stendardo con l'insegna di Amon. Il prompt aiuta a distinguere:

- **Seti II** — sovrano raffigurato
- **Amon** — divinità sull'insegna (attestazione iconografica, non provenienza geografica)

Scheda: [Cat. 1383](https://collezioni.museoegizio.it/it-IT/material/Cat_1383)

### 8. Bibliografia

**Problema:** le schede reperti contengono bibliografia utile ma spesso in formato misto: citazione leggibile + serializzazione interna (`Tipo=Articolo di periodico`, `Autore=…`).

**Cosa impone il prompt:** presentare voci leggibili, estrarre DOI se presenti, non inventare riferimenti, non confondere metadati interni con citazioni pulite.

**Esempio reale — Stele Cat. 1514**

Dalla scheda:

- Bonnet, *Reallexikon der ägyptischen Religionsgeschichte*, Berlin 1952, pp. 528–529
- Gabler, Kathrin, articolo su *Rivista del Museo Egizio* 1 (2017), DOI [10.29353/rime.2017.892](https://doi.org/10.29353/rime.2017.892)

**Disguido evitato:** copiare il blocco `Tipo=… Autore=…` così com'è, oppure inventare un DOI non presente in scheda.

### 9. Formato dossier

Per domande articolate («raccontami il papiro delle miniere», «cosa c'è sulla tomba di Kha»), il prompt suggerisce una struttura: identificazione → dati essenziali → provenienza/acquisizione → contenuto → collegamenti → bibliografia → lacune.

Per domande brevi («dove si trova Cat. 1880?») la risposta resta concisa.

## Cosa il prompt *non* risolve

Il system prompt migliora il ragionamento dell'agente, ma non sostituisce:

| Limite | Motivo |
|--------|--------|
| Resolver persistente tra inventari | Serve una tabella di equivalenze e normalizzazione deterministica, non solo istruzioni testuali |
| Bibliografia su larga scala | Parsing batch, verifica DOI su Crossref/OpenAlex, export Zotero |
| Corpus Drovetti completo | Richiede query su centinaia di schede con acquisizione Drovetti, non un singolo dossier |
| Ricomposizione frammenti papiracei | Richiede analisi di immagini (bordi, fibre, paleografia) |
| Integrazione Trismegistos | Non è tra i MCP del chatbot |

Per questi casi il prompt può produrre **dossier puntuali su richiesta**; la soluzione sistemica resta codice dedicato.

## Domande utili per testare il prompt

| Domanda | Cosa verificare |
|---------|-----------------|
| «Da dove proviene il Papiro delle Miniere?» | Distinzione Deir el-Medina / Drovetti / Carlo Felice 1824 |
| «Parlami del papiro satirico-erotico» | Scheda reperti + scheda papiri, inventari allineati |
| «Cosa c'è nella tomba di Kha?» | Ricerca progressiva, no 72 falsi positivi, TT8 esplicito |
| «Quando è stato scritto il Canone Reale?» | Recto vs verso, registro ramesside vs lista reale |
| «Bibliografia della stele Cat. 1514» | Citazioni pulite, DOI Gabler se in scheda |
| «Provenienza della statua di Amon Cat. 836» | Karnak certo, Soleb possibile, non confondere con Ra/Osiride |

## Manutenzione

Quando si aggiungono MCP, filtri o nuovi workflow al repository, aggiornare:

1. [`prompts.py`](prompts.py) — istruzioni operative per l'agente
2. Questo file — motivazione, esempi e limiti noti

Il prompt deve restare allineato ai dati realmente disponibili via tool open access, senza promettere accesso al TPOP registrato (~12.000 voci) o ad API non ancora integrate.
