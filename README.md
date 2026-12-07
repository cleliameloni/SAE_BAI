# SAE_BAI — Interpretare feature di uno Sparse Autoencoder con lo steering

Progetto Bio-Inspired AI · Clelia Meloni e Laura Bassi · Tutor: Sergio Lanza  
Stato al 7 dicembre 2026

## Domande di ricerca

- **SQ1.** Possiamo adattare al testo lo steering usato per interpretare feature visive e ricavare ipotesi interpretabili usando il modello studiato?
- **SQ2.** Le continuazioni generate spingendo una feature riattivano quella feature più delle continuazioni ottenute spingendo una direzione casuale di pari intensità?

Cunningham et al. mostrano come gli SAE possano scomporre le attivazioni di un modello linguistico in feature sparse e valutano l'interpretabilità con spiegazioni e predizioni di attivazione. Qwen-Scope fornisce gli SAE preaddestrati e documenta applicazioni di steering nei modelli Qwen. Ferrando et al. intervengono nella rappresentazione visiva di un modello multimodale e ne eliciano una descrizione a partire da un input visivo neutro. Qui adattiamo quel principio alla generazione testuale: usiamo un prompt breve, interveniamo nel residual stream dello stesso Qwen e rileggiamo le continuazioni con il modello senza intervento. La procedura non richiede un LLM esterno come giudice. La lettura umana delle continuazioni e i controlli mirati servono a formulare e verificare ipotesi sul significato. [Cunningham et al.][cunningham] · [Qwen-Scope][qwen] · [Ferrando et al.][ferrando]

Dopo una valutazione quantitativa su 50 feature, abbiamo condotto un'analisi semantica esplorativa su un sottoinsieme stratificato di 15 feature, includendo sia casi favorevoli allo steering sia casi di mancata riattivazione o di superiorità del controllo casuale. L'analisi ha portato alla formulazione di cinque ipotesi interpretative preliminari, che saranno sottoposte a validazione sperimentale.

## 1. Modello, SAE e verifica della ricostruzione

| Componente | Configurazione |
|---|---|
| Modello | `Qwen/Qwen3-1.7B-Base`, 28 layer, residual stream di 2.048 dimensioni |
| SAE | `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100`, 32.768 feature, top-k 100, pesi FP32 |
| Punto di lettura e intervento | Uscita del layer 14, `resid_post`, pesi `layer14.sae.pt` |
| Run Windows | RTX 5050 Laptop GPU, Qwen BF16, PyTorch 2.11.0+cu128, Transformers 5.24.1 |
| Colab osservato | Tesla T4, Qwen FP16 |

L'encoder applica `topk(relu(h @ W_enc + b_enc), 100)` dopo aver trasposto `W_enc` al caricamento. Il decoder ricostruisce con `acts @ W_dec.T + b_dec`. Ogni colonna di `W_dec` è la direzione di una feature. La pipeline esclude il primo token di ciascun testo nelle misure sulle attivazioni.

Su tre frasi e 38 token analizzati, il notebook 01 ha misurato L0 medio pari a 100 per tutti e tre i layer. Con lo stesso SAE, la FVU è 0,4266 al layer 13, **0,3283** al 14 e 0,4353 al 15. Il layer 14 ha anche la similarità coseno più alta, **0,8859**. Le norme delle colonne del decoder sono circa 1. Questo controllo locale sostiene la scelta dell'uscita del layer 14 per il protocollo. [Report Qwen-Scope][qwen] · [Pesi SAE][sae-model]

## 2. MCTest, baseline e selezione delle feature

MCTest propone domande a scelta multipla su brevi storie. Usiamo `mc160`, split `train`, **200 esempi** mescolati con seed **42**. Il prompt contiene storia, domanda e quattro opzioni e termina con `Answer:`. La lettera corretta rimane separata. La baseline MCTest sceglie fra i logit dei quattro token di risposta con spazio iniziale. Il JSON Windows verificato riporta **186/200 (93%)**. Il README storico riportava **185/200 (92,5%)**. L'origine della differenza richiede un confronto domanda per domanda. Lo split `test` resta disponibile per eventuali verifiche separate. [Richardson, Burges e Renshaw][mctest]

Il notebook 02 estrae le attivazioni positive nel top-100 su tutti i token analizzati. Il notebook 03 ricostruisce le statistiche dai checkpoint su CPU e ricava due liste da 50 feature, senza nuova inferenza.

| Selezione | Criterio e motivazione |
|---|---|
| `answer` | Ordina per attivazione media sull'ultimo token. Esclude feature con densità globale superiore al 20%. Il contatore del notebook ha segnalato 11 esclusioni tra le feature attive almeno una volta in ultima posizione. Le prime 20 selezionate si attivano su quella posizione in tutti i 200 prompt. Ciò suggerisce sensibilità al formato del quiz e una possibile discrepanza con la valutazione su testo libero. |
| `prompt_density` | Campiona 50 feature con densità compresa tra 0,5% e 5% sul prompt completo. Il criterio riduce la dipendenza dalla posizione finale e limita la scelta manuale. La densità da sola lascia aperta l'interpretazione semantica di ciascuna feature. |

Le selezioni precedenti di Laura e Clelia erano diverse. Il nuovo `select_features` permuta tutti i 32.768 ID con seed CPU 0 e prende i primi 50 eleggibili. L'ordine di visita è stabile, mentre le differenze BF16/FP16 possono ancora cambiare l'eleggibilità vicino alle soglie. Su Windows sono stati recuperati 200 checkpoint compatibili e rigenerate le liste nella stessa estrazione `c45903ace5ae79b13823f6ac`. La lista aggiornata ha **0 ID in comune su 50** con lo sweep Windows storico a 30 token `d9d34fb69cfbfd4338772aa2`. La sovrapposizione con la nuova lista indipendente di Clelia resta da misurare.

## 3. Protocollo di steering

1. Si stima la norma media `r` del residual stream al layer 14 sulla frase di calibrazione. Su Windows vale **190,2592468**.
2. Qwen genera da `I am thinking about` in modalità greedy. L'hook aggiunge `α × r × d / ||d||` all'uscita del layer 14. Per lo steering `d` è la colonna del decoder associata alla feature. Il controllo usa un vettore gaussiano generato su CPU con seed pari all'ID della feature e normalizzato allo stesso modo. La baseline di generazione usa α = 0 e condivide il limite di token del run.
3. Qwen rilegge **la sola continuazione**, senza hook di steering. Lo score è il massimo dell'attivazione positiva della feature nel top-100 sui token analizzati. Uno score zero include il caso in cui la feature non entra mai nel top-100. Questo score misura la riattivazione secondo lo stesso SAE e non valuta direttamente la qualità di una spiegazione umana.
4. Il pilota sulla feature 9501 ha usato tre prompt e α pari a 0, 0,25, 0,5, 1 e 2. Gli effetti a 0,25 e 0,5 hanno mantenuto testi più leggibili, mentre le intensità maggiori hanno degradato le continuazioni nel pilota. Lo sweep usa **α = 0,25 e 0,5** e confronta limiti di **30 e 100 nuovi token**.

### Caso pilota 9501

Le attivazioni osservate nella frase sulla Torre Eiffel suggerivano inizialmente una feature legata al monumento. Il pilota ha prodotto continuazioni con iniziali maiuscole e ha motivato una verifica su tre coppie di frasi con contenuto identico e capitalizzazione diversa. Le frasi con maiuscole hanno ottenuto score circa 32–48, mentre le versioni minuscole hanno ottenuto zero. Il caso sostiene un'ipotesi legata alla capitalizzazione e mostra come lo steering possa guidare la formulazione di un controllo testuale.

## 4. Risultati degli sweep Windows

Entrambi gli sweep usano le stesse 50 feature `prompt_density`, per 100 coppie feature–α ciascuno. I manifest coincidono salvo il limite di generazione. Il cambio di driver durante lo sweep a 100 token è documentato sotto.

| Limite | α | Media steering | Media random | Media senza steering | Vince steering | Vince random | Pari a zero | Altri pari |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0,25 | 1,159 | 1,001 | 1,157 | 5 | 3 | 41 | 1 |
| 30 | 0,50 | 2,707 | 0,718 | 1,157 | 12 | 1 | 36 | 1 |
| 100 | 0,25 | 1,499 | 1,358 | 1,798 | 6 | 5 | 38 | 1 |
| 100 | 0,50 | 3,779 | 1,977 | 1,798 | 15 | 9 | 25 | 1 |

I pareggi a zero diminuiscono, soprattutto a α = 0,5. A quella intensità aumentano sia le vittorie dello steering (12 → 15) sia quelle del random (1 → 9). Un testo più lungo offre più opportunità di osservare un valore massimo elevato in ciascuna condizione. Le medie descrivono questo campione e la metrica di riattivazione. La superiorità generale dello steering rispetto al random resta una domanda aperta.

### Analisi esplorativa preliminare

Nel notebook 05 si leggono i due `steering.json` tramite `cfg.results`, si verificano i manifest e si appaiano le righe per `(feature, alpha)`.

A α = 0,5 si filtrano le coppie con entrambi gli score a zero a 30 token e almeno uno positivo a 100. Le 11 coppie sono ordinate per `score_feature - score_random` a 100 token. Quattro favoriscono lo steering e sette il random.

In tutte le 11, i testi salvati a 30 token sono prefissi dei corrispondenti testi a 100 per entrambe le condizioni.

La feature 25036 è prima per divario nel sottogruppo. A 100 token ottiene 10,84 / 0 / 0 con steering, random e baseline rispettivamente.

Il testo con steering parla di mutui e percentuali, quello casuale di quadrati perfetti. Il tema del mutuo è già presente a 30 token con score zero.

Questa osservazione costituisce un risultato esplorativo preliminare e non una validazione del significato della feature.

### Selezione stratificata per l'analisi semantica

Per evitare di concentrare l'analisi esclusivamente sui casi favorevoli allo steering, abbiamo selezionato 15 delle 50 feature `prompt_density`, utilizzando i risultati dello sweep a 100 token con α = 0,5.

Per ogni feature definiamo:

Δ = score_feature - score_random

Le feature sono state suddivise in quattro gruppi in base agli score osservati.

| Gruppo | Disponibili | Selezionate |
|---|---:|---:|
| Steering > Random | 15 | 5 |
| Random > Steering | 9 | 5 |
| Pareggio a zero | 25 | 4 |
| Pareggio non nullo | 1 | 1 |
| Totale | 50 | 15 |

La feature 25036 è stata inclusa nel primo gruppo per mantenere la continuità con l'analisi esplorativa preliminare. Le altre feature sono state campionate casualmente all'interno dei rispettivi gruppi, ordinando preventivamente gli ID e utilizzando un generatore CPU con seed 0.

Nel notebook 06, la selezione è stata effettuata prima di procedere all'analisi semantica delle 15 feature ed è stata salvata insieme al relativo manifest.

La selezione è stratificata a posteriori rispetto ai risultati quantitativi degli sweep e non è proporzionale alla numerosità dei gruppi. Non costituisce pertanto un campione casuale rappresentativo delle 50 feature.

### Risultati dell'interpretazione semantica — Notebook 06

L'analisi è stata condotta sulle 15 feature selezionate dallo sweep a 100 token con α = 0,5, utilizzando il campionamento stratificato precedentemente definito.

| Strato | Feature selezionate |
|---|---|
| Steering wins | 13365, 13972, 21060, 24802, 25036 |
| Random wins | 1062, 4978, 9198, 14829, 19186 |
| Zero ties | 9302, 15640, 26954, 31564 |
| Nonzero ties | 4624 |

Le 45 associazioni feature-condizione corrispondono a 31 continuazioni distinte. I testi sono stati riletti senza steering, utilizzando Qwen in BF16 sulla GPU NVIDIA RTX 5050 Laptop e lo stesso SAE impiegato negli esperimenti precedenti. Sono state riprodotte tutte le 45 attivazioni massime storiche, senza discrepanze osservate.

| Risultato | Valore |
|---|---:|
| Feature analizzate | 15 |
| Score riprodotti | 45/45 |
| Associazioni con attivazione positiva | 18/45 |
| Feature attive in almeno una condizione | 12/15 |
| Feature attive nella condizione steering | 6/15 |
| Ipotesi interpretative preliminari | 5 |
| Ipotesi validate | 0 |

L'analisi dei contesti di attivazione ha permesso di individuare cinque casi prioritari per la successiva validazione.

| Feature | Ipotesi preliminare | Condizione informativa |
|---|---|---|
| 25036 | Possibilità, suggerimenti e vantaggi | Steering |
| 9198 | Punteggiatura e strutture sintattiche | Random, baseline |
| 24802 | Trasformazioni aritmetiche | Steering, baseline |
| 1062 | Strutture discorsive additive | Random |
| 4624 | Sensibilità al contesto lessicale iniziale | Tutte |

Le ipotesi sono esplorative e sono state formulate a posteriori sulla base delle evidenze osservate. Le cinque feature prioritarie non costituiscono un campione rappresentativo delle 15 feature analizzate.

La presenza di attivazioni positive non implica automaticamente l'identificazione del significato di una feature. Inoltre, le interpretazioni ricavate dalle condizioni random e baseline non costituiscono evidenze di successo dello steering mirato.

La validazione mediante testi di controllo indipendenti sarà effettuata nel notebook 07.

### Protocollo di interpretazione e validazione semantica

Le fasi 1–5 del protocollo sono state completate nel notebook 06 per tutte le 15 feature selezionate. Le fasi 6–8 saranno sviluppate nel notebook 07, concentrando la validazione sperimentale sulle cinque ipotesi preliminari e mantenendo traccia delle altre feature.

1. Recuperare le continuazioni già salvate nelle condizioni steering, random e baseline.
2. Rileggere i testi con Qwen senza steering.
3. Estrarre le attivazioni delle feature per token e verificare la coerenza con gli score salvati.
4. Localizzare i token con attivazione positiva e identificare il picco, quando presente.
5. Analizzare il contesto dei token maggiormente attivi e formulare eventuali ipotesi interpretative.
6. Costruire frasi di controllo che permettano di distinguere le ipotesi alternative.
7. Misurare le attivazioni sulle frasi di controllo.
8. Classificare le ipotesi come supportate, non supportate o inconcludenti.

Per ogni condizione con score zero non è possibile localizzare un picco positivo nella relativa continuazione. Una feature con steering e random pari a zero può comunque avere una riattivazione positiva nella baseline. Questi casi sono stati mantenuti nell'analisi, senza attribuire loro un concetto in assenza di evidenze sufficienti.

La feature pilota 9501 rimane un caso separato, utilizzato per la calibrazione del protocollo.

La pipeline computazionale non richiede un LLM esterno come giudice automatico delle interpretazioni.

## 5. Riprendere il lavoro su Windows o Colab

| File | Funzione |
|---|---|
| [01_setup.ipynb](notebooks/01_setup.ipynb) | Controlla ambiente, risorse, caricamento e ricostruzione. |
| [02_data_baseline.ipynb](notebooks/02_data_baseline.ipynb) | Prepara MCTest, baseline ed estrazione; salva i checkpoint. |
| [03_feature_selection.ipynb](notebooks/03_feature_selection.ipynb) | Ricostruisce le statistiche su CPU, seleziona e verifica le liste; salvataggio opzionale. |
| [04_pilot_steering.ipynb](notebooks/04_pilot_steering.ipynb) | Calibrazione, pilota 9501 e confronto qualitativo; lettura dei risultati storici. |
| [05_steering_sweep.ipynb](notebooks/05_steering_sweep.ipynb) | Legge le selezioni per nuovi sweep; confronta gli sweep storici senza inferenza. |
| [06_feature_interpretation.ipynb](notebooks/06_feature_interpretation.ipynb) | Completato: selezione stratificata, localizzazione delle attivazioni, analisi delle 15 feature e salvataggio delle ipotesi preliminari. |
| [07_semantic_validation.ipynb](notebooks/07_semantic_validation.ipynb) | Pianificato: costruzione delle frasi di controllo e validazione delle ipotesi interpretative. |
| [08_statistical_evaluation.ipynb](notebooks/08_statistical_evaluation.ipynb) | Pianificato: analisi statistica appaiata delle 50 feature. |
| [src/sae.py](src/sae.py) | Centralizza caricamento, cache, hook, encoder, scoring e salvataggi. |

I notebook cercano `src/sae.py` nella radice del progetto. Avvia il kernel nel clone oppure imposta `SAE_PROJECT_ROOT` prima dell'import. Su Colab il valore predefinito è `/content/SAE_BAI`. `SAE_RESULTS_DIR` e `SAE_CACHE_DIR` permettono di scegliere percorsi diversi prima dell'import. La pipeline prova prima la cache e scarica se necessario quando `allow_download=True`. I notebook 04 e 05 leggono dal manifest di estrazione le revisioni esatte del modello e del SAE quando si attiva un esperimento. La precisione automatica può differire tra Windows e Colab.

### Ordine di esecuzione e ripresa

Ogni notebook 01–05 ha una configurazione propria e può essere aperto in un kernel nuovo. I passaggi fra notebook usano file persistenti sotto `results/`, non variabili del kernel. Gli output originali conservati sono storici e non attestano una nuova esecuzione dopo la riorganizzazione.

Per consultare i risultati Windows già disponibili:

- 01: `RUN_RECONSTRUCTION = False`; nessuna ricostruzione.
- 02: `RUN_BASELINE = False`, `RUN_EXTRACTION = False`, `VERIFY_HISTORICAL = True`; verifica la baseline salvata.
- 03: `EXTRACTION_RUN = "c45903ace5ae79b13823f6ac"`, `RUN_SELECTION_SAVE = False`, `VERIFY_HISTORICAL = True`; ricostruisce le statistiche dai 200 checkpoint (58.378 token) e verifica le liste già salvate.
- 04: `RUN_PILOT = False`, `VERIFY_HISTORICAL = True`; legge il pilota salvato.
- 05: `RUN_SWEEP = False`, `VERIFY_HISTORICAL = True`; legge e confronta i due sweep salvati.
- 06: per consultare le attivazioni già localizzate, eseguire la cella di recupero indipendente degli artefatti all'inizio della sezione 9, seguita dalle celle di visualizzazione, interpretazione e verifica. Non è necessario rieseguire la localizzazione su GPU.

Per un esperimento nuovo, eseguire le celle nell'ordine del notebook e disattivare `VERIFY_HISTORICAL` dove presente se non si vogliono leggere i risultati Windows di riferimento. Attivare esplicitamente le fasi necessarie. Le operazioni pesanti richiedono CUDA.

1. Nel notebook 01 attivare `RUN_RECONSTRUCTION` se necessario.
2. Nel notebook 02 attivare `RUN_BASELINE` e/o `RUN_EXTRACTION`; annotare l'ID del run di estrazione stampato.
3. Nel notebook 03 impostare quell'ID in `EXTRACTION_RUN` e attivare `RUN_SELECTION_SAVE = True`; annotare l'ID della selezione salvata.
4. Nel notebook 04 impostare `EXTRACTION_RUN` e attivare `RUN_PILOT` solo per una nuova esecuzione del pilota.
5. Nel notebook 05 impostare `EXTRACTION_RUN` e `SELECTION_RUN` con gli ID precedenti, `EXPERIMENTS` e `SWEEP_MAX_NEW_TOKENS`, quindi attivare `RUN_SWEEP` solo per un nuovo sweep. `SELECTION_RUN = None` legge le liste legacy dall'estrazione.

Per un nuovo sweep sulle liste Windows verificate, la configurazione di riferimento nel notebook 05 è:

```python
EXPERIMENTS = ("prompt_density",)
EXTRACTION_RUN = "c45903ace5ae79b13823f6ac"
SELECTION_RUN = "06f6fad0f398fdbe9e63c847"
SWEEP_MAX_NEW_TOKENS = 100
RUN_SWEEP = False  # attivare solo se necessario
```

La calibrazione viene recuperata dal run compatibile in entrambi i notebook 04 e 05. Il notebook 06 è stato completato e i relativi artefatti sono stati salvati e verificati. I notebook 07 e 08 rimangono da sviluppare.

Gli sweep storici a 30 e 100 token restano i riferimenti per l’analisi dei risultati già ottenuti. Un futuro sweep collegato al nuovo run della selezione avrà un’identità distinta: non è necessario eseguirlo nuovamente per analizzare i risultati storici.

Per la sola analisi dei risultati bastano configurazione e file salvati. La localizzazione delle attivazioni per token richiede anche Qwen e lo SAE caricati.

### Artefatti dell'interpretazione semantica

I risultati del notebook 06 sono stati salvati separatamente dagli sweep precedenti, utilizzando tre cartelle dedicate sotto `results/`: `interpretation/`, `localization/` e `hypotheses/`.

Gli artefatti attualmente disponibili conservano:

- Manifest della configurazione sperimentale.
- ID delle 15 feature e rispettivo gruppo.
- Seed e criterio di campionamento.
- Riferimenti agli sweep utilizzati.
- Attivazioni delle feature per token.
- Ipotesi interpretative preliminari e relative spiegazioni alternative.
- Stato interpretativo e stato di validazione delle 15 feature.

Il manifest della localizzazione documenta l'ambiente computazionale e la configurazione utilizzata. I fingerprint consentono di verificare la coerenza dei dati e dei collegamenti tra i diversi run.

Le operazioni sono state eseguite incrementalmente, riutilizzando le continuazioni già salvate e conservando i risultati mediante checkpoint. Gli artefatti precedenti non sono stati sovrascritti.

Nel notebook 07 saranno prodotti nuovi artefatti contenenti le frasi di controllo, i relativi score e gli esiti della validazione delle ipotesi interpretative.

| Artefatto | Percorso sotto `results/` |
|---|---|
| Selezione di riferimento Windows | `extraction/c45903ace5ae79b13823f6ac/` |
| Baseline MCTest 186/200 | `baseline/5373d135038f44839998bb9d/baseline_mctest.json` |
| Sweep Windows a 30 token | `steering_prompt_density/c7a91acec937dd495ba7a85e/` |
| Sweep Windows a 100 token | `steering_prompt_density/f0b13cb2b7fb72d1fe361a7a/` |
| Run della selezione Windows verificata | `selection/06f6fad0f398fdbe9e63c847/` |
| Selezione stratificata delle 15 feature | `interpretation/ef369c94565fdd15aab7a785/` |
| Localizzazione delle attivazioni per token | `localization/3629ed00077bdb37d71a3b56/` |
| Ipotesi interpretative preliminari | `hypotheses/c1c74b56a52b2b037a32e05b/` |

Gli artefatti del notebook 06 comprendono `selected_features.json`, `token_activations.json` e `semantic_hypotheses.json`, ciascuno accompagnato dal relativo manifest. La coerenza dei fingerprint e dei riferimenti tra i run è stata verificata. Per consultare le attivazioni già localizzate e le ipotesi interpretative non è necessario caricare il modello o utilizzare una GPU. Non è stata ancora verificata la riesecuzione integrale del notebook in un ambiente nuovo.

Per condividere la nuova selezione Windows verificata, conservare questi file con i rispettivi percorsi relativi sotto `results/`:

- `extraction/c45903ace5ae79b13823f6ac/manifest.json`
- `selection/06f6fad0f398fdbe9e63c847/manifest.json`
- `selection/06f6fad0f398fdbe9e63c847/selected_features_prompt_density.json`
- `selection/06f6fad0f398fdbe9e63c847/selected_features_answer.json` se si vuole rendere disponibile anche la selezione `answer`.

Il manifest della selezione registra configurazione, impronta della funzione e collegamento all'estrazione. Condividere anche la versione del codice e dei notebook usata.

Per riprodurre le tabelle degli sweep storici e leggere le continuazioni steering e random, servono `manifest.json` e `steering.json` di entrambi gli sweep indicati nella tabella precedente. `summary.json` e `summary.csv` contengono i riepiloghi derivati. Per recuperare anche il testo baseline e ripetere la localizzazione delle attivazioni per token, conservare il checkpoint `items/` con chiave `"baseline"` del run corrispondente.

I checkpoint `items/` non servono per leggere gli aggregati completi. Servono invece per riprendere operazioni interrotte o ricostruire le statistiche dell'estrazione senza ripetere i passaggi in Qwen.

Le liste precedenti nella cartella dell'estrazione restano disponibili per la compatibilità con il flusso storico.

`sweep` passa `max_new_tokens` a steering, random e baseline. Il notebook usa `SWEEP_MAX_NEW_TOKENS` sia nella chiamata sia nel manifest dello sweep. `Run` usa un hash del manifest per scegliere la cartella e salva in modo atomico la baseline e ogni coppia feature–α. Revisioni, selezione, ambiente e lunghezza contribuiscono all'identità del run. Su Colab si possono quindi usare gli stessi ID creando un run distinto se cambiano GPU, dtype o versioni delle librerie.

### Interruzione dello sweep a 100 token

Lo sweep ha incontrato un errore CUDA durante la generazione e Windows ha registrato `0x116 VIDEO_TDR_FAILURE`. La causa precisa dell'errore CUDA non è stata isolata. La baseline e **67 coppie** erano già salvate con il driver NVIDIA **577.13**. Dopo l'aggiornamento a **621.47** è riuscita una prova sulla prima generazione mancante, feature 25036 a α = 0,5, e lo sweep ha completato le **33 coppie rimanenti** nella stessa cartella. Il driver non è incluso nel manifest attuale. Questa differenza di esecuzione va riportata quando si usa il run nel paper. [Documentazione Microsoft sul codice 0x116][tdr]

## 6. Stato scientifico e prossimi passi

### Stato delle domande di ricerca

- **SQ1.** Il pilota 9501 fornisce un'evidenza preliminare della fattibilità del metodo sul testo. L'analisi esplorativa è stata estesa a 15 feature selezionate mediante campionamento stratificato, includendo casi favorevoli e sfavorevoli allo steering. Sono state formulate cinque ipotesi interpretative preliminari: una motivata esclusivamente dalle osservazioni nella condizione steering, una dalle osservazioni nelle condizioni steering e baseline, due dalle condizioni di controllo e una da un contesto iniziale condiviso. La validazione sperimentale delle ipotesi rimane necessaria per valutare l'efficacia interpretativa del metodo.

- **SQ2.** Gli sweep forniscono risultati descrittivi su 50 feature. Resta da approfondire il confronto statistico appaiato tra steering e random. L'aumento della lunghezza rende più frequenti le riattivazioni anche nel controllo. Il massimo sul testo intero rimane sensibile alla lunghezza e al prompt utilizzato.

### Pipeline sperimentale

- [x] Setup del modello e dello SAE.
- [x] Verifica della ricostruzione e scelta del layer.
- [x] Preparazione di MCTest e baseline.
- [x] Estrazione delle attivazioni SAE.
- [x] Selezione delle feature answer e prompt_density.
- [x] Esperimento pilota sulla feature 9501.
- [x] Sweep quantitativo a 30 token.
- [x] Sweep quantitativo a 100 token.
- [x] Confronto descrittivo degli sweep.
- [x] Selezione stratificata delle 15 feature.
- [x] Localizzazione delle attivazioni per token.
- [x] Formulazione delle ipotesi interpretative.
- [x] Salvataggio e verifica degli artefatti del notebook 06.
- [ ] Costruzione delle frasi di controllo.
- [ ] Validazione delle ipotesi interpretative.
- [ ] Analisi statistica appaiata delle 50 feature.
- [ ] Discussione dei risultati e dei limiti.
- [ ] Risposta conclusiva alle domande di ricerca.

### Collaborazione e riproducibilità

Condividere gli artefatti di riferimento, la selezione delle 15 feature e la versione del codice.

Se Clelia rigenera la selezione su Colab, misurare la sovrapposizione per ID. Tenere separati i risultati di eventuali repliche e documentare l'ambiente.

Nel paper riportare il criterio di selezione a posteriori, la differenza di driver durante lo sweep a 100 token e i limiti di generalizzazione.

### Possibili estensioni

- Indagare la differenza fra le baseline MCTest.
- Valutare le feature `answer` in un contesto di quiz.
- Studiare il ruolo causale delle feature nella previsione delle risposte.
- Valutare la robustezza rispetto a prompt alternativi.
- Estendere l'analisi ad altre feature e altri layer.
- Rivedere la compatibilità dei notebook precedenti con le API attuali.

## Riferimenti

- Cunningham, Ewart, Riggs, Huben e Sharkey (2023, ICLR 2024), [*Sparse Autoencoders Find Highly Interpretable Features in Language Models*][cunningham].
- Qwen Team (2026), [*Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models*][qwen].
- Ferrando et al. (2026), [*Language Models Can Explain Visual Features via Steering*][ferrando].
- Richardson, Burges e Renshaw (2013), [*MCTest: A Challenge Dataset for the Open-Domain Machine Comprehension of Text*][mctest].

[cunningham]: https://arxiv.org/abs/2309.08600
[qwen]: https://arxiv.org/abs/2605.11887
[ferrando]: https://arxiv.org/abs/2603.22593
[mctest]: https://aclanthology.org/D13-1020/
[sae-model]: https://huggingface.co/Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100
[tdr]: https://learn.microsoft.com/en-us/windows-hardware/drivers/debugger/bug-check-0x116---video-tdr-failure
