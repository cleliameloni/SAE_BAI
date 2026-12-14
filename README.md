# SAE_BAI — Interpretare feature di uno Sparse Autoencoder con lo steering

Progetto Bio-Inspired AI · Clelia Meloni e Laura Bassi · Tutor: Sergio Lanza  
Stato al 14 dicembre 2026

## Domande di ricerca

- **SQ1.** Possiamo adattare al testo lo steering usato per interpretare feature visive e ricavare ipotesi interpretabili usando il modello studiato?
- **SQ2.** Le continuazioni generate spingendo una feature riattivano quella feature più delle continuazioni ottenute spingendo una direzione casuale di pari intensità?

Cunningham et al. mostrano come gli SAE possano scomporre le attivazioni di un modello linguistico in feature sparse e valutano l'interpretabilità con spiegazioni e predizioni di attivazione. Qwen-Scope fornisce gli SAE preaddestrati e documenta applicazioni di steering nei modelli Qwen. Ferrando et al. intervengono nella rappresentazione visiva di un modello multimodale e ne eliciano una descrizione a partire da un input visivo neutro. Qui adattiamo quel principio alla generazione testuale: usiamo un prompt breve, interveniamo nel residual stream dello stesso Qwen e rileggiamo le continuazioni con il modello senza intervento.Qwen3-1.7B-Base non è sottoposto a post-training specifico per l'instruction following. Per questo motivo, invece di richiedere spiegazioni esplicite al modello, le ipotesi sono formulate dagli autori analizzando le attivazioni a livello di token, analogamente
agli studi di caso di Cunningham et al.

La formulazione delle ipotesi non richiede un LLM esterno come spiegatore. Gemini viene utilizzato esclusivamente per generare le frasi di validazione. Non è stata valutata sperimentalmente la capacità del modello Base di seguire istruzioni. [Cunningham et al.][cunningham] · [Qwen-Scope][qwen] · [Ferrando et al.][ferrando]

Dopo una valutazione quantitativa su 50 feature (notebook 05 e 08), abbiamo condotto un'analisi semantica esplorativa su un sottoinsieme stratificato di 15 feature (notebook 06), da cui sono emerse cinque ipotesi interpretative. Le ipotesi sono state validate su frasi nuove nel notebook 07.

## 1. Modello, SAE e verifica della ricostruzione

| Componente | Configurazione |
|---|---|
| Modello | `Qwen/Qwen3-1.7B-Base`, 28 layer, residual stream di 2.048 dimensioni |
| SAE | `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100`, 32.768 feature, top-k 100, pesi FP32 |
| Punto di lettura e intervento | Uscita del layer 14, `resid_post`, pesi `layer14.sae.pt` |
| Run Windows (notebook 02–06) | RTX 5050 Laptop GPU, Qwen BF16, PyTorch 2.11.0+cu128, Transformers 5.24.1 |
| Run macOS (notebook 01 primo token, 07) | CPU, Qwen BF16 |
| Colab osservato | Tesla T4, Qwen FP16 |

L'encoder applica `topk(relu(h @ W_enc + b_enc), 100)` dopo aver trasposto `W_enc` al caricamento. Il decoder ricostruisce con `acts @ W_dec.T + b_dec`. Ogni colonna di `W_dec` è la direzione di una feature. La pipeline esclude il primo token di ciascun testo nelle misure sulle attivazioni.

**Primo token.** Il notebook 01 misura la norma del residual all'uscita del layer 14 su quattro frasi: il primo token ha norma 13.930–15.496, contro una media di 166–201 degli altri token, cioè **71–91 volte** più grande. Questo giustifica l'esclusione. Risultato in `results/first_token/`.

Su tre frasi e 38 token analizzati, il notebook 01 ha misurato L0 medio pari a 100 per tutti e tre i layer. Con lo stesso SAE, la FVU è 0,4266 al layer 13, **0,3283** al 14 e 0,4353 al 15. Il layer 14 ha anche la similarità coseno più alta, **0,8859**. Le norme delle colonne del decoder sono circa 1. Questo controllo locale è coerente con la scelta dell'uscita del layer 14. [Report Qwen-Scope][qwen] · [Pesi SAE][sae-model]

## 2. MCTest, baseline e selezione delle feature

MCTest propone domande a scelta multipla su brevi storie. Usiamo `mc160`, split `train`, **200 esempi** mescolati con seed **42**, solo come fonte di testo. Il prompt contiene storia, domanda e quattro opzioni e termina con `Answer:`. La baseline MCTest sceglie fra i logit dei quattro token di risposta con spazio iniziale. Il JSON Windows verificato riporta **186/200 (93%)**; un README precedente riportava 185/200 (92,5%), e l'origine della differenza non è stata indagata. [Richardson, Burges e Renshaw][mctest]

Il notebook 02 estrae le attivazioni positive nel top-100 su tutti i token analizzati. Il notebook 03 ricostruisce le statistiche dai checkpoint su CPU e ricava due liste da 50 feature, senza nuova inferenza.

| Selezione | Criterio e motivazione |
|---|---|
| `answer` | Ordina per attivazione media sull'ultimo token. Esclude feature con densità globale superiore al 20%. Le prime 20 selezionate si attivano su quella posizione in tutti i 200 prompt, il che suggerisce sensibilità al formato del quiz. **Non usata negli esperimenti.** |
| `prompt_density` | Campiona 50 feature con densità compresa tra 0,5% e 5% sul prompt completo (4.183 candidate su 32.768). **Usata in tutti gli esperimenti.** |

`select_features` permuta tutti i 32.768 ID con seed CPU 0 e prende i primi 50 eleggibili. La selezione usata è nel run `06f6fad0f398fdbe9e63c847`, ricavato dall'estrazione `c45903ace5ae79b13823f6ac`. Lo sweep storico `d9d34fb69cfbfd4338772aa2` usa una selezione precedente (0 ID in comune) e non è usato nei risultati.

## 3. Protocollo di steering

1. 1. Si definisce la scala di riferimento `r` come norma media dei vettori del residual stream al layer 14 sui token della frase `sae.REFERENCE`, escludendo il primo token.
   Su Windows vale **190,2592468**. Questa scala costituisce un'unità di riferimento per α,
   condivisa tra steering e controllo casuale. Non rappresenta una calibrazione sistematica
   dell'intensità ottimale dell'intervento.
2. Qwen genera da `I am thinking about` in modalità greedy. L'hook aggiunge `α × r × d / ||d||` all'uscita del layer 14, in tutte le posizioni. Per lo steering `d` è la colonna del decoder associata alla feature. Il controllo usa un vettore gaussiano generato su CPU con seed pari all'ID della feature e normalizzato allo stesso modo. La baseline di generazione usa α = 0.
3. Qwen rilegge **la sola continuazione**, senza hook di steering. Lo score è il massimo dell'attivazione positiva della feature nel top-100 sui token analizzati (zero se la feature non entra mai nel top-100). Lo score misura la riattivazione secondo lo stesso SAE, non la qualità di una spiegazione.
4. Il pilota sulla feature 9501 ha usato tre prompt e α pari a 0, 0,25, 0,5, 1 e 2. Con 0,25 e 0,5 i testi restano leggibili, con 1 e 2 degradano. Lo sweep usa **α = 0,25 e 0,5**, fissati a priori e non calibrati, con limiti di **30 e 100 nuovi token**.

### Caso pilota 9501

Le attivazioni osservate nella frase sulla Torre Eiffel suggerivano inizialmente una feature legata al monumento. Il pilota ha prodotto continuazioni con iniziali maiuscole e ha motivato una verifica su tre coppie di frasi con contenuto identico e capitalizzazione diversa: le frasi con maiuscole hanno score circa 32–48, le versioni minuscole zero. Il caso è un esempio di come lo steering possa guidare la formulazione di un controllo testuale.

## 4. Risultati degli sweep Windows

Entrambi gli sweep usano le stesse 50 feature `prompt_density`, per 100 coppie feature–α ciascuno. Lo sweep a 30 token è l'esperimento pianificato; quello a 100 token è stato aggiunto dopo, come verifica di robustezza, e fornisce i testi per l'analisi semantica.

| Limite | α | Media steering | Media random | Media senza steering | Vince steering | Vince random | Pari a zero | Altri pari |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0,25 | 1,159 | 1,001 | 1,157 | 5 | 3 | 41 | 1 |
| 30 | 0,50 | 2,707 | 0,718 | 1,157 | 12 | 1 | 36 | 1 |
| 100 | 0,25 | 1,499 | 1,358 | 1,798 | 6 | 5 | 38 | 1 |
| 100 | 0,50 | 3,779 | 1,977 | 1,798 | 15 | 9 | 25 | 1 |

### Valutazione statistica (SQ2) — Notebook 08

Il notebook 08 legge gli sweep salvati e non carica il modello. Analisi principale, fissata prima: **30 token, α = 0,5, steering contro random**. Test principale: test del segno esatto bilaterale sulle coppie non in parità; verifiche: Wilcoxon e intervallo bootstrap della differenza media; correzione di Holm sulle analisi secondarie.

| Confronto | Steering – controllo | Pari a zero | p segno | p Holm |
|---|---:|---:|---:|---:|
| **30 tok, α 0,5, vs random (principale)** | **12 – 1** | 36 | **0,0034** | – |
| 30 tok, α 0,5, vs baseline | 11 – 4 | 33 | 0,1185 | 0,8293 |
| 100 tok, α 0,5, vs random | 15 – 9 | 25 | 0,3075 | 1,0000 |
| 100 tok, α 0,5, vs baseline | 13 – 8 | 28 | 0,3833 | 1,0000 |
| α 0,25 (tutti i confronti) | — | — | ≥ 0,73 | 1,0000 |

Nell'analisi principale Wilcoxon p = 0,0105, differenza media 1,99, IC 95% [0,29; 4,05]. Lettura: quando la misura è informativa (13 coppie su 50), lo steering tende a battere il controllo casuale; contro la baseline senza steering il vantaggio non è significativo, e nessuna analisi secondaria resta significativa. Un'analisi di sensibilità sullo sweep a 100 token limitata alle coppie calcolate prima del cambio di driver (indici 0–66) dà la stessa conclusione (9 – 5, p = 0,42). Risultati in `results/statistics/098e204a8e86bfb0f7add2e7/`.

### Selezione stratificata e interpretazione semantica — Notebook 06

Per evitare di concentrare l'analisi sui casi favorevoli allo steering, sono state selezionate 15 delle 50 feature dallo sweep a 100 token con α = 0,5, stratificate per esito (Δ = score_feature − score_random).

| Gruppo | Disponibili | Selezionate | Feature |
|---|---:|---:|---|
| Steering > Random | 15 | 5 | 13365, 13972, 21060, 24802, 25036 |
| Random > Steering | 9 | 5 | 1062, 4978, 9198, 14829, 19186 |
| Pareggio a zero | 25 | 4 | 9302, 15640, 26954, 31564 |
| Pareggio non nullo | 1 | 1 | 4624 |

La 25036 è stata inclusa per continuità con l'analisi esplorativa del notebook 05; le altre sono campionate con seed CPU 0. La selezione è stratificata a posteriori e non proporzionale: non è un campione rappresentativo delle 50 feature.

Le 45 associazioni feature-condizione (31 continuazioni distinte) sono state rilette senza steering (BF16, RTX 5050) riproducendo tutti gli score storici. Per 5 feature i testi mostrano un pattern chiaro; per le altre 10 le evidenze sono insufficienti.

| Feature | Ipotesi (notebook 06) | Testi da cui nasce |
|---|---|---|
| 25036 | Possibility, advice and beneficial outcomes | solo steering |
| 24802 | Arithmetic transformations | steering, baseline |
| 9198 | Punctuation separating introductory clauses | random, baseline |
| 1062 | Additive discourse structures | solo random |
| 4624 | Sensitivity to the initial lexical context | tutte |

### Validazione delle ipotesi (SQ1) — Notebook 07

Metodo (versione semplificata di approcci pubblicati): un'ipotesi è buona se la feature si attiva su *tutti e soli* gli input che esprimono il concetto [Huang et al.][huang]; le frasi del concetto sono generate da un LLM [FADE][fade] · [SAGE][sage] e il controllo usa testo naturale [FADE][fade].

- **Frasi di test:** generate con **Gemini 4 Hydrogen**, una sessione per feature, con un prompt fisso; 20 frasi per l'ipotesi e 20 per ciascuna spiegazione alternativa del notebook 06 (340 frasi). Il gruppo target della 4624 è stato rigenerato una volta, prima del test, con un'istruzione precisata (`"number"` come valore numerico, non "a number of"). Prompt, frasi e note sono in `results/control_sentences.json`. Nessuna frase è stata esclusa o modificata.
- **Trasparenza delle generazioni:** il gruppo target della feature 4624 è stato rigenerato prima della valutazione delle attivazioni per distinguere il significato numerico
  di "A number" dal quantificatore "A number of". Il prompt della feature 1062 è stato accidentalmente eseguito due volte; è stato utilizzato soltanto il run contrassegnato come #4. I prompt originali e gli output inutilizzati sono conservati in `results/control_sentences.json`.
- **Controllo naturale:** 20 frasi di 8–20 parole campionate (seed 0) dalle storie dello split `validation` (dev) di mc160, uguali per tutte le feature.
- **Controllo positivo:** il testo originale del notebook 06 da cui è nata l'ipotesi.
- **Regola, fissata prima del calcolo:** una frase è attiva se la feature si attiva su almeno un token (primo escluso). Un'ipotesi è supportata se almeno il 50% delle frasi target è attivo e la quota è significativamente maggiore di quella del controllo e di ogni alternativa (Fisher esatto unilaterale, Holm entro l'ipotesi, p < 0,05). Inconcludente se il controllo positivo non si riattiva.
- **Esecuzione:** macOS, CPU, Qwen BF16. Run `results/validation/e0f395997c49578b71425085/`.

| Feature | Target attive | Gruppo di confronto più attivo | Esito |
|---|---:|---|---|
| 25036 | 2/20 | controllo MCTest 2/20 | non supportata |
| 24802 | 1/20 | alternativa "vocabolario" (add, subtract, increase) 6/20 | non supportata |
| 9198 | 19/20 | controllo MCTest 4/20 | **supportata** |
| 1062 | 6/20 | alternativa "also / another" 3/20 | non supportata |
| 4624 | 20/20 | alternativa "The/This/One/Each number" 5/20 | **supportata** |

In tutti e cinque i casi il controllo positivo si riattiva. Le due ipotesi supportate descrivono pattern di superficie (virgola dopo frase introduttiva; "A number" a inizio frase) e nessuna nasce dal solo steering. L'unica ipotesi nata dal solo steering (25036) non generalizza a frasi nuove, pur attivandosi fortemente sul testo originale (10,9): potrebbe dipendere da un contesto più lungo di una singola frase.

Una prima versione della validazione, con 5 frasi per gruppo scritte a mano, è stata sostituita da questa e non è usata nei risultati.

### Interruzione dello sweep a 100 token

Lo sweep ha incontrato un errore CUDA durante la generazione e Windows ha registrato `0x116 VIDEO_TDR_FAILURE`. La causa precisa non è stata isolata. La baseline e **67 coppie** erano già salvate con il driver NVIDIA **577.13**. Dopo l'aggiornamento a **621.47** lo sweep ha completato le **33 coppie rimanenti** nella stessa cartella. Il driver non è incluso nel manifest. L'analisi di sensibilità del notebook 08 non mostra differenze nelle conclusioni. [Documentazione Microsoft sul codice 0x116][tdr]

## 5. Riprendere il lavoro su Windows, macOS o Colab

| File | Funzione |
|---|---|
| [01_setup.ipynb](notebooks/01_setup.ipynb) | Controlla ambiente, risorse, caricamento e ricostruzione; misura del primo token. |
| [02_data_baseline.ipynb](notebooks/02_data_baseline.ipynb) | Prepara MCTest, baseline ed estrazione; salva i checkpoint. |
| [03_feature_selection.ipynb](notebooks/03_feature_selection.ipynb) | Ricostruisce le statistiche su CPU, seleziona e verifica le liste. |
| [04_pilot_steering.ipynb](notebooks/04_pilot_steering.ipynb) | Scala `r`, pilota 9501 e confronto qualitativo; lettura dei risultati storici. |
| [05_steering_sweep.ipynb](notebooks/05_steering_sweep.ipynb) | Sweep e confronto descrittivo degli sweep storici. |
| [06_feature_interpretation.ipynb](notebooks/06_feature_interpretation.ipynb) | Selezione stratificata, localizzazione delle attivazioni, ipotesi preliminari. |
| [07_semantic_validation.ipynb](notebooks/07_semantic_validation.ipynb) | Validazione delle 5 ipotesi con frasi generate e controllo naturale (SQ1). |
| [08_statistical_evaluation.ipynb](notebooks/08_statistical_evaluation.ipynb) | Valutazione statistica appaiata delle 50 feature (SQ2) e riepilogo finale di 07 e 08. |
| [09_extended_sweep.ipynb](notebooks/09_extended_sweep.ipynb) | Estensione esplorativa (calibrazione di α, 200 feature); **non usata nel paper**. |
| [src/sae.py](src/sae.py) | Centralizza caricamento, cache, hook, encoder, scoring e salvataggi. |

I notebook cercano `src/sae.py` nella radice del progetto. Avvia il kernel nel clone oppure imposta `SAE_PROJECT_ROOT` prima dell'import. Su Colab il valore predefinito è `/content/SAE_BAI`. `SAE_RESULTS_DIR` e `SAE_CACHE_DIR` permettono di scegliere percorsi diversi. La pipeline prova prima la cache e scarica se necessario quando `allow_download=True`. Il notebook 07 richiede anche la libreria `datasets` (per MCTest).

### Consultare i risultati senza GPU

- 01: `RUN_RECONSTRUCTION = False`, `RUN_FIRST_TOKEN = False`.
- 02: `RUN_BASELINE = False`, `RUN_EXTRACTION = False`, `VERIFY_HISTORICAL = True`.
- 03: `EXTRACTION_RUN = "c45903ace5ae79b13823f6ac"`, `RUN_SELECTION_SAVE = False`, `VERIFY_HISTORICAL = True`.
- 04: `RUN_PILOT = False`, `VERIFY_HISTORICAL = True`.
- 05: `RUN_SWEEP = False`, `VERIFY_HISTORICAL = True`.
- 06: eseguire la cella di recupero indipendente all'inizio della sezione 9 e le successive.
- 07: `RUN_VALIDATION = False`, `VALIDATION_RUN = "e0f395997c49578b71425085"`.
- 08: gira sempre su CPU; l'ultima cella stampa il riepilogo di 07 e 08.

Per un esperimento nuovo, eseguire le celle nell'ordine del notebook, disattivare `VERIFY_HISTORICAL` dove presente e attivare esplicitamente le fasi necessarie. Ogni run ha un'identità derivata dal manifest (revisioni, selezione, ambiente, parametri), quindi un nuovo esperimento finisce in una cartella distinta e non sovrascrive i risultati esistenti.

### Artefatti

| Artefatto | Percorso sotto `results/` |
|---|---|
| Estrazione di riferimento Windows | `extraction/c45903ace5ae79b13823f6ac/` |
| Baseline MCTest 186/200 | `baseline/5373d135038f44839998bb9d/baseline_mctest.json` |
| Selezione verificata | `selection/06f6fad0f398fdbe9e63c847/` |
| Sweep Windows a 30 token | `steering_prompt_density/c7a91acec937dd495ba7a85e/` |
| Sweep Windows a 100 token | `steering_prompt_density/f0b13cb2b7fb72d1fe361a7a/` |
| Selezione stratificata delle 15 feature | `interpretation/ef369c94565fdd15aab7a785/` |
| Localizzazione delle attivazioni per token | `localization/3629ed00077bdb37d71a3b56/` |
| Ipotesi interpretative | `hypotheses/c1c74b56a52b2b037a32e05b/` |
| Misura del primo token | `first_token/6a7e22bd09eddb546f2d34e4/` |
| Frasi di test e prompt (Gemini) | `control_sentences.json` |
| Validazione delle ipotesi | `validation/e0f395997c49578b71425085/` |
| Valutazione statistica | `statistics/098e204a8e86bfb0f7add2e7/` |

I checkpoint `items/` servono a riprendere operazioni interrotte; per leggere i risultati bastano manifest e file aggregati.

## 6. Stato scientifico e prossimi passi

### Risposta alle domande di ricerca

- **SQ2 — risposta parzialmente positiva.** Nell'analisi principale lo steering riattiva la feature più di una direzione casuale di pari norma (12 contro 1, p = 0,003), ma solo 13 feature su 50 sono informative, il vantaggio sulla baseline senza steering non è significativo e nessuna analisi secondaria è significativa. La misura (massimo su un singolo token) è poco sensibile e cresce con la lunghezza del testo.
- **SQ1 — risposta parziale, studio di casi.** Due ipotesi su cinque sono supportate, entrambe di superficie e nessuna nata dal solo steering; l'unica ipotesi nata dal solo steering (25036) non è supportata. Il risultato è coerente con Ferrando et al., per cui lo steering da solo ottiene punteggi inferiori ai metodi basati sull'input e migliora con modelli più grandi.

### Pipeline sperimentale

- [x] Setup del modello e dello SAE; verifica della ricostruzione e misura del primo token.
- [x] Preparazione di MCTest, baseline ed estrazione.
- [x] Selezione delle feature.
- [x] Pilota sulla feature 9501.
- [x] Sweep a 30 e 100 token.
- [x] Selezione stratificata, localizzazione e ipotesi (06).
- [x] Frasi di test generate e validazione delle ipotesi (07).
- [x] Analisi statistica appaiata delle 50 feature (08).
- [x] Discussione dei risultati, dei limiti e risposta alle domande (paper draft).

### Revisione del paper — Feedback del tutor

Il paper si basa esclusivamente sugli esperimenti dei notebook 01–08. Il notebook 09 costituisce un'estensione esplorativa esclusa dal paper.

- [x] Approfondimento dei limiti dell'interpretazione automatica.
- [x] Sintesi del Background.
- [x] Presentazione dei dataset nella metodologia.
- [x] Definizione matematica della feature density.
- [x] Formalizzazione dello steering e degli score.
- [x] Motivazione dell'interpretazione manuale.
- [x] Documentazione dell'esperimento pilota sulla feature 9501.
- [x] Trasferimento delle tabelle nella sezione Results.
- [x] Trasferimento dei dettagli statistici nell'appendice.
- [x] Documentazione dei prompt nell'appendice.
- [ ] Verifica scientifica del diagramma della pipeline.
- [ ] Verifica finale della coerenza tra paper, codice e README.
- [ ] Verifica del limite delle quattro pagine.

### Limiti principali

α non calibrato (Ferrando et al. lo scelgono su 500 feature); un solo prompt neutro; decoding greedy; una sola direzione casuale per feature; score basato su un singolo token; ipotesi formulate a mano; validazione su sole 5 ipotesi con frasi di un unico LLM; esclusione del primo token che può nascondere una parola chiave a inizio frase.

### Possibili estensioni

- Calibrare α su più feature (il notebook 09 contiene una prima esplorazione).
- Usare più prompt e una misura più sensibile (per esempio la densità di attivazione).
- Combinare lo steering con i testi che attivano di più la feature (approccio ibrido di Ferrando et al.).
- Testare la 25036 su paragrafi invece che su frasi singole.
- Valutare le feature `answer` in un contesto di quiz e il loro ruolo nella previsione delle risposte.
- Estendere l'analisi ad altre feature e altri layer.

## Riferimenti

- Cunningham, Ewart, Riggs, Huben e Sharkey (2023), [*Sparse Autoencoders Find Highly Interpretable Features in Language Models*][cunningham].
- Qwen Team (2026), [*Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models*][qwen].
- Ferrando et al. (2026), [*Language Models Can Explain Visual Features via Steering*][ferrando].
- Richardson, Burges e Renshaw (2013), [*MCTest: A Challenge Dataset for the Open-Domain Machine Comprehension of Text*][mctest].
- Huang, Geiger, D'Oosterlinck, Wu e Potts (2023), [*Rigorously Assessing Natural Language Explanations of Neurons*][huang].
- Puri et al. (2025), [*FADE: Why Bad Descriptions Happen to Good Features*][fade].
- Han, Xu, Jin e Du (2025), [*SAGE: An Agentic Explainer Framework for Interpreting SAE Features in Language Models*][sage].
- Qwen Team (2025), [*Qwen3 Technical Report*][qwen3].

[cunningham]: https://arxiv.org/abs/2309.08600
[qwen]: https://arxiv.org/abs/2605.11887
[ferrando]: https://arxiv.org/abs/2603.22593
[mctest]: https://aclanthology.org/D13-1020/
[huang]: https://aclanthology.org/2023.blackboxnlp-1.24
[fade]: https://arxiv.org/abs/2502.16994
[sage]: https://arxiv.org/abs/2511.20820
[sae-model]: https://huggingface.co/Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100
[tdr]: https://learn.microsoft.com/en-us/windows-hardware/drivers/debugger/bug-check-0x116---video-tdr-failure
[qwen3]: https://arxiv.org/abs/2505.09388
