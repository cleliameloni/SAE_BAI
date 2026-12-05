# SAE_BAI — Interpretare feature di uno Sparse Autoencoder con lo steering

Progetto Bio-Inspired AI · Clelia Meloni e Laura Bassi · Tutor: Sergio Lanza  
Consegna del paper draft: 10 dicembre 2026 · Stato al 5 dicembre 2026

## Domande di ricerca

- **SQ1.** Possiamo adattare al testo lo steering usato per interpretare feature visive e ricavare ipotesi interpretabili usando il modello studiato?
- **SQ2.** Le continuazioni generate spingendo una feature riattivano quella feature più delle continuazioni ottenute spingendo una direzione casuale di pari intensità?

Cunningham et al. mostrano come gli SAE possano scomporre le attivazioni di un modello linguistico in feature sparse e valutano l'interpretabilità con spiegazioni e predizioni di attivazione. Qwen-Scope fornisce gli SAE preaddestrati e documenta applicazioni di steering nei modelli Qwen. Ferrando et al. intervengono nella rappresentazione visiva di un modello multimodale e ne eliciano una descrizione a partire da un input visivo neutro. Qui adattiamo quel principio alla generazione testuale: usiamo un prompt breve, interveniamo nel residual stream dello stesso Qwen e rileggiamo le continuazioni con il modello senza intervento. La procedura non richiede un LLM esterno come giudice. La lettura umana delle continuazioni e i controlli mirati servono a formulare e verificare ipotesi sul significato. [Cunningham et al.][cunningham] · [Qwen-Scope][qwen] · [Ferrando et al.][ferrando]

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

Il notebook 02 estrae le attivazioni positive nel top-100 su tutti i token analizzati e ricava due liste da 50 feature.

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

### Selezione riproducibile del caso esplorativo 25036

Nel notebook 03 si leggono i due `steering.json` tramite `cfg.results`, si verificano i manifest e si appaiano le righe per `(feature, alpha)`. A α = 0,5 si filtrano le coppie con entrambi gli score a zero a 30 token e almeno uno positivo a 100. Le 11 coppie sono ordinate per `score_feature - score_random` a 100 token. Quattro favoriscono lo steering e sette il random. In tutte le 11, i testi salvati a 30 token sono prefissi dei corrispondenti testi a 100 per entrambe le condizioni.

La 25036 è prima per divario nel sottogruppo. A 100 token ottiene **10,84 / 0 / 0** con steering, random e baseline rispettivamente. Il testo con steering parla di mutui e percentuali, quello casuale di quadrati perfetti. Il tema del mutuo è già presente a 30 token con score zero. La scelta è esplorativa, definita dopo aver osservato i risultati. Il prossimo controllo consiste nel localizzare il token di picco nella rilettura e usare il contesto per costruire esempi mirati che distinguano ipotesi su tema, percentuali e forma testuale. Il significato della feature resta aperto.

## 5. Riprendere il lavoro su Windows o Colab

| File | Funzione |
|---|---|
| [01_setup_planb.ipynb](notebooks/01_setup_planb.ipynb) | Controlla ambiente, risorse, caricamento e ricostruzione. |
| [02_data_baseline_planb.ipynb](notebooks/02_data_baseline_planb.ipynb) | Prepara MCTest, esegue baseline ed estrazione secondo i flag, rigenera le liste. |
| [03_feature_steering_planb.ipynb](notebooks/03_feature_steering_planb.ipynb) | Apre una selezione, calibra lo steering, gestisce pilota, sweep e confronto esplorativo. |
| [src/sae.py](src/sae.py) | Centralizza caricamento, cache, hook, encoder, scoring e salvataggi. |

I notebook cercano `src/sae.py` nella radice del progetto. Avvia il kernel nel clone oppure imposta `SAE_PROJECT_ROOT` prima dell'import. Su Colab il valore predefinito è `/content/SAE_BAI`. `SAE_RESULTS_DIR` e `SAE_CACHE_DIR` permettono di scegliere percorsi diversi prima dell'import. La pipeline prova prima la cache e scarica se necessario quando `allow_download=True`. Il notebook 03 legge dal manifest le revisioni esatte del modello e del SAE. La precisione automatica può differire tra Windows e Colab.

Per usare la selezione Windows verificata, imposta nella prima
cella del notebook 03:

```python
EXPERIMENTS = ("prompt_density",)
EXTRACTION_RUN = "c45903ace5ae79b13823f6ac"
SELECTION_RUN = "06f6fad0f398fdbe9e63c847"
RUN_PILOT = False
RUN_SWEEP = False
```

Il run della selezione contiene le stesse liste precedentemente
salvate nell’estrazione: l’identità degli ID e delle statistiche
è stata verificata ricostruendo su CPU i conteggi di 200 checkpoint,
per 58.378 token.

La prima cella controlla il collegamento tra selezione ed estrazione
senza caricare Qwen. Per leggere le liste precedenti dalla cartella
dell’estrazione, impostare SELECTION_RUN = None.

Gli sweep storici a 30 e 100 token restano i riferimenti per
l’analisi dei risultati già ottenuti. Un futuro sweep collegato al
nuovo run della selezione avrà un’identità distinta: non è necessario
eseguirlo nuovamente per analizzare i risultati storici.

Per la sola analisi dei risultati bastano configurazione e file
salvati. La localizzazione delle attivazioni per token richiede
anche Qwen e lo SAE caricati.

| Artefatto | Percorso sotto `results/` |
|---|---|
| Selezione di riferimento Windows | `extraction/c45903ace5ae79b13823f6ac/` |
| Baseline MCTest 186/200 | `baseline/5373d135038f44839998bb9d/baseline_mctest.json` |
| Sweep Windows a 30 token | `steering_prompt_density/c7a91acec937dd495ba7a85e/` |
| Sweep Windows a 100 token | `steering_prompt_density/f0b13cb2b7fb72d1fe361a7a/` |
| Run della selezione Windows verificata | `selection/06f6fad0f398fdbe9e63c847/` |

Per condividere la nuova selezione Windows verificata, conservare
questi file con i rispettivi percorsi relativi sotto `results/`:

- `extraction/c45903ace5ae79b13823f6ac/manifest.json`
- `selection/06f6fad0f398fdbe9e63c847/manifest.json`
- `selection/06f6fad0f398fdbe9e63c847/selected_features_prompt_density.json`
- `selection/06f6fad0f398fdbe9e63c847/selected_features_answer.json`
  se si vuole rendere disponibile anche la selezione `answer`.

Il manifest della selezione registra configurazione, impronta della
funzione e collegamento all’estrazione. Condividere anche la versione
del codice e dei notebook usata.

Per riprodurre le tabelle degli sweep storici e leggere le continuazioni,
servono `manifest.json` e `steering.json` di entrambi gli sweep indicati
nella tabella precedente. `summary.json` e `summary.csv` contengono
i riepiloghi derivati.

I checkpoint `items/` non servono per leggere gli aggregati completi.
Servono invece per riprendere operazioni interrotte o ricostruire
le statistiche dell’estrazione senza ripetere i passaggi in Qwen.

Le liste precedenti nella cartella dell’estrazione restano disponibili
per la compatibilità con il flusso storico.

`sweep` passa `max_new_tokens` a steering, random e baseline. Il notebook usa `SWEEP_MAX_NEW_TOKENS` sia nella chiamata sia nel manifest dello sweep. `Run` usa un hash del manifest per scegliere la cartella e salva in modo atomico la baseline e ogni coppia feature–α. Revisioni, selezione, ambiente e lunghezza contribuiscono all'identità del run. Su Colab si possono quindi usare gli stessi ID creando un run distinto se cambiano GPU, dtype o versioni delle librerie.

### Interruzione dello sweep a 100 token

Lo sweep ha incontrato un errore CUDA durante la generazione e Windows ha registrato `0x116 VIDEO_TDR_FAILURE`. La causa precisa dell'errore CUDA non è stata isolata. La baseline e **67 coppie** erano già salvate con il driver NVIDIA **577.13**. Dopo l'aggiornamento a **621.47** è riuscita una prova sulla prima generazione mancante, feature 25036 a α = 0,5, e lo sweep ha completato le **33 coppie rimanenti** nella stessa cartella. Il driver non è incluso nel manifest attuale. Questa differenza di esecuzione va riportata quando si usa il run nel paper. [Documentazione Microsoft sul codice 0x116][tdr]

## 6. Stato scientifico e prossimi passi

- **SQ1.** Il pilota 9501 dimostra la fattibilità della procedura sul testo e fornisce un esempio con un controllo mirato. Il caso 25036 è un secondo candidato esplorativo da verificare.
- **SQ2.** Riportare tutti i casi, compresi i pareggi a zero, e mantenere il confronto appaiato. L'aumento della lunghezza rende più frequenti le riattivazioni anche nel controllo. Un massimo sul testo intero rimane sensibile alla lunghezza e al prompt usato.
- **Passo immediato.** Localizzare il picco di 25036 e verificare le ipotesi su frasi di controllo. Nel paper riportare il criterio di selezione a posteriori e la differenza di driver.
- **Collaborazione.** Condividere gli artefatti di riferimento e la versione del codice. Se Clelia rigenera la selezione su Colab, misurare la sovrapposizione per ID. Tenere separati i risultati di eventuali repliche e documentare l'ambiente.
- **Estensioni.** Indagare la differenza fra le baseline MCTest, valutare le feature `answer` in un contesto di quiz e rivedere la compatibilità dei notebook precedenti con le API attuali.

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
