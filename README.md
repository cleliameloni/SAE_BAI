# SAE_BAI — Spiegare le feature di uno SAE con lo steering

> **Per chi riprende il lavoro (e per ChatGPT):** questo README è il punto di partenza.
> Contiene domanda di ricerca, setup verificato, risultati finora, il problema aperto
> e i prossimi passi. Incollalo come contesto a inizio conversazione.

**Consegna paper draft: 10/12/2026** · Tutor: Sergio Lanza · Team: Clelia Meloni, Laura Bassi

---

## 1. Domanda di ricerca

**Lo steering permette di spiegare, senza un LLM esterno, le feature di uno SAE che un LLM usa quando legge e risponde a domande su un testo?**

- **SQ1 — Funziona sul testo?** Si può adattare il metodo di Ferrando et al. (2026), nato per le immagini, a un modello di linguaggio (prompt neutro, intensità α)?
- **SQ2 — Le spiegazioni sono affidabili?** Il testo generato spingendo una feature è legato alla feature più di quello generato spingendo una direzione casuale?

**Metodo in una riga:** si aggiunge la direzione di una feature dentro il modello (`h ← h + α · W_dec[:, f]`) mentre genera testo da un prompt neutro; il testo prodotto rivela cosa rappresenta la feature. Adattamento di Ferrando et al. (immagine bianca → prompt neutro "I am thinking about").

---

## 2. Setup (verificato)

| Cosa | Valore |
|---|---|
| Modello | `Qwen/Qwen3-1.7B-Base` (28 layer, residual stream 2048) |
| SAE | Qwen-Scope `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100` (32.768 feature, top-k 100) |
| Layer usato | **14** (file `layer14.sae.pt`) |
| Dataset | MCTest `mc160` (`sagnikrayc/mctest`), split **train** |
| Runtime | Colab o Kaggle con GPU T4 |

**Convenzioni dello SAE** (lette dal codice ufficiale `app.py` di Qwen-Scope e verificate nel notebook 01):
- lo SAE legge l'**uscita** del layer (`resid_post`) → in `transformers` è `hidden_states[LAYER + 1]` (l'indice 0 sono gli embedding)
- encoder: `topk(relu(h @ W_enc + b_enc), 100)` — `W_enc` nel file è salvata trasposta
- decoder: `acts @ W_dec.T + b_dec` — `W_dec` è [2048, 32768]: **ogni colonna è la direzione di una feature**
- il **primo token** di ogni testo ha valori anomali → escluso dalle analisi

**Controllo di ricostruzione** (3 frasi, 38 token): L0 = 100, **FVU = 0.328**, coseno = 0.886.
FVU sul layer 13 = 0.427, layer 14 = **0.328**, layer 15 = 0.435 → il minimo conferma la convenzione del layer.

---

## 3. Struttura del repository

```
src/sae.py                         funzioni riutilizzabili (vedi sotto)
notebooks/01_setup.ipynb           caricamento modello + SAE, controlli, prime feature
notebooks/02_data_baseline_clean.ipynb   MCTest, baseline, selezione feature, steering
results/                           tutti i risultati salvati (json / pt / csv)
```

**`src/sae.py`** — da importare in ogni notebook:
| Funzione | Cosa fa |
|---|---|
| `load_model()` | carica Qwen3-1.7B-Base (GPU se c'è, altrimenti CPU) → `model, tok` |
| `load_sae(layer, device)` | scarica lo SAE di un layer → dizionario con `W_enc, b_enc, W_dec, b_dec, layer` |
| `sae_encode(sae, h)` / `sae_decode(sae, acts)` | encoder / decoder dello SAE |
| `get_feature_acts(model, tok, sae, text)` | feature per ogni token di un testo → `(acts [n_token, 32768], tokens)` |

**File in `results/`:**
| File | Contenuto |
|---|---|
| `baseline_mctest.json` | 200 prompt MCTest, predizioni, logit A/B/C/D, accuratezza |
| `answer_acts.pt` | feature sul token `Answer:` per i 200 prompt + densità di ogni feature su tutti i token |
| `selected_features.json` | 50 feature scelte sul token `Answer:` |
| `steering_test_9501.json` | steering della feature 9501 (3 prompt × 5 α) |
| `steering_compare.json` | steering di 3 feature + direzione casuale |
| `steering_50.json`, `steering_50_summary.csv` | steering delle 50 feature di `Answer:` + controllo casuale |
| `selected_features_story.json` | 50 feature scelte a caso tra quelle attive sulle storie |
| `steering_50_story.json` | **da produrre** (vedi §6) |

---

## 4. Risultati finora

**4.1 Baseline.** Su 200 domande del train (seed 42), Qwen3-1.7B-Base sceglie la lettera giusta **185/200 = 92.5%** (caso: 25%). Il modello capisce il compito.

**4.2 Scelta di α.** Con prompt neutro "I am thinking about": α = 0.25–0.5 (in multipli della norma media del residual stream al layer 14) dà un effetto visibile con testo leggibile; α = 1 degrada il testo; α = 2 lo rompe.

**4.3 Caso di studio: feature 9501** *(esempio esplicativo per il paper, non un risultato numerico)*
- Guardando **una sola frase** ("The Eiffel Tower is ... in Paris.") la 9501 si accendeva su `E`, `el`, ` Tower` → sembrava "Torre Eiffel".
- **Steering:** il modello scrive In Title Case ("Buying A Car", "The Great Gatsby"), non di Parigi.
- **Verifica su coppie di frasi:**

| Frase | 9501 (max) |
|---|---|
| The Eiffel Tower is in Paris. | 32.1 |
| the eiffel tower is in paris. | 0.0 |
| My Name Is John And I Live In London. | 48.4 |
| my name is john and i live in london. | 0.0 |
| Buying A New Car Is Expensive. | 43.7 |
| buying a new car is expensive. | 0.0 |

→ la 9501 codifica le **parole con la maiuscola**. Lo steering ha corretto un'interpretazione sbagliata basata su un solo esempio: è l'argomento principale a favore del metodo.

**4.4 Feature del token `Answer:` → risultato negativo (vedi §5)**
Selezione: per ogni prompt, feature sull'ultimo token (`Answer:`); escluse 11 feature "sempre accese" (densità > 20%); prese le 50 con attivazione media più alta. Le prime 20 sono attive in **tutti** i 200 prompt su `Answer:` e raramente altrove (densità per lo più intorno all'1%).

Steering + controllo casuale (`steering_50_summary.csv`): lo **score** è l'attivazione massima della feature quando il modello rilegge (senza steering) il testo generato.

| α | score feature | score random | score baseline (α=0) | % feature > random |
|---|---|---|---|---|
| 0.25 | 1.51 | 1.92 | 2.26 | 10% |
| 0.50 | 2.55 | 1.64 | 2.26 | 24% |

Lo steering di queste feature **non batte il caso**.

---

## 5. Il problema aperto: le feature di `Answer:`

- Le feature scelte sul token `Answer:` sono accese **in ogni quiz in quel punto e quasi mai altrove** → probabilmente codificano il **formato del compito** ("ora rispondo con una lettera A/B/C/D"), non il contenuto della storia.
- Le abbiamo valutate con steering su **testo libero** ("I am thinking about ...") e controllando se il testo generato le **riaccende**.
- Un testo libero non contiene nessun quiz → queste feature **non possono riaccendersi**, qualunque cosa scriva il modello. Lo score basso dipende probabilmente dalla **misura**, non necessariamente dallo steering.
- In sintesi: **la selezione (dentro i quiz) e la valutazione (fuori dai quiz) non sono compatibili.**

**Decisione presa:**
1. **Esperimento principale** → feature di **contenuto**: 50 feature scelte **a caso** (seed 0) tra quelle accese sullo 0.5–5% di tutti i token MCTest (4.179 candidate). Si valutano bene con il metodo attuale. File: `selected_features_story.json`.
2. **Feature di `Answer:`** → nel paper come **risultato/limite**: lo steering su testo libero non basta per feature legate al formato del compito.
3. **Estensione opzionale (se c'è tempo):** valutarle **dentro i quiz** — spingere la feature mentre il modello risponde a una domanda MCTest e misurare se cambiano le probabilità di A/B/C/D (usare lo split **test** per non avere leakage).

---

## 6. Prossimi passi (in ordine)

1. **[GPU] Steering sulle feature delle storie** → `results/steering_50_story.json`
   Stessa procedura del §4.4 (cella G del notebook 02) con:
   ```python
   selected = [x["feature"] for x in json.load(open("results/selected_features_story.json"))]
   OUT = "results/steering_50_story.json"
   ```
   Il ciclo salva dopo ogni feature e riparte da dove si era fermato.
2. **[CPU] Tabella dei risultati** (cella H) → `results/steering_50_story_summary.csv`.
   Il metodo funziona se `score_feature` > `score_random` e `score_baseline`, e `% feature > random` è ben sopra il 50%.
3. **[GPU, 2 minuti] Controllo della misura sulla 9501** (cella I): spingendo la 9501 lo score deve essere **alto** rispetto alla baseline. Se è basso, la misura è da rivedere.
4. **[CPU] Lettura qualitativa**: leggere `feature_text` vs `random_text` in `steering_50_story.json`, scegliere 3–4 esempi chiari per il paper.
5. **Paper**: introduzione, related work, metodo, setup, risultati (§4 + nuovi), limiti (§5), caso di studio 9501.

---

## 7. Regole pratiche (GPU e salvataggi)

- La GPU di Colab consuma quota **finché il server è collegato**, anche se non esegui niente → **rimuovi il server** quando hai finito (`Cmd/Ctrl+Shift+P` → *Colab: Remove Server*).
- Su **CPU** si fa tutto tranne: baseline su molti prompt, feature su molti prompt, **generazione di testo (steering)**.
- Ogni server nuovo è vuoto: variabili e file scaricati spariscono. **Ogni risultato va salvato in `results/` e copiato fuori dal server** (download o `git push`) prima di chiudere.
- Ripartenza su un server nuovo: clonare il repo, `sys.path.append("<repo>/src")`, `from sae import load_model, load_sae, get_feature_acts`, poi ricaricare i risultati dai file in `results/`.

---

## 8. Riferimenti

- Cunningham et al. (2023), *Sparse Autoencoders Find Highly Interpretable Features in Language Models* — arXiv:2309.08600
- Qwen Team (2026), *Qwen-Scope: Turning Sparse Features into Development Tools for LLMs* — arXiv:2605.11887
- Ferrando et al. (2026), *Language Models Can Explain Visual Features via Steering* — arXiv:2603.22593
- MCTest: Richardson et al. (2013) — dataset `sagnikrayc/mctest` su Hugging Face