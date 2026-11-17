# Specifiche e Risoluzione Quesiti Operativi - Progetto 11

Documento di definizione e chiusura delle decisioni progettuali relative al benchmark di valutazione e alle metriche per il ReAct Agent Built from First Principles.

---

## 1. Dataset di Valutazione (30 Domande Miste)

**Stato:** Definito / Risolto  
**Decisione Operativa:** Il dataset di 30 quesiti viene realizzato internamente, strutturato in 5 macro-categorie bilanciate (6 quesiti per categoria) per valutare l'interazione tra ragionamento autonomo, uso dello strumento di calcolo e reperimento di informazioni esterne.

### Categorie e Specifiche dei Quesiti

1. **Aritmetica Multi-step (6 domande):**
   * *Obiettivo:* Verificare la corretta delega al tool `calculator` su espressioni algebriche a più operatori, precedenze, potenze e sconti sequenziali, eliminando le allucinazioni di calcolo tipiche dell'LLM.
   * *Esempi:* `(45 * 18) + (2^8 - 134) / 4`, calcolo di percentuali a cascata su prezzi netti/lordi.

2. **Calcolo Economico e Finanziario Semplice (6 domande):**
   * *Obiettivo:* Testare la capacità dell'agente di formulare la corretta equazione matematica a partire da un problema di testo economico ed eseguirla tramite il calcolatore.
   * *Esempi:*
     * *Margine operativo:* Percentuale di margine su ricavi e costi noti.
     * *Interesse semplice:* Calcolo del montante/interesse su capitale, tasso annuo e durata in anni.
     * *Break-even point:* Determinazione delle unità minime di pareggio (costi fissi / [prezzo - costo variabile]).
     * *Scorporo IVA:* Calcolo dell'imponibile netto a partire da importo lordo e aliquota.

3. **Storia e Scienza (6 domande):**
   * *Obiettivo:* Testare il tool `wikipedia_search` nell'estrazione precisa di anni, firmatari di trattati storici, inventori e scoperte scientifiche.
   * *Esempi:* Anno di firma del Trattato di Maastricht, scopritore della penicillina, data della prima edizione dei Giochi Olimpici moderni.

4. **Attualità, Istituzioni e Geografia (6 domande):**
   * *Obiettivo:* Verificare il recupero mirato di entità e attributi geografico-politici istituzionali (capitali, sedi di tribunali internazionali, record geografici).
   * *Esempi:* Capitale federale dell'Australia, città sede della Corte Internazionale di Giustizia, altitudine del monte Kilimangiaro.

5. **Quesiti Ibridi Multi-hop (Wikipedia + Calculator) (6 domande):**
   * *Obiettivo:* Massimizzare l'uso integrato del loop ReAct, richiedendo il reperimento di dati fattuali tramite Wikipedia e il loro successivo impiego come parametri per il tool calcolatore.
   * *Esempi:*
     * *Differenza temporale:* Anni trascorsi tra due eventi storici rintracciabili su Wikipedia.
     * *Densità di popolazione:* Rapporto tra popolazione e superficie di uno stato calcolato numericamente dopo estrazione dati.
     * *PIL pro-capite:* Divisione tra PIL nominale estratto da Wikipedia e popolazione registrata.

---

## 2. Metriche di Valutazione Sperimentale

**Stato:** Definito / Risolto  
**Decisione Operativa:** Il confronto sperimentale tra l'agente ReAct e la baseline ad inferenza diretta (LLM senza tool) adotterà le seguenti quattro metriche quantitative:

### 1. Accuratezza ($Acc$)
Percentuale di risposte corrette sul totale delle domande ($N = 30$):
$$\text{Accuracy} = \frac{\text{Domande Corrette}}{N}$$

* **Criteri di correttezza:**
  * *Quesiti numerici (Aritmetica, Economia, Ibridi numerici):* Valutazione per equivalenza numerica con tolleranza $|\text{pred} - \text{gt}| \le 0.01$.
  * *Quesiti fattuali (Storia, Attualità/Geografia):* Normalizzazione del testo (lowercasing, eliminazione di punteggiatura e articoli) e verifica della presenza esatta dell'entità/valore chiave atteso (`ground_truth`).

### 2. Tempo Medio di Inferenza ($T_{\text{avg}}$)
* Tempo medio di risposta per domanda (espresso in secondi), misurato con timer ad alta risoluzione (`time.perf_counter()`).
* Verrà monitorato sia come valore globale sia disaggregato per categoria e confrontato rispetto al tempo di inferenza diretta.

### 3. Numero di Chiamate ai Tool ($N_{\text{tools}}$)
* Conteggio del numero complessivo e medio di invocazioni dei tool per domanda.
* Tracciamento suddiviso per strumento: chiamate a `calculator` vs chiamate a `wikipedia_search`.

### 4. Numero di Passi di Ragionamento ($N_{\text{steps}}$)
* Numero di iterazioni del ciclo `Thought -> Action -> Observation` impiegate dall'agente prima di raggiungere l'azione terminale `Final Answer` (oppure il limite massimo `max_steps`).
