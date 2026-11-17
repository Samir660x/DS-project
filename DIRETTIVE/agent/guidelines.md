# Project Guidelines & Submission Rules

Direttive operative e vincoli formali estratti dal bando per la conformità di consegna e sviluppo.

## 1. Consegna e Deliverables
- **Data di consegna:** Le scadenze verranno comunicate dai docenti.
- **Repository del codice sorgente:**
  - Deve includere un file `README.md` dettagliato con istruzioni su installazione, esecuzione e riproducibilità esatta dei risultati riportati.
- **Report scritto:**
  - Lunghezza: da 4 a 6 pagine.
  - Struttura standard da paper accademico:
    1. Abstract
    2. Introduction
    3. Related Work
    4. Method
    5. Experiments and Results
    6. Limitations and Ethical Considerations
    7. References

## 2. Dati e Privacy
- **Dati personali reali:** È vietata la raccolta o il trattamento di dati personali reali.
- **Ambiente simulato:** Laddove non siano disponibili dispositivi reali, utilizzare dati simulati, registrati o dataset pubblicamente accessibili.

## 3. Integrità Accademica e Trasparenza
- **Attribuzione:** Codice, testo o dati esterni devono essere esplicitamente citati rispettando le relative licenze.
- **Uso di Assistenti AI:** L'impiego di assistenti AI (es. agenti LLM) deve essere dichiarato nel report, specificando nel dettaglio le attività per cui sono stati impiegati.

## 4. Validità Scientifica ed Evidenze
- **Supporto empirico:** Ogni affermazione presente nel report deve essere supportata da esperimenti condotti direttamente dal gruppo o da fonti bibliografiche citate.
- **Risultati negativi/inattesi:** Anche gli esiti che non hanno soddisfatto le aspettative devono essere documentati e analizzati criticamente.

## 5. Scope del Progetto
- **Risultato Minimo (Mandatorio):** Deve essere completato integralmente come requisito vincolante.
- **Estensioni (Opzionali):** Da sviluppare solo successivamente al raggiungimento e alla validazione del risultato minimo.

## 6. Aderenza al Paper di Riferimento
- **Fonte autoritativa:** Ogni scelta implementativa — metriche, struttura del prompt, tool API, formato degli step, parametri del loop — deve derivare direttamente dal paper di riferimento citato nella Traccia.
- **Nessuna iniziativa autonoma:** Non aggiungere, modificare o sostituire tecniche, tool o metriche rispetto a quanto specificato nel paper, salvo esplicita indicazione del gruppo o dei docenti.
- **Dubbi implementativi:** Se il paper non specifica un dettaglio, segnalarlo esplicitamente come domanda aperta prima di procedere con qualsiasi scelta autonoma.

## 7. Direttive Architetturali e Standard di Codice (Specifiche di Progetto)
- **Containerizzazione Completa:**
  - L'intero ambiente deve essere incapsulato in un container Docker autosufficiente.
  - Il container deve includere il modello open-source scaricato direttamente da Hugging Face (es. serie `Qwen/Qwen2.5`), l'interprete Python, tutte le dipendenze e gli script necessari all'esecuzione e al benchmark del progetto.
- **Aderenza a Lab 1 (`Lab1_Student_Handout.pdf`):**
  - Il codice deve seguire rigorosamente l'approccio e le tecniche presentate nel PDF del Laboratorio 1:
    - Caricamento locale del modello via libreria Hugging Face `transformers` (gestione chat template, greedy decoding con `temperature=0`, slicing dei nuovi token).
    - Gestione delle stop strings (`stop=["Observation:"]`) per impedire allucinazioni di output dei tool.
    - Loop ReAct strutturato nel formato a blocchi standard:
      ```text
      Thought: ...
      Action: <tool_name>
      Action Input: {"param": "value"}
      Observation: ...
      Final Answer: ...
      ```
    - Gestione degli errori di parsing con invio di messaggio di correzione formato (`FORMAT_REMINDER`).
    - Tool di calcolo basato su analisi dell'albero sintattico (`ast`).
- **Qualità del Codice e Convenzioni:**
  - Il codice deve essere semplice, modulare, pulito e altamente leggibile.
  - Nomi di variabili, funzioni e classi devono essere auto-esplicativi.
  - I commenti nel codice devono essere brevi, tecnici, non ridondanti e scritti rigorosamente in lingua inglese.


