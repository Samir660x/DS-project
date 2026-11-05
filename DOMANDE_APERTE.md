# Domande Aperte - Progetto Integrazione Stack4Things e Agentic AI

Questo documento traccia le questioni aperte e le decisioni architetturali da chiarire con i docenti o all'interno del gruppo prima o durante la fase di sviluppo.

---

### 1. Framework dell'Agente AI
* **Opzioni:**
  * **Python puro:** Client HTTP (`httpx`/`requests`) con loop ReAct/Tool-Calling implementato nativamente, senza dipendenze da framework esterni complessi.
  * **Framework agentico:** Utilizzo di librerie dedicate (es. LangChain, LangGraph, LlamaIndex).
* **Ipotesi attuale:** Python puro (preferibile per trasparenza accademica e controllo puntuale sulla gestione delle eccezioni e dei timeout).
* **Stato:** Da confermare.

---

### 2. Modello LLM e Server di Inferenza
* **Opzioni:**
  * **Modello locale:** Eseguito localmente tramite engine come Ollama, vLLM o llama.cpp (es. Llama 3.1, Mistral, Qwen 2.5 con supporto a Function Calling / Tool Calling).
  * **API cloud:** Servizi gestiti (es. OpenAI GPT-4o, Google Gemini, Anthropic Claude).
* **Aspetti tecnici collegati:** In caso di modello locale, verificare la VRAM/RAM disponibile sulla macchina di esecuzione e la precisione del modello nel generare chiamate JSON strutturate per i tool senza allucinazioni sui parametri.
* **Ipotesi attuale:** Modello locale.
* **Stato:** Da confermare.

---

### 3. Criteri e Meccanismo di Human-in-the-Loop (HITL)
* **Domande:**
  * Quali operazioni esatte devono richiedere la conferma obbligatoria dell'operatore? (Es. solo iniezione ed eliminazione di plugin, o anche riavvio di board e stop di servizi?)
  * Con quale modalità l'agente deve sospendere l'esecuzione e attendere il consenso umano? (Prompt interattivo `[y/N]` da CLI, token di autorizzazione, o interazione via API?)
* **Stato:** Da definire.

---

### 4. Identità Keystone e Ruolo RBAC dell'Agente
* **Domande:**
  * L'agente deve autenticarsi come utente dedicato con credenziali proprie o utilizzerà le credenziali `admin` di default del laboratorio (`s4t`)?
  * Quale ruolo OpenStack/IoTronic deve possedere l'agente per rispettare il principio del minimo privilegio? (Es. `admin_iot_project`, `manager_iot_project`, `user_iot`, o un ruolo custom con permessi di sola lettura + esecuzione controllata?)
* **Stato:** Da definire.

---

### 5. Interfaccia Utente e Modalità di Interazione
* **Domande:**
  * Qual è il formato di interazione primario atteso per la consegna/valutazione? (CLI a riga di comando interattiva tipo REPL, script parametrico con file di test, o semplice dashboard web?)
* **Stato:** Da definire.

---

### 6. Struttura e Formato del Resoconto dei Fallimenti Parziali
* **Domande:**
  * Come deve essere presentato all'utente l'esito di una chiamata su flotta in caso di fallimenti parziali (alcune board riuscite, alcune offline, alcune in timeout)?
  * È preferibile un resoconto puramente in linguaggio naturale sintetizzato dall'LLM, un report tabellare strutturato, oppure un oggetto JSON dettagliato contenente lo stato per ogni nodo?
* **Stato:** Da definire.

