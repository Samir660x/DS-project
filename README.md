# DS-project: Integration of Stack4Things and Agentic AI

Progetto per il corso di Sistemi Distribuiti incentrato sull'integrazione tra un Agente AI e la piattaforma IoT **Stack4Things / IoTronic**.

## Obiettivo del Progetto
Realizzare un agente AI che operi come client di Stack4Things:
* Riceve obiettivi in linguaggio naturale dall'operatore.
* Pianifica ed esegue chiamate alle API REST di IoTronic (utilizzate come *Tools* / *RPC*).
* Gestisce le anomalie tipiche dei sistemi distribuiti: timeout di rete, board offline, fallimenti parziali su chiamate a flotte (*fleet calls*).
* Implementa controlli di sicurezza: policy di *Human-in-the-Loop* (HITL) per azioni critiche e principio del minimo privilegio su Keystone (OpenStack RBAC).

## Requisiti Minimi
1. Listare le board e il rispettivo stato operativo.
2. Invocare e iniettare plugin su una singola board o su una flotta tramite API.
3. Gestire e riportare correttamente all'utente i fallimenti parziali.
