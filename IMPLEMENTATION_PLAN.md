# ReAct Agent from First Principles — Piano di Implementazione

## Descrizione

Implementazione di un **ReAct agent** costruito da zero in Python, seguendo fedelmente il paper *Yao et al. (2023) "ReAct: Synergizing Reasoning and Acting in Language Models"* (ICLR 2023). L'agent alterna step di **Thought → Action → Observation** fino a produrre una risposta finale (`finish[answer]`), con un limite massimo di step per prevenire loop infiniti.

Il progetto prevede:
1. Un loop ReAct con due tool: **Calculator** e **Wikipedia Search**
2. Valutazione su **30 domande miste** (15 aritmetiche + 15 fattuali)
3. Confronto accuracy tra **ReAct agent** e **modello diretto** (baseline)
4. Report di steps e tool calls per domanda
5. Logging completo in JSONL + stdout colorato

**LLM backend:** LM Studio in modalità server OpenAI-compatible (`http://localhost:1234/v1`), con il modello selezionabile da `config.yaml`.

---

## User Review Required

> [!IMPORTANT]
> **Dataset di valutazione:** Il set da 30 domande verrà costruito dal gruppo usando **15 domande da GSM8K** (aritmetiche) + **15 domande da TriviaQA/HotpotQA** (fattuali). I docenti non hanno fornito un set predefinito.

> [!IMPORTANT]
> **Metrica di accuratezza:** Il paper usa **Exact Match (EM)** normalizzato (lowercase + rimozione punteggiatura/articoli). Questa scelta va **confermata con i docenti** prima della consegna finale, come indicato nelle domande aperte del progetto.

> [!NOTE]
> **Calcolatrice:** Il paper non specifica l'implementazione interna del tool `calculator`. Si usa `ast.parse()` + valutatore AST ristretto agli operatori aritmetici (`+`, `-`, `*`, `/`, `**`), che è l'approccio standard citato nelle implementazioni di riferimento del paper. Nessuna dipendenza aggiuntiva.

---

## Open Questions

> [!IMPORTANT]
> **Metrica di valutazione per le risposte fattuali:** Da chiedere al professore se preferisce Exact Match standard, keyword/F1 token overlap, o LLM-as-a-judge. Per ora si usa **EM normalizzato** (come il paper).

---

## Architettura del Sistema

```mermaid
flowchart TD
    A["main.py\nEntry point"] --> B["config.yaml\nParametri LLM + agent"]
    A --> C["agent/react_agent.py\nLoop ReAct"]
    C --> D["agent/llm_client.py\nOpenAI-compat. client\nlocalhost:1234"]
    C --> E["tools/calculator.py\nAST evaluator"]
    C --> F["tools/wikipedia_search.py\nWikipedia REST API"]
    C --> G["logger/trace_logger.py\nJSONL + rich stdout"]
    A --> H["evaluate.py\nLettura JSONL → metriche"]
    H --> I["logs/run_TIMESTAMP.jsonl\nTrace persistente"]
    G --> I
    J["data/questions.json\n30 domande + ground truth"] --> A
```

---

## Proposed Changes

### Component 1 — Configurazione e Bootstrap

#### [NEW] `config.yaml`
```yaml
llm:
  base_url: "http://localhost:1234/v1"
  api_key: "lm-studio"      # valore dummy richiesto dall'SDK
  model: "lmstudio-community/Meta-Llama-3-8B-Instruct-GGUF"
  temperature: 0.0
  max_tokens: 512

agent:
  max_steps: 7              # coerente con il paper (tipicamente 6-7 step)
  tools: ["search", "lookup", "calculator", "finish"]

evaluation:
  dataset_path: "data/questions.json"
  log_dir: "logs"
```

#### [NEW] `requirements.txt`
```
openai>=1.30.0
requests>=2.31.0
pyyaml>=6.0
rich>=13.0
```

---

### Component 2 — Dataset di Valutazione

#### [NEW] `data/questions.json`
Struttura:
```json
[
  {
    "id": 1,
    "type": "arithmetic",
    "question": "Janet's ducks lay 16 eggs per day...",
    "answer": "18",
    "source": "GSM8K"
  },
  {
    "id": 16,
    "type": "factual",
    "question": "Which city was the birthplace of Albert Einstein?",
    "answer": "Ulm",
    "source": "TriviaQA"
  }
]
```
- 15 domande `arithmetic` estratte da **GSM8K** (seed fisso per riproducibilità)
- 15 domande `factual` estratte da **TriviaQA** o **HotpotQA**

---

### Component 3 — LLM Client

#### [NEW] `agent/llm_client.py`
```python
from openai import OpenAI
import yaml

def build_client(config: dict) -> OpenAI:
    return OpenAI(
        base_url=config["llm"]["base_url"],
        api_key=config["llm"]["api_key"],
    )

def chat_completion(client: OpenAI, config: dict, messages: list[dict]) -> str:
    response = client.chat.completions.create(
        model=config["llm"]["model"],
        messages=messages,
        temperature=config["llm"]["temperature"],
        max_tokens=config["llm"]["max_tokens"],
        stop=["Observation:"],   # stop token: il modello si ferma prima dell'Observation
    )
    return response.choices[0].message.content.strip()
```

> [!NOTE]
> `stop=["Observation:"]` è fondamentale: il modello genera Thought + Action e si ferma. Il codice Python inietta l'Observation reale. Tecnica usata nel paper originale.

---

### Component 4 — Tools

#### [NEW] `tools/calculator.py`
```python
import ast
import operator

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg,
}

def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")

def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return str(_eval_node(tree.body))
    except Exception as e:
        return f"Error: {e}"
```

#### [NEW] `tools/wikipedia_search.py`
Implementa i **3 tool del paper**:

```python
import requests

WIKI_API = "https://en.wikipedia.org/api/rest_v1"
_current_page_sentences: list[str] = []

def search(entity: str) -> str:
    """search[entity] → primi 5 paragrafi della pagina Wikipedia."""
    ...

def lookup(keyword: str) -> str:
    """lookup[keyword] → prima frase della pagina corrente contenente keyword."""
    ...
```

| Tool | Firma paper | Comportamento |
|---|---|---|
| `search[entity]` | Cerca l'entità su Wikipedia | Restituisce il summary (primo paragrafo) |
| `lookup[keyword]` | Scorre la pagina attiva | Restituisce la frase contenente la keyword |
| `finish[answer]` | Termina il loop | Restituisce la risposta finale |
| `calculator[expr]` | Calcola espressione | Conforme all'uso combinato visto nei task numerici |

---

### Component 5 — ReAct Agent Loop

#### [NEW] `agent/react_agent.py`

```python
import re
from agent.llm_client import chat_completion
from tools.calculator import calculator
from tools.wikipedia_search import search, lookup
from logger.trace_logger import TraceLogger

SYSTEM_PROMPT = """You are a ReAct agent. Solve the question by alternating Thought, Action, Observation steps.

Available actions:
- search[entity]: search Wikipedia for entity
- lookup[keyword]: look up keyword in the current Wikipedia page
- calculator[expression]: evaluate a math expression
- finish[answer]: return the final answer

Format strictly as:
Thought: <your reasoning>
Action: <action_name>[<input>]
"""

ACTION_RE = re.compile(r"Action:\s*(\w+)\[(.+?)\]", re.DOTALL)

def run_agent(question: str, config: dict, client, logger: TraceLogger) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}"},
    ]
    
    max_steps = config["agent"]["max_steps"]
    steps, tool_calls = 0, 0
    final_answer = None

    for step in range(max_steps):
        raw = chat_completion(client, config, messages)
        logger.log_step(step, "LLM_OUTPUT", raw)

        match = ACTION_RE.search(raw)
        if not match:
            break

        action_name, action_input = match.group(1).lower(), match.group(2).strip()
        tool_calls += 1

        if action_name == "finish":
            final_answer = action_input
            logger.log_step(step, "FINISH", final_answer)
            break

        observation = dispatch_tool(action_name, action_input)
        logger.log_step(step, "OBSERVATION", observation)

        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": f"Observation: {observation}"})
        steps += 1

    return {"answer": final_answer, "steps": steps, "tool_calls": tool_calls}
```

---

### Component 6 — Logger

#### [NEW] `logger/trace_logger.py`

```python
import json, time
from pathlib import Path
from rich.console import Console

class TraceLogger:
    def __init__(self, log_dir: str, question_id: int):
        Path(log_dir).mkdir(exist_ok=True)
        ts = int(time.time())
        self.path = Path(log_dir) / f"run_{ts}_q{question_id}.jsonl"
        self.console = Console()

    def log_step(self, step: int, type_: str, content: str):
        record = {"step": step, "type": type_, "content": content, "ts": time.time()}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
        # stdout colorato
        color = {"LLM_OUTPUT": "cyan", "OBSERVATION": "green", "FINISH": "bold yellow"}
        self.console.print(f"[{color.get(type_, 'white')}][Step {step}] {type_}:[/]\n{content}\n")
```

---

### Component 7 — Main Script + Baseline

#### [NEW] `main.py`

Due modalità di esecuzione:
```bash
python main.py --mode react      # esegue l'agent ReAct su tutte le 30 domande
python main.py --mode baseline   # esegue il modello diretto (senza tool)
```

La **baseline** usa lo stesso LLM senza accesso ai tool — risponde direttamente alla domanda. Confronto identico a quello del paper (Standard Prompting vs ReAct).

---

### Component 8 — Evaluation Script

#### [NEW] `evaluate.py`

Legge i file JSONL in `logs/` e produce:

| Metrica | Descrizione |
|---|---|
| **Accuracy** | % risposte con Exact Match normalizzato vs ground truth |
| **Avg Steps** | Media di step del loop per domanda |
| **Avg Tool Calls** | Media di chiamate a tool per domanda |
| **Accuracy by type** | Separata per `arithmetic` e `factual` |
| **Accuracy ReAct vs Baseline** | Confronto diretto |

Output: tabella stampata con `rich.table` + CSV opzionale.

---

## Struttura Finale del Repository

```
Project/
├── config.yaml
├── requirements.txt
├── main.py                    # entry point (--mode react|baseline)
├── evaluate.py                # script di valutazione
├── agent/
│   ├── __init__.py
│   ├── react_agent.py         # loop ReAct
│   ├── llm_client.py          # client LM Studio
│   └── guidelines.md
├── tools/
│   ├── __init__.py
│   ├── calculator.py
│   └── wikipedia_search.py
├── logger/
│   ├── __init__.py
│   └── trace_logger.py
├── data/
│   └── questions.json         # 30 domande + ground truth
├── logs/                      # generato a runtime (JSONL)
├── Traccia.md
├── DOMANDE_APERTE.md
├── IMPLEMENTATION_PLAN.md
└── README.md
```

---

## Verification Plan

### Automated Tests

```bash
# 1. Installa dipendenze
pip install -r requirements.txt

# 2. Avvia LM Studio con il server attivo su localhost:1234

# 3. Test singola domanda (smoke test)
python main.py --mode react --question "What is 42 * 17?"

# 4. Run completo ReAct (30 domande)
python main.py --mode react

# 5. Run baseline (30 domande, stesso modello senza tool)
python main.py --mode baseline

# 6. Genera report di valutazione
python evaluate.py --log-dir logs/
```

### Manual Verification

1. **Formato ReAct corretto:** Verificare nei JSONL che ogni step abbia la struttura `Thought → Action → Observation`
2. **Stop token funzionante:** Il modello non deve generare `Observation:` da solo
3. **Step limit:** Verificare che nessuna run superi `max_steps` configurato
4. **Tool correttezza:**
   - Calculator: `42 * 17` → `714`
   - Wikipedia search: `search[Albert Einstein]` → sommario Wikipedia
   - Lookup: `lookup[birthplace]` → frase con la parola chiave
5. **Confronto accuracy:** ReAct dovrebbe superare la baseline sulle domande fattuali (come nel paper)

