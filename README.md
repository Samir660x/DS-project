# ReAct Agent Built from First Principles

A lightweight ReAct (Reasoning and Acting) agent built in pure Python from first principles, following the ReAct framework (Yao et al., 2023) and taking structural inspiration from HuggingFace `smolagents`.

The implementation features an explicit Thought -> Action -> Observation loop with tool execution, step limits, structured JSON logging, and comparative evaluation against direct LLM inference.

---

## Architecture Overview

```
                      +-------------------+
                      |    User Query     |
                      +---------+---------+
                                |
                                v
               +---------------------------------+
               |          ReAct Loop             |
               |                                 |
         +---->| 1. LLM Reasoning (Thought)      |
         |     | 2. Action Selection / Parsing   |
         |     +----------------+----------------+
         |                      |
         |          +-----------+-----------+
         |          |                       |
         |          v                       v
         |   [Calculator]              [Wikipedia]
         |          |                       |
         |          +-----------+-----------+
         |                      |
         |                      v
         +------------ 3. Observation Return
                                |
                   (Model decides termination)
                                |
                                v
                      +-------------------+
                      |   Final Answer    |
                      +-------------------+
```

---

## Directory Structure

```
.
├── DIRETTIVE/               # Project proposal and guidelines
├── data/
│   └── questions.json       # 30 benchmark questions (arithmetic & factual)
├── src/
│   ├── __init__.py
│   ├── agent.py             # Core ReAct agent loop
│   ├── evaluate.py          # Benchmark runner and metric computation
│   ├── logger.py            # Structured step logging
│   ├── model.py             # LLM API client wrapper
│   ├── prompts.py           # ReAct system prompt template
│   └── tools/
│       ├── __init__.py      # Tool abstract class and ToolRegistry
│       ├── calculator.py    # Safe AST calculator tool
│       └── wikipedia_search.py # Wikipedia lookup tool
├── Dockerfile               # Container definition with isolated venv
├── docker-compose.yml       # Docker compose service definition
├── requirements.txt         # Dependencies (requests, wikipedia)
├── .env.example             # Environment variable template
├── main.py                  # CLI entry point
└── README.md
```

---

## Prerequisites & Setup

### Environment Variables

By default, the project runs locally using the containerized **Ollama** service with `qwen2.5:7b`, requiring no API keys.

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

The default `.env` is pre-configured for the Docker Ollama service:
```env
LLM_API_KEY=ollama
LLM_API_URL=http://ollama:11434/v1/chat/completions
LLM_MODEL=qwen2.5:7b
```

*(Optional)* If you wish to use an external cloud provider instead of local Ollama (e.g. Groq, OpenRouter, or Hugging Face), update the variables in `.env` as documented in [.env.example](file:///d:/OneDrive%20-%20unime.it/Roba_Mia/Magistrale/2Anno/Dystributed_System_project/.env.example).

---

## Running with Docker (Recommended)

The environment runs two coordinated containers:
- **`ollama`**: Runs local open-source LLMs (e.g. `qwen2.5:7b`) with volume persistence for weights.
- **`react-agent`**: Executes the ReAct agent in an isolated Python 3.12 virtual environment (`/app/.venv`).

### 1. Start Ollama and Pull the Model

Start the Ollama daemon:
```bash
docker compose up -d ollama
```

Pull the 7B model inside the Ollama container (only needed once):
```bash
docker compose exec ollama ollama pull qwen2.5:7b
```

### 2. Build the Agent Image

```bash
docker compose build react-agent
```

### 3. Run a Single Question

```bash
docker compose run --rm react-agent ask "What is 347 * 29 + 158?"
```

With optional self-reflection:
```bash
docker compose run --rm react-agent ask "What is (1250 - 435) / 5?" --self-reflection
```

### 4. Run the Evaluation Benchmark

Evaluates both the ReAct agent and direct LLM calls across the 30 questions in `data/questions.json`:

```bash
docker compose run --rm react-agent benchmark --questions data/questions.json --output results/
```

Outputs will be saved in `./results/`:
- `results.csv`: Per-question answers, correctness, step count, tool call count, token usage.
- `summary.json`: Aggregated accuracy, delta, average steps, and average tool calls.
- `log_q*.json`: Step-by-step traces for each individual question.

---

## Running Locally

If running without Docker:

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate       # On Linux/macOS
# or: .venv\Scripts\activate   # On Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure LLM endpoint (e.g. local Ollama running on host)
export LLM_API_KEY="ollama"
export LLM_API_URL="http://localhost:11434/v1/chat/completions"
export LLM_MODEL="qwen2.5:7b"
# or (Windows PowerShell):
# $env:LLM_API_KEY="ollama"
# $env:LLM_API_URL="http://localhost:11434/v1/chat/completions"
# $env:LLM_MODEL="qwen2.5:7b"

# 4. Run CLI
python main.py ask "What year was the Eiffel Tower completed?"
python main.py benchmark --questions data/questions.json --output results/
```

---

## References

- **Paper:** Yao, S. et al. (2023). *ReAct: Synergizing reasoning and acting in language models*. In Proceedings of ICLR. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629).
- **Reference Library:** HuggingFace `smolagents` ([github.com/huggingface/smolagents](https://github.com/huggingface/smolagents)).

