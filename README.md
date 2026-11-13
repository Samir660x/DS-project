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

Copy `.env.example` to `.env` and set your HuggingFace user access token:

```bash
cp .env.example .env
```

Edit `.env`:
```env
HF_TOKEN=hf_your_actual_token_here
```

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

# 3. Export HF token
export HF_TOKEN="your_token_here"
# or (Windows PowerShell): $env:HF_TOKEN="your_token_here"

# 4. Run CLI
python main.py ask "What year was the Eiffel Tower completed?"
python main.py benchmark --questions data/questions.json --output results/
```

---

## References

- **Paper:** Yao, S. et al. (2023). *ReAct: Synergizing reasoning and acting in language models*. In Proceedings of ICLR. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629).
- **Reference Library:** HuggingFace `smolagents` ([github.com/huggingface/smolagents](https://github.com/huggingface/smolagents)).

