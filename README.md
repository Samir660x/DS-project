# ReAct Agent Built from First Principles

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-green.svg)](https://www.docker.com/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](https://opensource.org/licenses/Apache-2.0)

Local **ReAct (Reasoning and Acting)** agent implemented from first principles with Hugging Face `transformers` (`Qwen/Qwen2.5-1.5B-Instruct`), an AST-safe calculator, and a Wikipedia search tool.

---

## Project Structure

- `main.py` — CLI entry point (`ask`, `benchmark`)
- `react_agent.py` — ReAct loop (`Thought -> Action -> Observation`), syntax recovery, optional self-reflection
- `llm.py` — `LocalLLM` wrapper (auto device `cuda -> mps -> cpu`, greedy decoding, `stop_strings=["Observation:"]`)
- `evaluate.py` — Benchmark runner comparing ReAct Agent vs Direct LLM
- `config.py` — Model, path, and step-limit (`MAX_STEPS=8`) constants
- `src/tools/calculator.py` — AST-based arithmetic evaluator (`sqrt`, `abs`, `round`)
- `src/tools/wikipedia_search.py` — Wikipedia API entity lookup
- `data/questions.json` — 30-question evaluation benchmark across 5 categories
- `tests/test_components.py` — Unit tests using `FakeLLM` (no model download required)

---

## 1. Setup and Execution with Docker (Recommended)

The container bundles Python 3.12 (`/app/.venv`) and pre-downloads the model weights at build time.

### 1.1 Configure and Build

```bash
cp .env.example .env
# Optional: add your Hugging Face token to .env if required for downloads
docker compose build
```

### 1.2 Run a Single Query

```bash
# Standard ReAct execution
docker compose run --rm react-agent ask "What is (45 * 18) + (2^8 - 134) / 4?"

# With post-generation self-reflection
docker compose run --rm react-agent ask "Calculate simple interest on 15000 at 4% for 5 years." --self-reflection
```

### 1.3 Reproduce Reported Benchmark Results

```bash
# Baseline (reproduces Section 3)
docker compose run --rm react-agent benchmark --questions data/questions.json --output results/

# Optional: with self-reflection
docker compose run --rm react-agent benchmark --questions data/questions.json --output results/ --self-reflection
```

Outputs are written to:
- `results/results.csv` — Per-question records
- `results/summary.json` — Aggregate metrics and category breakdown
- `results/log_q*.json` — Full execution traces

### 1.4 GPU Acceleration (Optional)

If NVIDIA Container Toolkit is available:
```bash
docker run --gpus all --rm -v $(pwd)/results:/app/results react-agent benchmark
```
Without an NVIDIA GPU, execution falls back to CPU automatically.

### 1.5 Reuse a Container Across Multiple Commands

```bash
# Option A: Interactive shell
docker compose run --rm --entrypoint bash react-agent
python main.py ask "What is the capital of Australia?"
python main.py benchmark --questions data/questions.json --output results/

# Option B: Persistent background container
docker compose run -d --name react-dev --entrypoint sleep react-agent infinity
docker exec -it react-dev python main.py ask "What is the capital of Australia?"
docker exec -it react-dev python -m unittest tests/test_components.py -v
docker exec -it react-dev python main.py benchmark --questions data/questions.json --output results/

# Cleanup
docker stop react-dev && docker rm react-dev
```

---

## 2. Local Setup and Execution

```bash
# 1. Create and activate Python 3.12 virtual environment
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\Activate.ps1       # Windows PowerShell

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Run unit tests (no model required)
python -m unittest tests/test_components.py -v

# 4. Run single query
python main.py ask "What is the capital of Australia?"

# 5. Reproduce reported benchmark results
python main.py benchmark --questions data/questions.json --output results/
python main.py benchmark --questions data/questions.json --output results/ --self-reflection
```

---

## 3. Reported Benchmark Results

Baseline results on `Qwen/Qwen2.5-1.5B-Instruct` (`MAX_STEPS=8`, greedy decoding, without `--self-reflection`), recorded in `results/summary.json`:

| Metric | ReAct Agent | Direct LLM | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **0.8667 (26/30)** | 0.5667 (17/30) | **+0.3000 (+9)** |
| **Mean Latency** | 7.01 s | 0.14 s | +6.87 s |
| **Mean Steps** | 2.77 | — | — |
| **Mean Tool Calls** | 1.80 | — | — |

| Category | Total | ReAct Agent | Direct LLM |
| :--- | :---: | :---: | :---: |
| Arithmetic Multi-step | 6 | **6 / 6** | 0 / 6 |
| Economic and Financial | 6 | **5 / 6** | 2 / 6 |
| History and Science | 6 | 5 / 6 | **6 / 6** |
| Institutions and Geography | 6 | 4 / 6 | **6 / 6** |
| Multi-hop Hybrid | 6 | **6 / 6** | 3 / 6 |

With `--self-reflection`, overall accuracy remains `0.8667` (26/30): Q13 is fixed, while Q7 regresses.
