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
# Baseline (5 runs, reproduces Section 3.1)
docker compose run --rm react-agent benchmark --questions data/questions.json --output results/runs_baseline --runs 5

# Self-reflection (5 runs, reproduces Section 3.2)
docker compose run --rm react-agent benchmark --questions data/questions.json --output results/runs_self_reflection --self-reflection --runs 5
```

Outputs are written to the specified `--output` directory:
- `results.csv` (or `results_run{i}.csv` when `--runs > 1`) — Per-question records
- `summary.json` — Aggregate metrics, latency statistics (mean, std, 95% CI), and category breakdown
- `log_q*.json` (or `log_run{i}_q*.json` when `--runs > 1`) — Full execution traces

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

# 5. Reproduce reported benchmark results (5 runs each)
python main.py benchmark --questions data/questions.json --output results/runs_baseline --runs 5
python main.py benchmark --questions data/questions.json --output results/runs_self_reflection --self-reflection --runs 5
```

---

## 3. Reported Benchmark Results

### 3.1 Baseline (without `--self-reflection`, 5 runs)

Evaluated on `Qwen/Qwen2.5-1.5B-Instruct` (`MAX_STEPS=8`, greedy decoding, `runs=5`), recorded in `results/runs_baseline/summary.json`:

| Metric | ReAct Agent | Direct LLM | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **0.8667 (26/30)** | 0.5667 (17/30) | **+0.3000 (+9)** |
| **Latency (mean ± std)** | 6.8674 s ± 0.5949 s | 0.1525 s ± 0.0030 s | +6.7149 s |
| **Latency 95% CI** | [6.1289, 7.6059] s (± 0.7385 s) | [0.1488, 0.1563] s (± 0.0037 s) | — |
| **Mean Steps** | 2.63 | — | — |
| **Mean Tool Calls** | 1.67 | — | — |

| Category | Total | ReAct Agent | Direct LLM |
| :--- | :---: | :---: | :---: |
| Arithmetic Multi-step | 6 | **6 / 6** | 0 / 6 |
| Economic and Financial | 6 | **6 / 6** | 2 / 6 |
| History and Science | 6 | 4 / 6 | **6 / 6** |
| Institutions and Geography | 6 | 4 / 6 | **6 / 6** |
| Multi-hop Hybrid | 6 | **6 / 6** | 3 / 6 |

### 3.2 Self-Reflection (`--self-reflection`, 5 runs)

Evaluated with the same model and settings plus `--self-reflection` (`runs=5`), recorded in `results/runs_self_reflection/summary.json`:

| Metric | ReAct Agent | Direct LLM | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **0.8667 (26/30)** | 0.5667 (17/30) | **+0.3000 (+9)** |
| **Latency (mean ± std)** | 7.0081 s ± 0.9672 s | 0.1534 s ± 0.0064 s | +6.8547 s |
| **Latency 95% CI** | [5.8073, 8.2088] s (± 1.2007 s) | [0.1454, 0.1613] s (± 0.0079 s) | — |
| **Mean Steps** | 2.73 | — | — |
| **Mean Tool Calls** | 1.80 | — | — |

| Category | Total | ReAct Agent | Direct LLM |
| :--- | :---: | :---: | :---: |
| Arithmetic Multi-step | 6 | **6 / 6** | 0 / 6 |
| Economic and Financial | 6 | **5 / 6** | 2 / 6 |
| History and Science | 6 | 5 / 6 | **6 / 6** |
| Institutions and Geography | 6 | 4 / 6 | **6 / 6** |
| Multi-hop Hybrid | 6 | **6 / 6** | 3 / 6 |

Overall accuracy matches the baseline (`0.8667`, 26/30): in `results_run5.csv`, Q13 is fixed while Q7 regresses. The 95% latency confidence intervals overlap (`[6.1289, 7.6059] s` vs `[5.8073, 8.2088] s`), showing no statistically significant latency difference between the two configurations.
