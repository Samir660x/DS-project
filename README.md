# ReAct Agent Built from First Principles

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-green.svg)](https://www.docker.com/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](https://opensource.org/licenses/Apache-2.0)

An autonomous reasoning and tool-calling agent implementing the **ReAct (Reasoning and Acting)** framework from first principles without high-level agent libraries. Designed for local execution with open Hugging Face models (e.g., `Qwen/Qwen2.5-1.5B-Instruct`), AST-based safe evaluation, and containerized deployment.

---

## 1. Abstract

Language models struggle with multi-step arithmetic reasoning and factual knowledge obsolescence. The ReAct paradigm addresses these limitations by interleaving verbal reasoning traces (`Thought`) with deterministic tool executions (`Action`) and external feedback (`Observation`). In this project, we implement a ReAct agent from first principles using local open-weight language models via Hugging Face `transformers`. We evaluate the agent against direct greedy inference across a balanced benchmark of 30 questions covering arithmetic, financial calculus, history, science, geography, and multi-hop hybrid tasks. Experimental results highlight trade-offs in accuracy, latency, and reasoning step overhead.

---

## 2. Introduction

Standard large language models (LLMs) operate as closed-loop token predictors prone to arithmetic hallucination and factual drift. While external tool augmentations have gained popularity through comprehensive frameworks (e.g., LangChain, SmolAgents), framework abstractions obscure internal state transitions and error recovery semantics.

This project implements an end-to-end ReAct agent from foundational primitives following the University of Messina *Agentic AI and Multiagent Systems* Laboratory 1 specification:
1. **Local Weight Execution**: Zero external API dependencies via Hugging Face `transformers` greedy decoding.
2. **Deterministic Tool Integration**: An AST-isolated mathematical calculator and an entity-grounded Wikipedia interface.
3. **Robust Syntax Parsing**: State recovery via format reminders upon generation violations.
4. **Self-Reflection Verification**: An optional post-generation critical review step.

---

## 3. Related Work

- **ReAct (Yao et al., 2023)**: Demonstrated that synergizing reasoning and acting enables models to induce, track, and update action plans while handling exceptions.
- **Toolformer (Schick et al., 2023)**: Trained models to self-determine when and how to call external APIs.
- **Hugging Face smolagents**: Minimalist library demonstrating lightweight agent loops, contrasting code-agents against JSON tool-calling agents.

---

## 4. Method

### 4.1 System Architecture

The architecture consists of four tightly decoupled modules:
- **`LocalLLM` (`llm.py`)**: Manages model loading, automatic hardware detection (`cuda` -> `mps` -> `cpu`), chat templating, greedy decoding (`temperature=0`), and generation truncation via `stop_strings=["Observation:"]`.
- **`ReActAgent` (`react_agent.py`)**: Controls the `Thought -> Action -> Observation` state loop, message history aggregation, format recovery, and terminal conditions.
- **Tool Registry (`src/tools/`)**:
  - `calculator`: Abstract Syntax Tree (`ast`) evaluator restricting operations to safe arithmetic nodes and mathematical functions (`sqrt`, `abs`, `round`), completely eliminating code-injection vectors (`eval`).
  - `wikipedia_search`: Structured query retrieval using the standard Wikipedia API with disambiguation handling.
- **Benchmark Evaluator (`evaluate.py`)**: Quantitative framework evaluating accuracy, execution latency, step count, and tool breakdown against direct inference.

```
       +--------------------------------------------------+
       |                   User Prompt                    |
       +--------------------------------------------------+
                                |
                                v
               +----------------------------------+
               |     ReAct Reasoning Loop         |
               |                                  |
               |  1. Thought Generation           |
               |  2. Action & Input Parsing       |
               +----------------------------------+
                     /                      \
      [Tool Invocations]              [Terminal Answer]
            /        \                        |
           v          v                       v
     +----------+  +-----------+     +------------------+
     |Calculator|  | Wikipedia |     | Optional Self-   |
     |  (AST)   |  |  Search   |     | Reflection Review|
     +----------+  +-----------+     +------------------+
           \          /                       |
            v        v                        v
       +------------------+          +------------------+
       |   Observation    |          |   Final Output   |
       +------------------+          +------------------+
```

### 4.2 Interaction Format

The agent enforces a strict block format:
```text
Thought: <step-by-step reasoning>
Action: <tool_name>
Action Input: {"param_name": "value"}
Observation: <external environment result>
...
Final Answer: <concise answer>
```

When a syntax violation occurs, the agent appends a `FORMAT_REMINDER` system turn, prompting the model to re-align its output structure without terminating execution.

---

## 5. Experiments and Results

### 5.1 Benchmark Dataset

The evaluation suite (`data/questions.json`) contains 30 questions partitioned into 5 balanced categories (6 questions each):
1. **Arithmetic Multi-step**: Operator precedence, large multipliers, and powers.
2. **Economic and Financial**: Margins, simple interest, break-even units, and VAT extraction.
3. **History and Science**: Precision years, discoverers, and scientific milestones.
4. **Institutions and Geography**: Capitals, institutional seats, and geographical elevations.
5. **Multi-hop Hybrid**: Combined retrieval and numerical computation.

### 5.2 Evaluation Metrics

1. **Accuracy ($Acc$)**:
   - Numerical: Absolute tolerance $|y_{pred} - y_{gt}| \le 0.01$.
   - Factual: Text normalization and key entity substring containment.
2. **Mean Latency ($T_{avg}$)**: High-resolution timing via `time.perf_counter()`.
3. **Tool Invocations ($N_{tools}$)**: Total and per-tool count (`calculator` vs `wikipedia_search`).
4. **Reasoning Steps ($N_{steps}$)**: Completed iterations before terminal `Final Answer`.

---

## 6. Limitations and Ethical Considerations

- **Compute & Latency Overhead**: The sequential ReAct loop invokes the language model multiple times per query, increasing wall-clock inference time compared to single-pass direct decoding.
- **Context Length Scaling**: Multi-turn history grows linearly with step count, requiring context management for lengthy multi-hop traces.
- **Safety Sandboxing**: All arithmetic evaluations are restricted to AST safe nodes to prevent arbitrary code execution on host environments.

---

## 7. Setup and Execution

### 7.1 Running with Docker (Recommended)

The container encapsulates Python 3.12 in an isolated virtual environment (`/app/.venv`) with pre-downloaded model weights.

#### Step 1: Configure Environment

```bash
cp .env.example .env
# Edit .env and insert your Hugging Face Token (if required for downloads)
```

#### Step 2: Build the Container

```bash
docker compose build
```

#### Step 3: Run Single Query

```bash
# Ask a single question
docker compose run --rm react-agent ask "What is (45 * 18) + (2^8 - 134) / 4?"

# Ask with self-reflection enabled
docker compose run --rm react-agent ask "Calculate simple interest on 15000 at 4% for 5 years." --self-reflection
```

#### Step 4: Run Full Evaluation Benchmark

```bash
docker compose run --rm react-agent benchmark --questions data/questions.json --output results/
```

Results are saved to:
- `results/results.csv`: Detailed itemized per-question records.
- `results/summary.json`: Aggregate metrics and category breakdowns.
- `results/log_q*.json`: Complete execution traces for every individual question.

#### Step 5: GPU Acceleration (Optional)

The image includes standard PyTorch with CUDA runtime. If NVIDIA Container Toolkit is installed, launch with:
```bash
docker run --gpus all --rm -v $(pwd)/results:/app/results react-agent benchmark
```
On machines without an NVIDIA GPU, execution automatically defaults to CPU without runtime errors.

#### Step 6: Reusing a Container Across Multiple Commands

To avoid creating a new container for every command, either open an interactive shell or keep a persistent container running in the background:

```bash
# Option A: Interactive shell session
docker compose run --rm --entrypoint bash react-agent
# Inside the container:
python main.py ask "What is the capital of Australia?"
python main.py benchmark --questions data/questions.json --output results/

# Option B: Persistent background container
docker compose run -d --name react-dev --entrypoint sleep react-agent infinity
docker exec -it react-dev python main.py ask "What is the capital of Australia?"
docker exec -it react-dev python main.py benchmark --questions data/questions.json --output results/
docker exec -it react-dev python main.py benchmark --questions data/questions.json --output results/ --self-reflection
# Stop and remove when done:
docker rm -f react-dev
```

---

### 7.2 Running Locally

```bash
# 1. Create and activate Python 3.12 virtual environment
python -m venv .venv
source .venv/bin/activate       # On Linux/macOS
# or: .venv\Scripts\Activate.ps1   # On Windows

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Run component test suite
python -m unittest tests/test_components.py -v

# 4. Run CLI
python main.py ask "What is the capital of Australia?"
python main.py benchmark --questions data/questions.json --output results/
```

---

## 8. References

- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. In International Conference on Learning Representations (ICLR). [arXiv:2210.03629](https://arxiv.org/abs/2210.03629).
- Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). *Toolformer: Language Models Can Teach Themselves to Use Tools*. In NeurIPS.
- University of Messina, Department of Engineering. *Lab 1: Building LLM agents with local Hugging Face models*. Course on Agentic AI and Multiagent Systems.

