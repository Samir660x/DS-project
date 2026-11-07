# Progetto 11: A ReAct agent built from first principles

**Category:** Agent architectures and reasoning  
**Level:** Foundation  
**Suggested tools:** Python, an open model from Hugging Face or an LLM API; optionally smolagents  

## Descrizione del Progetto
A ReAct agent alternates reasoning and action: it reasons about the question, calls a tool, reads the observation and decides what to do next. The group builds this loop without an agent framework, gives the agent a calculator and a Wikipedia search tool, logs every Thought, Action and Observation step, and enforces a limit on the number of steps. The experiment tests whether tools make a language model more accurate, and at what cost in steps and tool calls.

## Risultato Minimo (Obbligatorio)
- The agent loop with both tools and a step limit.
- Accuracy on 30 mixed arithmetic and factual questions compared with the same model answering directly.
- Steps and tool calls per question reported.

## Estensioni (Opzionali)
- A self-reflection step that reviews the answer before it is returned.

## Riferimenti Software e Paper
- **Paper di riferimento:** Yao, S. et al. (2023). *ReAct: Synergizing reasoning and acting in language models*. In Proceedings of ICLR. [arxiv.org/abs/2210.03629](https://arxiv.org/abs/2210.03629)
- **Software opzionale:** `github.com/huggingface/smolagents`
