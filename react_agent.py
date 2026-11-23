import json
import re
from dataclasses import dataclass
from config import FORMAT_REMINDER, MAX_STEPS
from src.logger import Step, StepLogger
from src.tools import ToolRegistry
from src.tools.calculator import CalculatorTool
from src.tools.wikipedia_search import WikipediaSearchTool

SYSTEM_PROMPT_TEMPLATE = """You are a precise, reasoning-oriented assistant that follows the ReAct framework.
You solve tasks step by step by alternating Thought, Action, and Observation.

You have access to the following tools:
{tool_descriptions}

At each step, you MUST respond in one of two formats:

Format 1 (when calling a tool):
Thought: <your step-by-step reasoning about what information is needed>
Action: <tool_name>
Action Input: {{"param_name": "value"}}

Format 2 (when you have reached the final answer):
Thought: <reasoning confirming you have all necessary facts>
Final Answer: <concise, accurate final response>

Rules:
- ALWAYS start your response with 'Thought:'.
- Provide EXACTLY one tool call per step.
- Do NOT fabricate tool outputs: stop immediately after 'Action Input:' and wait for the 'Observation:'.
- When using 'calculator', provide the exact mathematical formula in the 'expression' argument.
- When using 'wikipedia_search', provide the entity or keyword in the 'query' argument.
- Keep the 'Final Answer' concise, providing direct numerical values or specific entities.
"""


class ParseError(Exception):
    pass


@dataclass
class ParsedStep:
    thought: str
    action: str | None = None
    action_input: dict | None = None
    final_answer: str | None = None


def _parse_json_object(text: str) -> dict:
    cleaned = text.strip()
    # Strip markdown code blocks if wrapped
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    # Extract json object bracket
    match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback to key-value regex for loosely formatted json
        kv_pairs = re.findall(r'["\']?(\w+)["\']?\s*:\s*["\']?([^"\'}\],]+)["\']?', cleaned)
        if kv_pairs:
            return {k.strip(): v.strip() for k, v in kv_pairs}
        # Fallback to single string argument if parameter name is absent
        return {"expression": cleaned.strip("\"'{} \n")} if cleaned else {}


def parse_step(text: str) -> ParsedStep:
    thought_match = re.search(
        r"Thought\s*:\s*(.+?)(?=\nAction\s*:|\nFinal Answer\s*:|\nAnswer\s*:|\Z)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    thought = thought_match.group(1).strip() if thought_match else ""

    action_match = re.search(r"Action\s*:\s*([A-Za-z_]\w*)", text, re.IGNORECASE)
    answer_match = re.search(r"(?:Final Answer|Answer)\s*:\s*(.+)", text, re.DOTALL | re.IGNORECASE)

    # Disambiguate if both appear by position
    if action_match and answer_match:
        if action_match.start() < answer_match.start():
            answer_match = None
        else:
            action_match = None

    if answer_match:
        final_answer = answer_match.group(1).strip()
        return ParsedStep(thought=thought, final_answer=final_answer)

    if action_match:
        tool_name = action_match.group(1).strip()
        input_match = re.search(
            r"Action Input\s*:\s*(.+?)(?=\nObservation\s*:|\nThought\s*:|\Z)",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        raw_input = input_match.group(1).strip() if input_match else ""
        action_input = _parse_json_object(raw_input)
        return ParsedStep(thought=thought, action=tool_name, action_input=action_input)

    raise ParseError(f"Could not parse response into Action or Final Answer: {text[:200]}")


def build_default_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(WikipediaSearchTool(), alias="wikipedia")
    return registry


class ReActAgent:
    def __init__(
        self,
        llm,
        tool_registry: ToolRegistry | None = None,
        max_steps: int = MAX_STEPS,
        enable_self_reflection: bool = False,
    ):
        self.llm = llm
        self.tools = tool_registry or build_default_tool_registry()
        self.max_steps = max_steps
        self.enable_self_reflection = enable_self_reflection
        self.logger = StepLogger()

    def run(self, question: str) -> dict:
        self.logger = StepLogger()
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            tool_descriptions=self.tools.list_descriptions()
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}"},
        ]

        total_elapsed = 0.0
        total_tokens = 0

        for step_num in range(1, self.max_steps + 1):
            gen_res = self.llm.chat(messages, stop=["Observation:"])
            reply = gen_res.text
            total_elapsed += gen_res.elapsed
            total_tokens += gen_res.new_tokens

            messages.append({"role": "assistant", "content": reply})

            try:
                parsed = parse_step(reply)
            except ParseError:
                self.logger.log(
                    Step(
                        step_number=step_num,
                        thought="Format parsing failed",
                        parse_error=True,
                        elapsed=gen_res.elapsed,
                    )
                )
                messages.append({"role": "user", "content": FORMAT_REMINDER})
                continue

            if parsed.final_answer is not None:
                final_answer = parsed.final_answer
                if self.enable_self_reflection:
                    final_answer = self._self_reflect(messages, question, final_answer)

                self.logger.log(
                    Step(
                        step_number=step_num,
                        thought=parsed.thought,
                        answer=final_answer,
                        elapsed=gen_res.elapsed,
                    )
                )
                return {
                    "answer": final_answer,
                    "steps": self.logger.get_total_steps(),
                    "tool_calls": self.logger.get_tool_calls_count(),
                    "tool_breakdown": self.logger.get_tool_breakdown(),
                    "elapsed_seconds": round(total_elapsed, 4),
                    "total_tokens": total_tokens,
                }

            # Execute tool call
            observation = self.call_tool(parsed.action, parsed.action_input or {})
            self.logger.log(
                Step(
                    step_number=step_num,
                    thought=parsed.thought,
                    action=parsed.action,
                    action_input=parsed.action_input,
                    observation=observation,
                    elapsed=gen_res.elapsed,
                )
            )
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        return {
            "answer": "MAX_STEPS_REACHED",
            "steps": self.logger.get_total_steps(),
            "tool_calls": self.logger.get_tool_calls_count(),
            "tool_breakdown": self.logger.get_tool_breakdown(),
            "elapsed_seconds": round(total_elapsed, 4),
            "total_tokens": total_tokens,
        }

    def call_tool(self, name: str, args: dict) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'. Available: {list(self.tools._tools.keys())}"
        try:
            return str(tool(**args))
        except Exception as error:
            return f"Error: {error}"

    def _self_reflect(self, messages: list[dict], question: str, proposed_answer: str) -> str:
        reflection_prompt = (
            f"Review your proposed answer to the question: '{question}'\n"
            f"Proposed answer: {proposed_answer}\n\n"
            "Carefully cross-check the proposed answer against the tool observations provided in the conversation.\n"
            "If the answer contains any arithmetic error or factual mismatch, provide the corrected answer.\n"
            "Respond ONLY with the final corrected answer."
        )
        reflection_messages = list(messages)
        reflection_messages.append({"role": "user", "content": reflection_prompt})
        gen_res = self.llm.chat(reflection_messages, stop=["Observation:"])
        corrected = gen_res.text.strip()
        return corrected or proposed_answer

