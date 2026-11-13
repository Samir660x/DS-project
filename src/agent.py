import re
from src.logger import Step, StepLogger
from src.model import LLMClient
from src.prompts import REACT_SYSTEM_PROMPT
from src.tools import ToolRegistry

THOUGHT_RE = re.compile(r"Thought:\s*(.+?)(?=\nAction:|\nAnswer:|\Z)", re.DOTALL)
ACTION_RE = re.compile(r"Action:\s*(\w+)\((.+?)\)", re.DOTALL)
ANSWER_RE = re.compile(r"Answer:\s*(.+)", re.DOTALL)
KWARG_RE = re.compile(r'(\w+)\s*=\s*["\']([^"\']*)["\']')


class ReActAgent:
    def __init__(
        self,
        llm: LLMClient,
        tool_registry: ToolRegistry,
        max_steps: int = 8,
        enable_self_reflection: bool = False,
    ):
        self.llm = llm
        self.tools = tool_registry
        self.max_steps = max_steps
        self.enable_self_reflection = enable_self_reflection
        self.logger = StepLogger()

    def run(self, question: str) -> dict:
        self.logger = StepLogger()
        system_prompt = REACT_SYSTEM_PROMPT.format(
            tool_descriptions=self.tools.list_descriptions()
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        total_input_tokens = 0
        total_output_tokens = 0

        for step_num in range(1, self.max_steps + 1):
            response = self.llm.generate(messages)
            total_input_tokens += response.input_tokens
            total_output_tokens += response.output_tokens
            text = response.content

            thought_match = THOUGHT_RE.search(text)
            thought = thought_match.group(1).strip() if thought_match else text.strip()

            # Check if model produced final answer
            answer_match = ANSWER_RE.search(text)
            if answer_match:
                final_answer = answer_match.group(1).strip()
                if self.enable_self_reflection:
                    final_answer = self._self_reflect(messages, question, final_answer)

                self.logger.log(Step(step_number=step_num, thought=thought, answer=final_answer))
                return {
                    "answer": final_answer,
                    "steps": self.logger.get_total_steps(),
                    "tool_calls": self.logger.get_tool_calls_count(),
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                }

            # Parse tool invocation action
            action_match = ACTION_RE.search(text)
            if action_match:
                tool_name = action_match.group(1).strip()
                raw_args = action_match.group(2).strip()
                kwargs = dict(KWARG_RE.findall(raw_args))

                # Fallback to single parameter mapping
                if not kwargs and raw_args:
                    tool = self.tools.get(tool_name)
                    if tool and tool.inputs:
                        first_param = next(iter(tool.inputs))
                        kwargs = {first_param: raw_args.strip("\"'")}

                tool = self.tools.get(tool_name)
                if tool:
                    observation = tool(**kwargs)
                else:
                    observation = f"Error: Tool '{tool_name}' not found."

                self.logger.log(
                    Step(
                        step_number=step_num,
                        thought=thought,
                        action=tool_name,
                        action_input=kwargs,
                        observation=observation,
                    )
                )

                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": f"Observation: {observation}"})
            else:
                self.logger.log(Step(step_number=step_num, thought=thought))
                messages.append({"role": "assistant", "content": text})
                messages.append({
                    "role": "user",
                    "content": "Observation: Follow format: Thought -> Action or Thought -> Answer.",
                })

        # Return status when limit exceeded
        return {
            "answer": "MAX_STEPS_REACHED",
            "steps": self.logger.get_total_steps(),
            "tool_calls": self.logger.get_tool_calls_count(),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
        }

    def _self_reflect(self, messages: list[dict], question: str, proposed_answer: str) -> str:
        reflection_prompt = (
            f"Review your proposed answer to the question: '{question}'\n"
            f"Proposed answer: {proposed_answer}\n\n"
            "Is this answer correct and complete? If not, provide a corrected answer.\n"
            "Respond with ONLY the final answer (corrected if needed)."
        )
        reflection_messages = list(messages)
        reflection_messages.append({"role": "user", "content": reflection_prompt})
        response = self.llm.generate(reflection_messages)
        return response.content.strip()

