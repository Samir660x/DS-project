import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Step:
    step_number: int
    thought: str
    action: str | None = None
    action_input: dict | None = None
    observation: str | None = None
    answer: str | None = None
    elapsed: float = 0.0
    parse_error: bool = False
    timestamp: float = field(default_factory=time.time)


class StepLogger:
    def __init__(self):
        self.steps: list[Step] = []

    def log(self, step: Step) -> None:
        self.steps.append(step)
        self._print_step(step)

    def _print_step(self, step: Step) -> None:
        divider = "-" * 50
        print(f"\n{divider}\nStep {step.step_number}")
        if step.thought:
            print(f"Thought: {step.thought}")
        if step.action:
            print(f"Action: {step.action}")
            print(f"Action Input: {step.action_input}")
        if step.observation:
            print(f"Observation: {step.observation}")
        if step.answer:
            print(f"Final Answer: {step.answer}")
        if step.parse_error:
            print("[Warning: Format error detected - FORMAT_REMINDER sent]")

    def save(self, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with open(destination, "w", encoding="utf-8") as file:
            json.dump([asdict(step) for step in self.steps], file, indent=2, ensure_ascii=False)

    def get_total_steps(self) -> int:
        return len(self.steps)

    def get_tool_calls_count(self) -> int:
        return sum(1 for step in self.steps if step.action is not None)

    def get_tool_breakdown(self) -> dict[str, int]:
        breakdown = {"calculator": 0, "wikipedia_search": 0}
        for step in self.steps:
            if step.action:
                normalized_action = "wikipedia_search" if "wiki" in step.action else step.action
                breakdown[normalized_action] = breakdown.get(normalized_action, 0) + 1
        return breakdown

