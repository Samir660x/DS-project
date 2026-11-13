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
    timestamp: float = field(default_factory=time.time)


class StepLogger:
    def __init__(self):
        self.steps: list[Step] = []

    def log(self, step: Step):
        self.steps.append(step)
        self._print_step(step)

    def _print_step(self, step: Step):
        # Print formatted step trace
        separator = "=" * 60
        print(f"\n{separator}\nStep {step.step_number}\n{separator}")
        print(f"Thought: {step.thought}")
        if step.action:
            print(f"Action: {step.action}({step.action_input})")
        if step.observation:
            print(f"Observation: {step.observation}")
        if step.answer:
            print(f"Answer: {step.answer}")

    def save(self, destination: Path):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with open(destination, "w", encoding="utf-8") as file:
            json.dump([asdict(step) for step in self.steps], file, indent=2, ensure_ascii=False)

    def get_total_steps(self) -> int:
        return len(self.steps)

    def get_tool_calls_count(self) -> int:
        return sum(1 for step in self.steps if step.action is not None)
