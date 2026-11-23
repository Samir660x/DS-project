from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 512
MAX_STEPS = 8
TEMPERATURE = 0.0

QUESTIONS_PATH = Path("data/questions.json")
RESULTS_DIR = Path("results")

FORMAT_REMINDER = (
    "Your reply did not follow the required format. You must reply with either:\n"
    "Thought: <reasoning>\nAction: <tool_name>\nAction Input: {\"param\": \"value\"}\n\n"
    "or:\nThought: <reasoning>\nFinal Answer: <answer>"
)

