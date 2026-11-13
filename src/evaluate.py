import csv
import json
from pathlib import Path
from src.agent import ReActAgent
from src.model import LLMClient


def load_questions(path: Path) -> list[dict]:
    # TODO (Open Question #1): Verify dataset source (GSM8K/HotpotQA vs instructor provided)
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def normalize_answer(text: str) -> str:
    return text.strip().lower().rstrip(".")


# TODO (Open Question #2): Refine metric (exact match vs keyword vs LLM-as-a-judge)
def check_accuracy(predicted: str, ground_truth: str) -> bool:
    norm_pred = normalize_answer(predicted)
    norm_gt = normalize_answer(ground_truth)
    return norm_gt in norm_pred


def run_benchmark(
    agent: ReActAgent,
    direct_llm: LLMClient,
    questions_path: Path,
    output_dir: Path,
) -> dict:
    questions = load_questions(questions_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for item in questions:
        question_text = item["question"]
        ground_truth = item["ground_truth"]

        # Run ReAct agent with tools
        agent_res = agent.run(question_text)
        agent_correct = check_accuracy(agent_res["answer"], ground_truth)

        # Run direct LLM without tools
        direct_resp = direct_llm.generate([{"role": "user", "content": question_text}])
        direct_correct = check_accuracy(direct_resp.content, ground_truth)

        record = {
            "id": item["id"],
            "type": item["type"],
            "question": question_text,
            "ground_truth": ground_truth,
            "agent_answer": agent_res["answer"],
            "agent_correct": agent_correct,
            "agent_steps": agent_res["steps"],
            "agent_tool_calls": agent_res["tool_calls"],
            "agent_input_tokens": agent_res["input_tokens"],
            "agent_output_tokens": agent_res["output_tokens"],
            "direct_answer": direct_resp.content.strip(),
            "direct_correct": direct_correct,
        }
        results.append(record)

        agent.logger.save(output_dir / f"log_q{item['id']}.json")

    # Save detailed CSV output
    csv_file = output_dir / "results.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Compute aggregate performance summary
    total = len(results)
    agent_acc = sum(r["agent_correct"] for r in results) / total if total > 0 else 0.0
    direct_acc = sum(r["direct_correct"] for r in results) / total if total > 0 else 0.0
    avg_steps = sum(r["agent_steps"] for r in results) / total if total > 0 else 0.0
    avg_tools = sum(r["agent_tool_calls"] for r in results) / total if total > 0 else 0.0

    summary = {
        "total_questions": total,
        "agent_accuracy": round(agent_acc, 4),
        "direct_accuracy": round(direct_acc, 4),
        "accuracy_delta": round(agent_acc - direct_acc, 4),
        "avg_steps_per_question": round(avg_steps, 2),
        "avg_tool_calls_per_question": round(avg_tools, 2),
    }

    summary_file = output_dir / "summary.json"
    with open(summary_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 50 + "\nBENCHMARK SUMMARY\n" + "=" * 50)
    for key, value in summary.items():
        print(f"  {key}: {value}")

    return summary

