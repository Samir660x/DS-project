import csv
import json
import math
import re
import statistics
from pathlib import Path
from config import QUESTIONS_PATH, RESULTS_DIR
from react_agent import ReActAgent

_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def compute_latency_stats(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {
            "n_runs": 0,
            "mean_sec": 0.0,
            "std_sec": 0.0,
            "ci95_low_sec": 0.0,
            "ci95_high_sec": 0.0,
            "ci95_margin_sec": 0.0,
        }
    mean_val = statistics.mean(values)
    if n == 1:
        return {
            "n_runs": 1,
            "mean_sec": round(mean_val, 4),
            "std_sec": 0.0,
            "ci95_low_sec": round(mean_val, 4),
            "ci95_high_sec": round(mean_val, 4),
            "ci95_margin_sec": 0.0,
        }
    std_val = statistics.stdev(values)
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    margin = t_crit * std_val / math.sqrt(n)
    return {
        "n_runs": n,
        "mean_sec": round(mean_val, 4),
        "std_sec": round(std_val, 4),
        "ci95_low_sec": round(mean_val - margin, 4),
        "ci95_high_sec": round(mean_val + margin, 4),
        "ci95_margin_sec": round(margin, 4),
    }


def load_questions(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(cleaned.split())


def check_numeric_match(predicted: str, ground_truth: str, tolerance: float = 0.01) -> bool:
    try:
        # Search for potential float numbers in the predicted string
        numbers = re.findall(r"[-+]?\d*\.?\d+", predicted.replace(",", ""))
        gt_val = float(ground_truth)
        for num_str in numbers:
            try:
                if abs(float(num_str) - gt_val) <= tolerance:
                    return True
            except ValueError:
                continue
        return False
    except ValueError:
        return False


def check_factual_match(predicted: str, ground_truth: str) -> bool:
    norm_pred = normalize_text(re.sub(r"(?<=\d),(?=\d)", "", predicted))
    norm_gt = normalize_text(re.sub(r"(?<=\d),(?=\d)", "", ground_truth))
    return norm_gt in norm_pred


def check_accuracy(predicted: str, ground_truth: str, question_type: str) -> bool:
    if question_type in ("arithmetic", "economic", "hybrid"):
        return check_numeric_match(predicted, ground_truth)
    return check_factual_match(predicted, ground_truth)


def run_benchmark(
    agent: ReActAgent,
    direct_llm,
    questions_path: Path = QUESTIONS_PATH,
    output_dir: Path = RESULTS_DIR,
    limit: int | None = None,
    runs: int = 1,
) -> dict:
    if runs < 1:
        raise ValueError("runs must be >= 1")

    questions = load_questions(questions_path)
    if limit:
        questions = questions[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    run_agent_means: list[float] = []
    run_direct_means: list[float] = []
    records: list[dict] = []

    for run_idx in range(1, runs + 1):
        if runs > 1:
            print(f"\n=== Run {run_idx}/{runs} ===")
        print(f"\nStarting benchmark on {len(questions)} questions...")
        print(f"{'ID':<4} {'Type':<18} {'Agent Correct':<14} {'Direct Correct':<15} {'Agent Time':<12}")
        print("-" * 65)

        run_records = []
        for item in questions:
            q_id = item["id"]
            q_type = item["type"]
            q_text = item["question"]
            ground_truth = item["ground_truth"]

            # Run ReAct Agent
            agent_res = agent.run(q_text)
            agent_correct = check_accuracy(agent_res["answer"], ground_truth, q_type)

            # Run Direct LLM baseline (greedy decoding without tools)
            direct_prompt = (
                f"Answer the following question directly. Provide ONLY the concise final answer (number or entity name):\n{q_text}"
            )
            direct_gen = direct_llm.chat([{"role": "user", "content": direct_prompt}], temperature=0.0)
            direct_answer = direct_gen.text.strip()
            direct_correct = check_accuracy(direct_answer, ground_truth, q_type)

            record = {
                "id": q_id,
                "type": q_type,
                "category": item.get("category", ""),
                "question": q_text,
                "ground_truth": ground_truth,
                "agent_answer": agent_res["answer"],
                "agent_correct": agent_correct,
                "agent_steps": agent_res["steps"],
                "agent_tool_calls": agent_res["tool_calls"],
                "agent_tool_breakdown": json.dumps(agent_res.get("tool_breakdown", {})),
                "agent_time_sec": agent_res["elapsed_seconds"],
                "direct_answer": direct_answer,
                "direct_correct": direct_correct,
                "direct_time_sec": round(direct_gen.elapsed, 4),
            }
            run_records.append(record)

            log_name = f"log_q{q_id}.json" if runs == 1 else f"log_run{run_idx}_q{q_id}.json"
            agent.logger.save(output_dir / log_name)

            print(
                f"{q_id:<4} {q_type:<18} {str(agent_correct):<14} {str(direct_correct):<15} {agent_res['elapsed_seconds']:<12.2f}"
            )

        csv_name = "results.csv" if runs == 1 else f"results_run{run_idx}.csv"
        csv_path = output_dir / csv_name
        with open(csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(run_records[0].keys()))
            writer.writeheader()
            writer.writerows(run_records)

        run_total = len(run_records)
        run_agent_means.append(sum(r["agent_time_sec"] for r in run_records) / run_total if run_total > 0 else 0.0)
        run_direct_means.append(sum(r["direct_time_sec"] for r in run_records) / run_total if run_total > 0 else 0.0)
        records = run_records

    # Compute summary metrics
    total = len(records)
    agent_acc = sum(1 for r in records if r["agent_correct"]) / total if total > 0 else 0.0
    direct_acc = sum(1 for r in records if r["direct_correct"]) / total if total > 0 else 0.0
    avg_steps = sum(r["agent_steps"] for r in records) / total if total > 0 else 0.0
    avg_tools = sum(r["agent_tool_calls"] for r in records) / total if total > 0 else 0.0

    agent_latency_stats = compute_latency_stats(run_agent_means)
    direct_latency_stats = compute_latency_stats(run_direct_means)

    category_stats = {}
    for r in records:
        cat = r["category"]
        category_stats.setdefault(cat, {"total": 0, "agent_correct": 0, "direct_correct": 0})
        category_stats[cat]["total"] += 1
        if r["agent_correct"]:
            category_stats[cat]["agent_correct"] += 1
        if r["direct_correct"]:
            category_stats[cat]["direct_correct"] += 1

    summary = {
        "runs": runs,
        "total_questions": total,
        "agent_accuracy": round(agent_acc, 4),
        "direct_accuracy": round(direct_acc, 4),
        "accuracy_delta": round(agent_acc - direct_acc, 4),
        "avg_steps_per_question": round(avg_steps, 2),
        "avg_tool_calls_per_question": round(avg_tools, 2),
        "avg_agent_time_sec": round(agent_latency_stats["mean_sec"], 2),
        "avg_direct_time_sec": round(direct_latency_stats["mean_sec"], 2),
        "agent_latency_stats": agent_latency_stats,
        "direct_latency_stats": direct_latency_stats,
        "per_run_agent_mean_sec": [round(t, 4) for t in run_agent_means],
        "per_run_direct_mean_sec": [round(t, 4) for t in run_direct_means],
        "category_performance": category_stats,
    }

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    # Print summary table
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Runs Executed:                {runs}")
    print(f"Total Questions Evaluated:    {total}")
    print(f"ReAct Agent Accuracy:         {agent_acc * 100:.2f}%")
    print(f"Direct LLM Accuracy:          {direct_acc * 100:.2f}%")
    print(f"Accuracy Delta:               {(agent_acc - direct_acc) * 100:+.2f}%")
    print(f"Average Steps / Question:     {avg_steps:.2f}")
    print(f"Average Tool Calls / Question:{avg_tools:.2f}")
    print(
        f"Agent Time (mean ± std):      {agent_latency_stats['mean_sec']:.4f}s ± {agent_latency_stats['std_sec']:.4f}s "
        f"(95% CI: [{agent_latency_stats['ci95_low_sec']:.4f}, {agent_latency_stats['ci95_high_sec']:.4f}])"
    )
    print(
        f"Direct Time (mean ± std):     {direct_latency_stats['mean_sec']:.4f}s ± {direct_latency_stats['std_sec']:.4f}s "
        f"(95% CI: [{direct_latency_stats['ci95_low_sec']:.4f}, {direct_latency_stats['ci95_high_sec']:.4f}])"
    )
    print("-" * 60)
    print("Performance by Category:")
    for cat, stats in category_stats.items():
        ag_pct = (stats["agent_correct"] / stats["total"]) * 100
        dir_pct = (stats["direct_correct"] / stats["total"]) * 100
        print(f"  - {cat:<28} Agent: {ag_pct:5.1f}% | Direct: {dir_pct:5.1f}%")
    print("=" * 60)

    return summary

