import argparse
from pathlib import Path
from config import DEFAULT_MODEL, MAX_STEPS, QUESTIONS_PATH, RESULTS_DIR
from llm import LocalLLM
from react_agent import ReActAgent, build_default_tool_registry
from evaluate import run_benchmark


def main():
    parser = argparse.ArgumentParser(description="ReAct Agent Built from First Principles (Lab 1)")
    subparsers = parser.add_subparsers(dest="command")

    # Command 'ask'
    ask_parser = subparsers.add_parser("ask", help="Ask a single question to the ReAct agent")
    ask_parser.add_argument("question", type=str, help="Question to solve")
    ask_parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Hugging Face model ID")
    ask_parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Maximum ReAct steps allowed")
    ask_parser.add_argument(
        "--self-reflection", action="store_true", help="Enable verification self-reflection step"
    )

    # Command 'benchmark'
    bench_parser = subparsers.add_parser("benchmark", help="Run the 30-question evaluation benchmark")
    bench_parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Hugging Face model ID")
    bench_parser.add_argument(
        "--questions", type=str, default=str(QUESTIONS_PATH), help="Path to questions.json"
    )
    bench_parser.add_argument(
        "--output", type=str, default=str(RESULTS_DIR), help="Path to results directory"
    )
    bench_parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Maximum ReAct steps allowed")
    bench_parser.add_argument(
        "--self-reflection", action="store_true", help="Enable verification self-reflection step"
    )
    bench_parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of questions to evaluate (for quick test)"
    )
    bench_parser.add_argument(
        "--runs", type=int, default=1, help="Number of benchmark runs for latency statistics (mean, std, 95% CI)"
    )

    args = parser.parse_args()

    if args.command == "ask":
        llm = LocalLLM(model_name=args.model)
        agent = ReActAgent(
            llm=llm,
            tool_registry=build_default_tool_registry(),
            max_steps=args.max_steps,
            enable_self_reflection=args.self_reflection,
        )
        print(f"\nEvaluating Question: {args.question}")
        result = agent.run(args.question)
        print("\n" + "=" * 50)
        print(f"Final Answer:    {result['answer']}")
        print(f"Total Steps:     {result['steps']}")
        print(f"Tool Calls:      {result['tool_calls']}")
        print(f"Tool Breakdown:  {result.get('tool_breakdown', {})}")
        print(f"Elapsed Time:    {result['elapsed_seconds']}s")
        print("=" * 50)

    elif args.command == "benchmark":
        llm = LocalLLM(model_name=args.model)
        agent = ReActAgent(
            llm=llm,
            tool_registry=build_default_tool_registry(),
            max_steps=args.max_steps,
            enable_self_reflection=args.self_reflection,
        )
        run_benchmark(
            agent=agent,
            direct_llm=llm,
            questions_path=Path(args.questions),
            output_dir=Path(args.output),
            limit=args.limit,
            runs=args.runs,
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()

