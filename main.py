import argparse
from pathlib import Path
from src.agent import ReActAgent
from src.evaluate import run_benchmark
from src.model import LLMClient
from src.tools import ToolRegistry
from src.tools.calculator import CalculatorTool
from src.tools.wikipedia_search import WikipediaSearchTool


def build_agent(args) -> ReActAgent:
    llm = LLMClient(
        model_id=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(WikipediaSearchTool())
    return ReActAgent(
        llm=llm,
        tool_registry=registry,
        max_steps=args.max_steps,
        enable_self_reflection=args.self_reflection,
    )


def main():
    parser = argparse.ArgumentParser(description="ReAct Agent from First Principles")
    subparsers = parser.add_subparsers(dest="command")

    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("question", type=str)

    bench_parser = subparsers.add_parser("benchmark", help="Run evaluation benchmark")
    bench_parser.add_argument("--questions", type=str, default="data/questions.json")
    bench_parser.add_argument("--output", type=str, default="results")

    for sub in [ask_parser, bench_parser]:
        sub.add_argument("--model", default=None, help="LLM model identifier")
        sub.add_argument("--max-steps", type=int, default=8)
        sub.add_argument("--temperature", type=float, default=0.0)
        sub.add_argument("--max-tokens", type=int, default=1024)
        sub.add_argument("--self-reflection", action="store_true")

    args = parser.parse_args()

    if args.command == "ask":
        agent = build_agent(args)
        result = agent.run(args.question)
        print(f"\nFinal Answer: {result['answer']}")
        print(f"Steps: {result['steps']} | Tool Calls: {result['tool_calls']}")

    elif args.command == "benchmark":
        agent = build_agent(args)
        direct_llm = LLMClient(model_id=args.model, temperature=args.temperature)
        run_benchmark(agent, direct_llm, Path(args.questions), Path(args.output))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()

