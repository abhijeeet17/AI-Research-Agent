import argparse
import sys
from graph.graph import run_research, stream_research
from utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Agent AI Research Assistant")
    parser.add_argument("question", type=str, nargs="?", help="Research question to investigate")
    parser.add_argument("--stream", action="store_true", help="Stream intermediate node updates")
    parser.add_argument("--thread-id", type=str, default="cli-session", help="Conversation thread id for memory")
    parser.add_argument("--output", type=str, default=None, help="Path to save the final report as markdown")
    args = parser.parse_args()

    question = args.question
    if not question:
        question = input("Enter your research question: ").strip()

    if not question:
        print("No question provided, exiting.")
        sys.exit(1)

    if args.stream:
        for event in stream_research(question, thread_id=args.thread_id):
            for node_name, node_output in event.items():
                print(f"\n--- {node_name} ---")
                if isinstance(node_output, dict) and "final_report" in node_output:
                    print(node_output["final_report"])
                else:
                    print(node_output)
        return

    final_state = run_research(question, thread_id=args.thread_id)
    report = final_state.get("final_report", "No report was generated.")

    print("\n" + "=" * 80)
    print(report)
    print("=" * 80)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(report)
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
