"""Terminal chat. Usage: python scripts/chat_cli.py   (type 'exit' to quit, add --trace to see agent steps)"""
import sys

import _bootstrap  # noqa: F401
from lky.factory import make_agent

DISCLAIMER = ("AI simulation grounded in Lee Kuan Yew's public speeches (1950-1996, National Archives of Singapore). "
              "Not his words unless quoted with a source.")


def main() -> None:
    agent = make_agent()
    show_trace = "--trace" in sys.argv
    print(DISCLAIMER, "\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        a = agent.ask(q)
        print(f"\nLKY (simulated): {a.text}\n")
        for i, s in enumerate(a.sources, 1):
            print(f"  [S{i}] {s['title']} ({s['year']}) {s['url']}")
        if show_trace:
            print("  trace:", *a.trace, sep="\n   ")
            print("  checks:", a.checks)
        print()


if __name__ == "__main__":
    main()
