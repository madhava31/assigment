"""
Interactive runner for the Passage Analyzer.

Run with:
    python run.py

The script asks for an API key, asks for the passage, then runs the full
analyzer and prints JSON output.
"""

import getpass
import json
from argparse import Namespace

from scripts.passage_analyzer import build_result


def read_passage() -> str:
    """Ask the user to paste the passage."""
    print("\nPaste/type the passage below.")
    print("When finished, press Enter on an empty line.\n")

    lines = []
    while True:
        line = input()
        if not line:
            break
        lines.append(line)

    return "\n".join(lines).strip()


def main() -> None:
    api_key = getpass.getpass("Enter OpenAI API key: ").strip()
    if not api_key:
        raise SystemExit("API key is required.")

    passage = read_passage()
    if not passage:
        raise SystemExit("No passage provided.")

    args = Namespace(
        no_llm=False,
        api_key=api_key,
        base_url=None,
        model="gpt-oss-20b",
    )

    result = build_result(passage, args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
