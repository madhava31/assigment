# Usage Guide

This project can be run with one simple command:

```powershell
python run.py
```

## What It Asks

After running the command, the program asks for two things.

First, it asks for your OpenAI API key:

```text
Enter OpenAI API key:
```

Paste your API key and press `Enter`.

Then it asks for the passage:

```text
Paste/type the passage below.
When finished, press Enter on an empty line.
```

Paste or type your book passage. After the passage, press `Enter` on an empty line to submit it.

## Example Input

```text
She ran through the garden with the letter pressed against her heart, laughing as the morning light spilled over the flowers. After years of waiting, the answer had finally arrived, and every color in the world seemed brighter. For the first time in months, she believed happiness could stay.
```

## Example Output

```json
{
  "word_count": 49,
  "emotion": "joy",
  "possible_books": [
    {
      "title": "The Alchemist",
      "author": "Paulo Coelho",
      "similarity": 0.1333,
      "description": "A philosophical novel about dreams, destiny, omens, and a journey toward personal purpose."
    }
  ],
  "summary": [
    "A woman receives long-awaited news that fills her with happiness.",
    "The passage creates a bright, joyful mood through images of light, flowers, and renewed belief."
  ]
}
```

## Code Used For Single-Command Run

The interactive runner is in `run.py`:

```python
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
```

## Notes

- The API key is entered at runtime and is not stored by `run.py`.
- The passage is entered after the API key.
- The final output is printed as JSON.
- If the API call fails, the analyzer still returns a fallback result.
