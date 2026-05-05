# Passage Analyzer

Python script for the AI Engineer assignment. It analyzes an English book passage and outputs:

- deterministic local word count
- predominant emotion using the OpenAI chat completions API
- 2-3 possible source books, clearly labeled as guesses
- 2-3 sentence summary using the LLM

If the API call fails, the script automatically falls back to local heuristics.

## Architecture

The project follows this flow:

```text
Input passage
  -> load text from --text / --file / stdin
  -> count words locally using regex
  -> send passage and book catalog to the LLM
  -> receive JSON response from the LLM
  -> run local cue-based emotion check
  -> compare LLM emotion with cue emotion
  -> validate output format
  -> return final JSON
```

Main code components:

- `load_text()`: reads passage input from command line, file, or stdin.
- `count_words()`: counts words locally for deterministic results.
- `llm_analyze()`: sends the passage to the model and requests strict JSON.
- `BOOK_PROFILES`: stores book titles, authors, descriptions, and theme keywords.
- `cue_emotion_analysis()`: checks emotion using local emotional cues.
- `reconcile_llm_with_cues()`: compares LLM emotion with cue emotion and corrects weak/neutral answers.
- `validate_llm_output()`: ensures the final output follows the required schema.
- `fallback_analysis()`: returns a complete result if the API fails.

## Benefits

- Accurate word count because counting is done locally instead of by the LLM.
- Flexible input through `--text`, `--file`, or stdin.
- LLM-assisted emotion, book guessing, and summary generation.
- More reliable output because local cue analysis checks the LLM emotion.
- Graceful fallback if the API key, network, or model call fails.
- Better book guesses because the LLM receives a reference catalog.
- Clean JSON output that is easy to read, test, and submit.
- Easy to extend by adding more books, emotions, or improved rules.

## Setup

Install the dependency:

```bash
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
set OPENAI_API_KEY=your_token_here
```

PowerShell:

```powershell
$env:OPENAI_API_KEY="your_token_here"
```

Or create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_token_here
```

## Run

Interactive single-command mode:

```bash
python run.py
```

This asks for your API key, then asks you to paste/type the passage.

For a detailed walkthrough, see `USAGE.md`.

Use direct text:

```bash
python scripts/passage_analyzer.py --text "Paste your passage here"
```

Use a file:

```bash
python scripts/passage_analyzer.py --file passage.txt
```

Use stdin:

```bash
type passage.txt | python scripts/passage_analyzer.py
```

Force fallback mode:

```bash
python scripts/passage_analyzer.py --no-llm --text "Paste your passage here"
```

JSON output:

```bash
python scripts/passage_analyzer.py --json --file passage.txt
```

## Options

- `--model MODEL_ID`: hosted model ID. Default: `gpt-oss-20b`
- `--base-url URL`: optional OpenAI-compatible API base URL
- `--api-key TOKEN`: token passed directly instead of reading `OPENAI_API_KEY`
- `--no-llm`: skip the API call and use fallback analysis
- `--json`: print machine-readable JSON
