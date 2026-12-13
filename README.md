# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request (role + location) into a market brief built from real Adzuna job postings. Full design: [DESIGN.md](DESIGN.md).

> Work in progress: built milestone by milestone (DESIGN.md section 15). This README is completed in M11.

## Setup

Requires Python 3.10+ (DESIGN.md says 3.11+, but nothing in the code needs 3.11).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then fill in your keys
```

The default LLM is Google Gemini (`LLM_MODEL=google_genai:gemini-3.5-flash-lite`, key in `GOOGLE_API_KEY`). Any LangChain provider works via `LLM_MODEL=provider:model` once its package is installed and its key is set. On a free tier, raise `LLM_MIN_INTERVAL_SECONDS` (e.g. `6`) if you hit per-minute limits.

## Run

```bash
python run.py
```

Missing or invalid keys stop the program at startup with a one-line message.

## Tests

```bash
pytest
```
