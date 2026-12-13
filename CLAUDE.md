# Talent Market Scout Agent

Read `DESIGN.md` fully before doing anything. It is the single source of truth for architecture, scope, decisions and edge cases.

## Rules
- Build only what `DESIGN.md` describes. Do not add anything listed in its section 1.5 (no UI, no deployment, no `Send`, no `Store`, no extra data sources). If something seems missing or unclear, ask first.
- Work one milestone at a time (`DESIGN.md` section 15). After each milestone: run the tests, summarize what you built in a few lines, make a git commit with a meaningful message, then stop and wait for review.
- Code must be simple and explainable by a student in an interview: small functions, type hints, short comments explaining why at key design points.
- Counts, salaries, skill counts and confidence levels are computed in code. The LLM never produces them.
- Routing decisions are conditional edges in the graph, not hidden loops.
- Never commit secrets. Keep `.env` out of git.
- Verify Adzuna API facts against a real response (milestone M1) before relying on them.
- If an installed library API differs from the document, adapt the code, keep the design, and tell me.

## Commands
- Install: `pip install -e ".[dev]"` (inside `.venv`)
- Run: `python run.py`
- Test: `pytest` (network is blocked in tests; fixtures and mocks only)
- Adzuna fixtures: `python scripts/fetch_fixtures.py` (skips fixtures that exist; live calls only for missing ones)
