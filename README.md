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
python run.py "Data Analyst, Bangalore"   # clear: no questions
python run.py "Engineer, Texas"           # ambiguous: the agent asks, you answer, it resumes
```

If the request is unclear, the agent pauses and asks 1 to 3 questions (at most 2 rounds); vague answers are replaced by defaults, which are listed as assumptions. Before any job search, it pauses once more to show the search plan (titles, location, date window): press Enter to approve it, or type `e` to change the titles, the location (`-` for the whole country) or the date window (`0` for no limit). Your edits are applied exactly as typed and listed in the run notes. Missing or invalid keys stop the program at startup with a one-line message. Each run prints `LLM calls used: N` and `Adzuna calls used: N`.

Adzuna calls are budgeted: successful responses are cached in `.cache/adzuna/` (a repeated search costs nothing), and a run never makes more than `MAX_ADZUNA_CALLS_PER_RUN` live calls (default 12; set it lower for a trial key, e.g. `MAX_ADZUNA_CALLS_PER_RUN=3 python run.py ...`). When the cap is hit, the agent stops searching and continues with what it has.

The brief is printed and saved as `outputs/<thread_id>/brief.json` and `brief.md`. The LLM only writes wording; every number (counts, salary band, skill counts, confidence) is computed in code, and the Markdown is rendered from the JSON by code, so the two always agree. Before a brief is saved, a validator checks it: every statistic in the text must appear in the computed data, the summary must be 2 to 3 sentences, the outlook reason must be one sentence, the recommended title must be one actually seen. A failed brief is rewritten with the errors (at most 3 attempts); if problems remain, the brief still ships with each one listed under run-notes warnings.

## Tests

```bash
pytest
```

Tests never touch the network (it is blocked in `tests/conftest.py`): Adzuna is replayed from `fixtures/`, and the LLM is a fake.

The run matrix makes **live** calls: 11 varied requests with scripted answers (clear, ambiguous role and location, non-US city, typos, one-word role, niche role, generic role, unsupported country, remote-only, non-English), printed as a pass/fail table and saved to [docs/run_matrix_results.md](docs/run_matrix_results.md):

```bash
python scripts/run_matrix.py          # all cases
python scripts/run_matrix.py 2 9      # only cases 2 and 9
```

Last run: 11 of 11 passed, 117 LLM calls, 19 live Adzuna calls (the rest from cache), 16 to 107 seconds per case.

## LLM notes

- **Temperature with Gemini 3+.** The code calls `init_chat_model(LLM_MODEL, temperature=0)` so that providers which honour temperature stay deterministic. Gemini 3+ models use fixed sampling and ignore it; `langchain-google-genai` then emits a `UserWarning` ("...the sampling parameter(s) temperature will be ignored") on every call. `llm.py` suppresses exactly that warning and nothing else.
- **One retry layer.** The provider's built-in retries are switched off and `llm.py` retries rate limits, server and network errors itself (4 attempts, exponential backoff), so quota use is predictable. A persistent rate limit ends the run with "LLM quota exhausted; try later or switch LLM_MODEL".
- **Fallback model (optional).** Set `LLM_FALLBACK_MODEL` (e.g. another Gemini model, or a different provider with its key) and it answers any request the main model cannot: a structured answer that still does not fit the schema after one retry (the error is sent back to the model on that retry), or a provider that keeps failing. After a setup error (bad key, unknown model) the main model is skipped for the rest of the run. The run notes say how many requests the fallback answered.
- **Checkpointer types.** Recent LangGraph versions only restore allow-listed types from a checkpoint; `graph.make_checkpointer()` registers every model in `models.py`, so resuming a paused run keeps working.

## Known limitations (found so far)

- **Skills are badly under-counted.** Adzuna returns only the first 500 characters of each description, and those are mostly company boilerplate. In 62 real "Data Analyst, Bangalore" postings, SQL appears in the snippet text of only 6, Python in 3, Power BI in 2 and Excel in none; the LLM's extraction matches the text. Skill shares are therefore lower bounds, and skills confidence is never above Medium.
- **Real salaries are rare.** Only about 5 to 8% of Indian postings state a salary, and most US salaries are Adzuna estimates, which are excluded.

## Differences from DESIGN.md

- Python 3.10+ instead of 3.11+.
- `route_after_intake` has a third outcome, `finalize_no_data`, for a request that still cannot be searched after the clarification rounds (no role, or a country Adzuna does not cover; edge case 6). The design asks for a clean stop but its graph had no edge for it.
- Broaden level 2 widens a city or region search straight to the whole country (DESIGN.md says one step, city to its state). Adzuna results carry no reliable "state of this city", so the step is country-wide; the run notes say "widened location from X to all of Y". If the search is already country-wide, level 2 removes the date limit instead.
- `MarketStats` has two extra fields the design's rules need but its model lacked: `share_older_30d` (outlook signal, section 7.5) and `n_undated` (postings without a date are "counted", section 7.2).
- An unsupported country is replaced only by a place the user names in an answer. In testing, the model answered "idk" for "Data Analyst, Lagos" by searching London; code now reverts such a swap, so the run ends with an insufficient-data brief (edge case 6).
- A skills insight is required only when skills were found; nursing snippets, for example, often name none.
- Extra A: `build_graph(review_plan=True)` adds the plan pause; the CLI and run matrix turn it on, and tests of other parts leave it off. Approval is sent as the string `"approved"`: in LangGraph 1.2, `Command(resume=None)` counts as no answer and an empty dict as a map of interrupt ids. The approval and any edits are recorded alongside the clarifying questions in the run notes.
- Extra B also covers provider failures, not only malformed output (edge case 23 asks for the fallback there too).
- `Brief` has one extra field, `skill_counts` (top skills with posting counts and shares), and the Markdown shows it as a table. It lets a reader check every skill figure in the text ("SQL in 4 of 50 postings"); agreed during M8.
- The relevance filter always keeps titles that are plainly the requested role ("Data Analyst", "Sr. Data Analyst", "Data Analyst II"), whatever the LLM answers; the LLM decides only the grey zone. In testing, Gemini occasionally left such titles out when listing numbers. Relevance is always judged against the user's role, never against titles added by broadening.
