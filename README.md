# Talent Market Scout Agent

A human-in-the-loop agent, built with LangGraph and LangChain, that turns a hiring request such as "Data Analyst, Bangalore" into a short market brief from real Adzuna job postings. The brief covers how many jobs are open, what they pay, which skills employers ask for, and how hard the role will be to fill.

If the request is unclear ("Engineer, Texas"), the agent pauses and asks 1 to 3 questions, then resumes on the same thread. It also pauses to let you approve or edit the search plan before it fetches anything. Run it from the terminal or in a small web UI. The brief is saved as JSON and Markdown. Every number in it is computed in code from the postings, and a validator rejects any number in the text that is not in that data.

**Live demo:** [https://talent-market-scout-fjlyhstalz3b7nmd9qvhgv.streamlit.app/](https://talent-market-scout-fjlyhstalz3b7nmd9qvhgv.streamlit.app/) (open to anyone with the link, no sign-in; it runs on free-tier API quotas, so it can be briefly unavailable when they run out) · Samples: [clear request](samples/clear_data_analyst_bangalore/brief.md) · [ambiguous request](samples/ambiguous_engineer_texas/brief.md) · Full design: [DESIGN.md](DESIGN.md) · Write-up: [docs/writeup.md](docs/writeup.md)

## Architecture

```
START -> intake --(clear?)--> ask_user [pause] -> back to intake (at most 2 rounds)
            |               \-> finalize_no_data   (nothing searchable, e.g. unsupported country)
            v
       plan_search -> approve_plan [pause: approve or edit the plan]
            v
       agent_fetch <-> execute_tools      the model calls the search_jobs @tool; code runs it
            v
       dedupe -> filter_relevance --(enough postings?)--> broaden_search -> agent_fetch (at most 2 times)
                                   \-> finalize_no_data   (zero relevant after broadening)
            v
       compute_stats --(Send: one branch per batch of 25)--> analyze_batch x N  (in parallel)
            v
       merge_skills -> synthesize_brief -> validate_brief --(errors?)--> synthesize_brief (max 3 attempts)
                                                                    v
                                                                finalize -> END
```

- **State** ([state.py](src/talent_scout/state.py)) is a `TypedDict` with a comment on every field. Lists that grow across steps (`clarifications`, `jobs_raw`, `broaden_log`, `errors`) use an append reducer, and so do the results of the parallel skill batches (`skill_findings` appends; `batches_failed` and `skills_analysed` add up). Everything else is replaced by the node that owns it.
- **Every routing decision is a conditional edge** in [routing.py](src/talent_scout/routing.py): clarify or skip, keep calling tools or stop, enough postings or broaden, and accept the brief or retry. They are pure functions with unit tests.
- **Parallel batches with `Send`** ([analyze.py](src/talent_scout/nodes/analyze.py)): `fan_out_batches` returns one `Send` per batch of 25, LangGraph runs the `analyze_batch` branches in parallel, and `merge_skills` runs once after all of them. A failed batch is retried once in its branch, then skipped and noted.
- **The pauses** use `interrupt()` in their own small nodes ([clarify.py](src/talent_scout/nodes/clarify.py), [approve.py](src/talent_scout/nodes/approve.py)). They resume with `Command(resume=...)` on a `MemorySaver` checkpointer, using the same `thread_id`.
- **Tool calling:** Adzuna is a LangChain `@tool` bound to the model, and the model decides which titles and pages to search. A custom `execute_tools` node stores the postings in state and gives the model only a one-line summary per call.
- **What the LLM does:** it reads the request, plans the titles, judges title relevance, extracts skills in batches of 25, and writes the brief's sentences. All of these use Pydantic structured output.
- **What code does:** dedupe, salary normalisation and percentiles, skill counting, confidence levels, the salary band, the hiring outlook label, the number check and the Markdown rendering. See DESIGN.md section 7 for the rules and thresholds.
- **The brief** (JSON and Markdown): a 2 to 3 sentence summary; 3 to 8 insights, each with a confidence tag, the number of postings behind it and links to example postings; recommendations (job title, salary band as the middle 50% of disclosed pay, top skills); one hiring outlook with a one-line reason and the signals that decided it; run notes (questions and answers, plan approval, postings analysed, assumptions, broadening steps, warnings).
- **Hiring outlook, decided by code** ([stats.py](src/talent_scout/stats.py), DESIGN.md 7.5): **Hard to fill** if at least 2 of: many roles open longer than 30 days, 3 or more skills each in over 40% of postings, 1,000 or more matching ads on Adzuna. **Favourable** if there is no demand signal at all (fewer than 50 postings, few employers, no fresh or long-open surge) and at most 1 skill in over 40% of postings. **Competitive** otherwise. The LLM only writes the one-line reason.

| Confidence | General insight | Salary insight | Skills insight |
|---|---|---|---|
| High | 50 or more relevant postings | 30 or more disclosed salaries | never (descriptions are truncated) |
| Medium | 15 to 49 | 10 to 29 | 15 or more postings analysed |
| Low | under 15 | under 10 | under 15 |

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/lavkesh1709/talent-market-scout.git && cd talent-market-scout
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"          # add ,ui for the optional web UI: pip install -e ".[dev,ui]"
cp .env.example .env   # then fill in the keys below
```

| Setting in `.env` | Meaning |
|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free key from developer.adzuna.com |
| `LLM_MODEL` | `provider:model`, default `google_genai:gemini-3.5-flash-lite` |
| `GOOGLE_API_KEY` | Key for the provider in `LLM_MODEL` (or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, with that provider's LangChain package installed) |
| `LLM_FALLBACK_MODEL` | Optional second model, used when the main one fails |
| `LLM_MIN_INTERVAL_SECONDS` | Gap between LLM calls; raise it (e.g. `6`) on a free tier with per-minute limits |
| `ADZUNA_CACHE` | `1` (default) caches Adzuna responses in `.cache/adzuna/` |
| `MAX_ADZUNA_CALLS_PER_RUN` | Live Adzuna calls allowed per run (default 12) |
| `APP_PASSWORD` | Web UI only, optional: set it to add a password screen and a limit of 3 runs per visit |

A missing or invalid setting stops the program at startup with a one-line message.

## Run

```bash
python run.py "Data Analyst, Bangalore"   # clear: no questions, straight to the plan
python run.py "Engineer, Texas"           # ambiguous: the agent asks, you answer, it resumes
```

1. **Clarifying questions** (only if needed): 1 to 3 questions, at most 2 rounds. If an answer is vague ("any", "idk", empty), the agent applies a default and lists it as an assumption.
2. **Plan review:** the agent shows the titles, location and date window. Press Enter to approve, or type `e` to change the titles, the location (`-` for the whole country) or the date window (`0` for no limit).
3. **The brief** is printed and saved as `outputs/<thread_id>/brief.json` and `brief.md`, with `LLM calls used` and `Adzuna calls used`.

A typical run takes 20 to 110 seconds and makes 7 to 20 LLM calls.

### Web UI (optional)

```bash
pip install -e ".[ui]"
streamlit run app.py --server.address localhost   # reachable from this computer only
```

[app.py](app.py) is a second front end over the same graph: a request box, the clarifying questions as a form, the search plan as editable fields (approve as is, or change the titles, location or date window), then the brief with JSON and Markdown downloads and the agent's log. Each click resumes the paused graph on the same `thread_id`, exactly like the CLI. `--server.address localhost` keeps a local run off your network, so nobody on the same Wi-Fi can spend your API quota.

### Deploying the web UI (Streamlit Community Cloud)

The app is deployed from this public repo on [Streamlit Community Cloud](https://share.streamlit.io) (free) at [https://talent-market-scout-fjlyhstalz3b7nmd9qvhgv.streamlit.app/](https://talent-market-scout-fjlyhstalz3b7nmd9qvhgv.streamlit.app/). Vercel and similar serverless hosts do not fit: a run lasts 1 to 3 minutes and pauses for the user, so it needs a long-lived server that keeps the paused graph in memory.

1. Sign in at share.streamlit.io with GitHub and click **Create app** -> deploy from GitHub.
2. Repository `lavkesh1709/talent-market-scout`, branch `main`, main file `app.py`.
3. **Advanced settings**: Python 3.12, and paste the secrets (TOML), never committed:
   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GOOGLE_API_KEY = "..."
   LLM_MODEL = "google_genai:gemini-3.5-flash-lite"
   LLM_FALLBACK_MODEL = "google_genai:gemini-3.1-flash-lite"
   # APP_PASSWORD = "choose-a-password"   # optional: password screen and 3 runs per visit
   ```
4. Deploy. Community Cloud installs from [requirements.txt](requirements.txt) (`.[ui]`: this package plus Streamlit).

The live demo runs without a password, so reviewers can open it directly. Only one run is in progress at a time (the LLM gateway and Adzuna client are shared by the server process), and repeated searches are served from the Adzuna cache. Anyone with the link can still start runs and spend the free-tier quotas; setting `APP_PASSWORD` in the Secrets adds a password screen and a limit of 3 runs per visit. Limits: Community Cloud apps sleep when unused (the first visit wakes them in under a minute), and the Adzuna cache and saved briefs are lost when the app restarts.

## Tests

```bash
pytest                                # 371 tests, no network: Adzuna is replayed from fixtures/, the LLM is a fake
                                      # (the 14 web-UI tests are skipped if streamlit is not installed)
python scripts/run_matrix.py          # LIVE: 18 varied requests with scripted answers -> docs/run_matrix_results.md
python scripts/make_samples.py        # LIVE: regenerates samples/ (add 1 or 2 to redo one sample)
```

The last run matrix (2026-12-14) passed 18 of 18, using 260 LLM calls and 45 live Adzuna calls. It covered a clear request, an ambiguous role, an ambiguous location, a non-US city, typos, a one-word role, a niche role, a generic role, an unsupported country, a remote-only role, a non-English request, a currency mismatch, a seniority level, a work mode, an hourly-paid role, vague answers to the questions, a role with no postings at all, and a small town. Each case took 15 to 146 seconds. Every ok brief had exactly one outlook; the two no-data briefs had none.

## Edge cases

DESIGN.md section 11 lists 24 cases; each has a test or a run-matrix case. The main ones:

- **More than 200 postings:** analysed in batches of 25 (always batched). Above 400, a fixed-seed sample is taken and noted.
- **Niche roles or small locations:** the search broadens at most twice. Level 1 uses looser titles and a doubled date window; level 2 widens a city or region to the whole country (or, if the search is already country-wide, removes the date limit). After that the agent continues with what it has, marks everything Low confidence and says so. With zero relevant postings it returns an `insufficient_data` brief.
- **Vague requests or answers:** the agent asks again, at most 2 rounds, then applies defaults and records them. It never replaces an unsupported country with one the user did not name.
- **Years of experience in the request** ("Data Analyst, Bangalore, 1 year experience"): intake sets the seniority (up to 2 years junior, 3 to 5 mid-level, 6 or more senior).
- **Salary data:** a range counts as its midpoint, and all figures are annual. Adzuna has no salary-period field, yet about 1.4% of real salaries in our data are clearly hourly, daily or monthly (for example GBP 14, GBP 350, INR 5,000). Anything below a per-currency floor that no full-time annual salary could fall under (e.g. 8,000 GBP, 100,000 INR) is left out and counted, never converted by guesswork. This runs before outlier removal, so a role paid mostly by the hour cannot report "13 GBP a year". Outliers (below 0.2× or above 5× the median) are dropped, Adzuna's predicted salaries are excluded and counted, and "no salary disclosed" is stated plainly.
- **API problems:** 429s, timeouts and 5xx errors are retried with backoff. Errors reach the model as text. A dead or exhausted API ends with an `insufficient_data` brief that names the cause. On the LLM side, malformed output is retried once, then the fallback model answers; if both models fail, the run stops with a one-line reason (for example a used-up daily quota or an overloaded model), never a stack trace.

## Known limitations

- **Descriptions are truncated, so skills are under-counted.** Adzuna returns only the first 500 characters of each description, mostly company boilerplate. In 62 real "Data Analyst, Bangalore" postings, SQL appears in the snippet text of only 6. Skill shares are lower bounds, and skills confidence is never High.
- **Non-annual salaries are dropped, not converted.** A genuinely low annual salary, such as a part-time role, below the floor is also left out. The brief says how many figures were left out.
- **Predicted salaries are excluded, so pay coverage is often low.** About 5 to 10% of Indian postings state a salary. Most US salaries are Adzuna estimates, which we exclude.
- **The hiring outlook uses demand data only.** Postings show how many employers are hiring, not how many candidates exist, and there is no pay benchmark to tell whether pay is competitive or premium. Code decides the label with a fixed rule (DESIGN.md 7.5) from demand volume, Adzuna's total matching ads, recency, employer spread, long-open share and skill strictness, and the brief lists the signals that decided it. The thresholds are judgement calls, not tuned on time-to-hire data. Searches cover the last 60 days by default, so that the share of postings open longer than 30 days (a time-to-hire signal) can be measured; in a 30-day search it would always be 0%. That share is counted only among postings from the last 60 days, so a broadened search (120 days or no limit) does not look "long time-to-hire" just because it reaches further back. Most large markets still come out "Competitive", which matches the definition (many employers chasing the same profile).
- **`MemorySaver` is in-memory.** A paused run is lost if the process exits.
- **There is a single job source.** Adzuna covers 19 countries; any other location ends with a clear message.
- **There is no currency conversion.** Salaries are in the search country's currency. If the user asks for another currency, the brief says it was not converted.
- **The relevance filter is LLM-based and can be wrong.** Titles that are plainly the role are always kept by code; the LLM judges the grey zone, such as whether a "BI Analyst" counts as a "Data Analyst".
- **Results vary between runs.** The plan's title variants and the relevance verdicts come from the LLM, so the same request can give somewhat different postings. For example, "Software Engineer, Austin" found 93 relevant postings in one run and 119 in another. Every brief still traces back to its own postings.

## LLM notes

- **Temperature with Gemini 3+:** the code passes `temperature=0` so that other providers stay deterministic. Gemini 3+ ignores it and warns on every call, so [llm.py](src/talent_scout/llm.py) hides exactly that one warning.
- **One retry layer:** the providers' own retries are turned off, and `llm.py` retries rate limits, server errors and network errors (4 attempts, exponential backoff). A persistent rate limit ends with "LLM quota exhausted; try later or switch LLM_MODEL".
- **Fallback model:** a structured answer that fails validation is retried once, with the parsing error sent back to the model. If it fails again, `LLM_FALLBACK_MODEL` answers, and it also takes over when the provider gives up. After a setup error (bad key, unknown model) or a used-up daily quota, the main model is skipped for the rest of the run.
- **Free-tier daily quota:** Gemini's free tier has a daily request limit **per model**, and the limits differ a lot. Measured on our key: `gemini-3.5-flash-lite` 500 a day, `gemini-3.5-flash` only 20 a day (about two runs). A run uses about 7 to 20 requests. A daily-limit 429 is not retried (it resets in hours, and the message says roughly when), and the fallback model takes over for the rest of the run. Recommended: `LLM_FALLBACK_MODEL=google_genai:gemini-3.1-flash-lite` (same key, its own quota). Verified live with the main model out of quota: the brief passed on the first attempt. Per-minute 429s are still retried with backoff. Gemini also answers **503 "high demand"** for minutes at a time (seen live on `gemini-3.5-flash`); after 4 attempts the run stops with a message naming the overload, so choose a fallback that is a different model from the main one.

## Differences from DESIGN.md

- Python 3.10+ instead of 3.11+.
- `route_after_intake` has a third outcome, `finalize_no_data`, for requests that still cannot be searched after the clarification rounds: no role, or a country Adzuna does not cover (edge case 6).
- Broaden level 2 widens a city or region straight to the whole country. Adzuna results carry no reliable state for a city. Run notes and the summary say the search was widened.
- `MarketStats` has extra fields the rules need: `share_older_30d`, `n_employers` and `market_total` (outlook signals) and `n_undated`. State has `market_total` (Adzuna's total matching ads).
- The outlook label is decided by code, not by the LLM (DESIGN.md 7.5, changed after M12); the LLM writes only the reason.
- An unsupported country is replaced only by a place the user names. In testing, the model answered "idk" for "Data Analyst, Lagos" by searching London, so code now reverts such a swap.
- A skills insight is required only when some skills were found; nursing snippets, for example, often name none.
- "Skills to ask for" lists at most the 5 most frequent skills seen in 2 or more postings; the full table stays in the brief.
- `Brief.evidence` lists the postings cited by insights (title, employer, Adzuna link), and the Markdown shows up to 3 example links under each insight, so every figure can be checked against real ads.
- A requested work mode (remote, hybrid, on-site) is recorded but cannot be applied, because Adzuna has no work-mode filter; the run notes say so.
- Brief wording rules added after reviewing sample output: the outlook labels are defined for the model (the assignment's definitions, so the reason uses the client's terms), each insight must name its figure and not repeat another, and the 25th to 75th percentile is always called "the middle 50%". Code adds thousands separators to plain numbers.
- `Brief.skill_counts` (with a skills table in the Markdown) was added so every skill figure in the text can be checked.
- Relevance always keeps titles that are plainly the requested role, whatever the LLM answers, and is judged against the user's role only, never against titles added by broadening.
- Extra A is switched on by `build_graph(review_plan=True)`, as the CLI does. Approval is sent as the string `"approved"`: in LangGraph 1.2, `Command(resume=None)` counts as no answer.
- Extra B also falls back on provider failures, not only on malformed output (edge case 23).
- Extra C, a Streamlit web UI, was agreed after M11 (DESIGN.md 1.4); it reuses the graph unchanged and is an optional install. It was later deployed on Streamlit Community Cloud, open without a password.
- The test network guard allows loopback connections only, because asyncio on Windows (used by Streamlit's test harness) opens an internal socket pair over 127.0.0.1. Every outside connection is still refused.
- Not built: long-term memory with `Store` (the stretch goal). Parallel analysis with `Send` (D12) and the deployment were added after M12.
