# Talent Market Scout Agent: write-up

## Architecture

The agent is one LangGraph `StateGraph` with 16 nodes, four routing decisions and one parallel fan-out (`Send`). Each decision is a conditional edge backed by a pure, unit-tested function:

1. Is the request clear?
2. Does the model want more tool calls?
3. Are there enough relevant postings?
4. Did the brief pass validation?

The state is a `TypedDict` with a comment on every field. Lists that grow over the run (postings, broadening steps, questions, errors) use an append reducer; everything else belongs to the one node that writes it.

The main design choice is a split between the LLM and code:
- **The LLM** understands language. It parses the request, proposes title variants, chooses its own Adzuna searches through a bound `@tool`, judges which titles are relevant, extracts skills in batches of 25 (run as parallel graph branches with `Send` and merged by reducers), and writes the brief's sentences.
- **Code** also reads a stated budget ("12 LPA") and places it among the disclosed salaries, which answers the client's "what should we pay?".
- **Code** produces every number: dedupe, salary normalisation (to annual, midpoint of ranges, outliers dropped, Adzuna's predicted salaries excluded), percentiles, skill counts once per posting with aliases merged, confidence levels and the salary band.

The brief is assembled by code from the LLM's draft plus the computed figures. A validator then checks every number in the text against the data the LLM was given and rejects any number that isn't there. A rejected draft is rewritten with the errors, at most three times. So every figure in a brief traces back to the postings, and each insight carries up to three example posting ids.

## Human-in-the-loop

The run can pause in two places, each in a tiny node that calls `interrupt()` and nothing else:

- **`ask_user`**, after intake, when the role or location is ambiguous. It asks 1 to 3 questions, then the graph returns to intake, which rereads the request together with all answers so far. After two rounds, code forces a decision: defaults are applied and recorded as assumptions.
- **`approve_plan`**, before any API call, where the user approves or edits the titles, location and date window. Code applies the edits exactly as typed.

Resuming uses `Command(resume=...)` on the same `thread_id` with a `MemorySaver` checkpointer. The CLI and the Streamlit UI (deployed, password-protected: https://talent-market-scout-fjlyhstalz3b7nmd9qvhgv.streamlit.app/) drive the same graph the same way: invoke, show the pause, resume. The questions, answers and plan approval all appear in the brief's run notes.

## Failure modes (honest)

- **Skills are under-counted.** Adzuna returns only 500 characters of each description, mostly company boilerplate: SQL appeared in the snippets of only 6 of 62 Bangalore data analyst postings. Skill shares are lower bounds and never get High confidence.
- **Salary coverage is thin.** About 5 to 10% of Indian postings state pay, and most US salaries are Adzuna estimates, which I exclude. Many salary insights are therefore Low confidence.
- **The hiring outlook is inferred from demand only.** Job postings say nothing about candidate supply or pay benchmarks. Code picks the label with a fixed rule (demand volume, Adzuna's total ads, recency, employer spread, long-open share, skill strictness), so it is consistent and explainable, but its thresholds are judgement calls. Searches cover 60 days so that roles open longer than 30 days can be counted. I first let the LLM pick the label; it called a busy market "Favourable", which is why code decides now.
- **Runs are not repeatable.** Title variants and relevance verdicts come from the LLM, so the same request can return somewhat different postings (93 vs 119 relevant for Software Engineer, Austin).
- **Relevance can be wrong at the margins.** Code always keeps titles that are plainly the role, but grey-zone titles such as "BI Analyst" for "Data Analyst" are the LLM's call.
- **The model does not always follow instructions.** In testing it answered "idk" for an unsupported country by quietly searching London, and it echoed numbers from JSON key names. Both were caught by a live run matrix (now 18 cases) and fixed with code rules rather than more prompt text.
- **A paused run lives in memory.** If the process exits during a pause, the run is lost.

## What's next

- **Fuller data:** fetch full descriptions or a second job source to fix skill counting.
- **Persistence:** a persistent checkpointer (SQLite) so pauses survive a restart, and a `Store` for user preferences such as currency.
- **Multi-user hosting:** the deployed demo runs one request at a time, because the LLM gateway and Adzuna client are shared by the process; per-session clients and a persistent checkpointer would let several people run it at once.
- **Better outlook:** calibrate the outlook thresholds against real time-to-fill data.
