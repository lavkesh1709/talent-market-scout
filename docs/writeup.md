# Talent Market Scout Agent: write-up

## Architecture

One LangGraph `StateGraph` with 16 nodes. Every decision is a conditional edge backed by a pure, unit-tested function:
- Is the request clear?
- Does the model want more searches? (6 per round at most)
- Are there 15 or more relevant postings? If not, broaden at most twice.
- Did the brief pass validation? At most 3 attempts.

Skill analysis fans out with `Send`: parallel branches, one per batch of 25 postings, merged by reducers. The state is a `TypedDict` with a comment on every field. Lists that grow during a run (answers, postings, broadening steps, errors, parallel results) use append reducers.

The central choice is **the LLM handles language, code handles numbers**:
- **The LLM** parses the request, proposes title variants, chooses its own Adzuna searches through a bound `@tool`, judges relevance from titles, extracts skills, and writes the brief's sentences.
- **Code** computes every figure:
  - dedupe;
  - salary cleaning: midpoints, Adzuna's predicted salaries excluded, values too low to be yearly left out rather than guessed;
  - median and middle 50%;
  - skill counts, once per posting, with variants merged;
  - confidence tags;
  - the hiring outlook label, from fixed signals that map to the brief's label definitions.

A validator rejects any number in the text that the computed data doesn't contain, and the draft is rewritten with the errors. The Markdown is rendered from the JSON by code, so every figure traces back to postings, and insights link to example postings.

## Human-in-the-loop

The run pauses in two small nodes whose first statement is `interrupt()`, so resuming repeats no side effects:
- **`ask_user`:** when the role or location is ambiguous, it asks 1–3 questions. The graph returns to intake, which re-reads the request together with all answers. After two rounds, defaults are applied and recorded as assumptions.
- **`approve_plan`:** before any API call, the user approves or edits the titles, location and date window. Code applies the edits exactly as typed.

A `MemorySaver` checkpointer stores the state, and `Command(resume=...)` on the same `thread_id` continues the run. The CLI and the deployed Streamlit app drive the graph the same way. Questions, answers and the plan decision appear in the brief's run notes.

## Failure modes (honest)

- **Skills are under-counted.** Adzuna returns ~500-character snippets: SQL appeared in only 6 of 62 Bangalore analyst snippets. Skill shares are lower bounds, capped at Medium confidence.
- **Pay data is thin.** Few Indian postings state pay, and most US figures are Adzuna estimates, which I exclude. Salary findings are often Low confidence.
- **The outlook is demand-only.** Postings say nothing about candidate supply or pay benchmarks, and the thresholds are judgement calls. I first let the LLM choose the label; it called a busy market "Favourable", so code decides now. Long-open roles are counted only within the last 60 days, so a broadened search doesn't look harder to fill just because it reaches further back.
- **Runs vary.** Title variants and relevance verdicts come from the LLM: one request returned 93 relevant postings on one run and 119 on another. Grey-zone titles ("BI Analyst" for "Data Analyst") are the LLM's call.
- **The model doesn't always obey prompts.** It once quietly searched London for an unsupported country. A live matrix of 18 requests caught such cases, and each was fixed with a code rule, not more prompt text.
- **Fragile infrastructure.** On Gemini's free tier, daily quotas and "high demand" errors can stop a run (with a clear message). A paused run lives in memory and is lost on restart.

## What's next

- Full descriptions or a second job source, to count skills properly.
- A persistent checkpointer and a `Store` for preferences such as currency.
- Outlook thresholds calibrated on real time-to-fill data.
- Per-session clients so several people can use the deployed app at once.
