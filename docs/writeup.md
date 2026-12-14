# Talent Market Scout Agent: write-up

## Architecture

The agent is a single LangGraph `StateGraph` with 16 nodes. I wanted every decision the agent makes to be visible in the graph, so each one is a conditional edge backed by a small function I could unit-test. There are four:
- Is the request clear enough to search?
- Does the model want to run more searches? (6 at most per round)
- Did we find at least 15 relevant postings? If not, broaden the search, at most twice.
- Did the brief pass validation? If not, rewrite it, at most three times.

Skill extraction fans out with `Send`, one parallel branch per batch of 25 postings, and reducers merge the results. The state is a `TypedDict` with a comment on every field. Anything that grows during a run (answers, postings, broadening steps, errors, branch results) uses an append reducer, so nothing gets overwritten by accident.

The most important decision was how to split the work between the LLM and plain code. I let the LLM do what it's good at:
- understanding the request;
- suggesting job-title variants;
- choosing its own Adzuna searches through a bound `@tool`;
- judging which titles fit;
- pulling skills out of descriptions;
- writing the sentences of the brief.

Every number comes from code:
- deduplication;
- salary cleaning (midpoints of ranges, Adzuna's estimated salaries removed, figures too small to be yearly left out rather than guessed);
- the median and middle 50%;
- skill counts, once per posting, with spelling variants merged;
- confidence tags;
- the hiring outlook label itself.

A validator then checks every number in the text against the computed data and sends the draft back if it finds one that doesn't exist there. The Markdown is rendered from the JSON by code, so the two can't disagree, and insights link to real postings a client can open.

## Human-in-the-loop

The agent can pause in two places, and each pause lives in its own tiny node that starts with `interrupt()`. Because LangGraph re-runs a node from the top when it resumes, keeping `interrupt()` first means nothing happens twice.

The first pause, `ask_user`, comes after intake when the role or location is ambiguous ("Engineer, Texas"). The agent asks one to three questions, then goes back to intake, which re-reads the original request together with every answer so far. If the answers are still vague after two rounds, it stops asking, uses sensible defaults and writes them down as assumptions.

The second pause, `approve_plan`, happens before any API call. The user can approve the search plan or change the titles, location or date window, and code applies those edits exactly as typed.

A `MemorySaver` checkpointer saves the state at each pause, and `Command(resume=...)` on the same `thread_id` picks up where it left off. The command-line version and the deployed Streamlit app work the same way. Every question, answer and plan decision ends up in the brief's run notes.

## Failure modes

- **Skills are under-counted.** Adzuna only returns about 500 characters of each description, much of it company boilerplate. SQL showed up in just 6 of 62 Bangalore analyst snippets. I treat skill shares as lower bounds and never rate them above Medium confidence.
- **Pay data is thin.** Few Indian postings state a salary, and most US figures are Adzuna's own estimates, which I exclude. Salary findings are often Low confidence as a result.
- **The outlook only sees demand.** Job postings say nothing about how many candidates exist or what the market pays, and my thresholds are judgement calls. At first I let the LLM pick the label, and it called a busy market "Favourable", so code decides now. I also count long-open roles only within the last 60 days, so a broadened search doesn't look harder to fill just because it reaches further back.
- **Runs aren't fully repeatable.** Title variants and relevance calls come from the LLM: the same request found 93 relevant postings in one run and 119 in another. Borderline titles like "BI Analyst" for "Data Analyst" are the model's call.
- **The model doesn't always follow the prompt.** Once, given an unsupported country and an "idk" answer, it quietly searched London instead. I ran 18 varied live requests to catch cases like this, and fixed each with a code rule rather than more prompt text.
- **The infrastructure is fragile.** On Gemini's free tier, daily quotas and "high demand" errors can stop a run (with a clear message, not a crash). A paused run also lives in memory, so a restart loses it.

## What's next

With more time, I would:
- add full job descriptions or a second job source, so skills are counted properly;
- add a persistent checkpointer, and a `Store` that remembers preferences like currency;
- tune the outlook thresholds against real time-to-fill data;
- give each user their own clients, so the deployed app can serve several people at once.
