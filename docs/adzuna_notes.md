# Adzuna API notes (verified in M1)

Verified on 2026-12-13 with **5 live calls** (budget: 6). The raw responses are in `fixtures/`, with the app id redacted. Everything after M1 uses these fixtures and mocks.

| Fixture | Request | Answered |
|---|---|---|
| `in_data_analyst_bangalore_p1.json` | in, page 1, "data analyst" / Bangalore, 50 per page, max_days_old=30 | fields, `count`, India salaries |
| `in_data_analyst_bangalore_p2.json` | the same, page 2 | pagination |
| `us_software_engineer_austin_rpp100.json` | us, page 1, asked for 100 per page | page-size maximum, US salaries |
| `gb_zero_results.json` | gb, a nonsense query | empty-result shape |
| `error_bad_country.json` | country `xx` | error format, country list |

## Request
- **URL:** `https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`. Country and page are path parts, and page starts at 1.
- **Auth:** query params `app_id` and `app_key`, required on every call.
- **Query params used:** `what`, `where`, `results_per_page`, `max_days_old`, plus the header `Accept: application/json`.
- **`results_per_page` maximum is 50.** Asking for 100 returned 50 without an error. The public docs don't state this.
- **`max_days_old` filters:** with 30, every posting was at most 29 days old. Without it, the oldest was 140 days.
- **Pages don't overlap:** page 1 and page 2 shared no ids.
- Other params mentioned in the docs (not used): `what_exclude`, `sort_by`, `salary_min`, `full_time`, `permanent`.

## Response
- **Top level:** `count` (total matches across all pages, e.g. 198), `mean` (Adzuna's average salary, which includes predicted salaries, so **we don't use it**), `results`, `__CLASS__`. Zero results means `count: 0` and `results: []`, with no `mean`.
- **Present in every result:** `id` (string of digits), `title`, `description`, `created`, `company.display_name`, `location.display_name`, `location.area` (e.g. `["India", "Karnataka", "Bangalore"]`), `salary_is_predicted`, `redirect_url`, `category.label`/`tag`, `adref`.
- **Often missing:** `salary_min`/`salary_max` (India: 6 of 100 postings), `contract_type` (7 of 100), `contract_time` (about half), `latitude`/`longitude`.
- **`created`:** ISO 8601 UTC with a trailing `Z`, e.g. `2026-11-18T06:48:50Z`. Python 3.10 needs the `Z` replaced to parse it. A few postings were dated slightly in the future relative to local time, so posting-age stats should clamp ages at 0.
- **`salary_is_predicted`:** a **string**, `"0"` or `"1"`. It is `"0"` even when there is no salary at all, so a real salary needs both "not predicted" and a `salary_min`/`salary_max` value (DESIGN.md 7.1 already says this).
- **Salaries are annual figures** in local currency (India: INR, e.g. 1,200,000 to 2,000,000; US: USD, e.g. 120,000 to 299,000). There is no period field, so period normalisation is a no-op, as DESIGN.md 7.1 expected.
- **US salaries are mostly predicted:** 46 of 50 for "software engineer, Austin". Real pay disclosure will be low in briefs.
- **`description` is a snippet:** at most 500 characters, always ending in `…`. No HTML was seen in the 150 results, but the mapper still strips tags.
- **Duplicates:** 1 of 100 India postings repeated (company, title, location) under a different id. This supports the dedupe rule in DESIGN.md 5.5.
- **`redirect_url` contains our app id** (`utm_source=<app_id>`). The mapper drops the query string from `Job.url`, and fixtures are redacted.
- **Links still work without the query string** (checked in a browser on 2026-12-14: `https://www.adzuna.in/details/5983734064` opens the full ad). Scripted requests to these pages get `403`, which is bot protection on the website, not a broken link. The briefs use these links as evidence.

## Countries
The `UNSUPPORTED_COUNTRY` error lists the supported codes: **at, au, be, br, ca, ch, de, es, fr, gb, in, it, mx, nl, nz, pl, sg, us, za**. This matches `config.SUPPORTED_COUNTRIES`. The client rejects other codes before any call.

## Errors
- **Unsupported country:** HTTP **404** with body `{"exception": "UNSUPPORTED_COUNTRY", "display": "<message>", "doc": "...", "__CLASS__": "Adzuna::API::Response::Exception"}`. The client shows `display` to the model.
- **Not observed (kept to save budget):** auth failure, quota exhaustion, rate limiting, 5xx.
  - The client treats 401/403 as "Adzuna key inactive or quota exhausted", without retrying.
  - It retries 429, 5xx and timeouts up to 3 times.
- **Rate limits:** the public docs pages don't state any. Our key is a 25-call trial. The client enforces `MAX_ADZUNA_CALLS_PER_RUN` (retries count, since each one spends quota) and caches successful responses in `.cache/adzuna/`.

## Effect on the design
None of section 4's models needs to change. `Job` maps all of these fields.

## Salary histogram endpoint (checked 2026-12-14, 3 live calls, not used by the agent)
Checked as a possible pay benchmark for the hiring outlook ("standard pay is competitive" / "premium pay"). Raw responses: `fixtures/histogram_*.json`.
- **URL:** `https://api.adzuna.com/v1/api/jobs/{country}/histogram?app_id=..&app_key=..&what=..&where=..`. HTTP 200.
- **Shape:** `{"histogram": {"<bucket lower bound>": <count>, ...}, "location": {"area": [...], "display_name": ...}}`. Bucket keys are strings in no particular order. There are only counts: no median and no percentiles.
- **Coarse buckets:** India used 1,000,000 INR steps (0 to 6,000,000). The US used 20,000 USD steps (20,000 to 140,000), and the top bucket is open-ended: for "software engineer" in Austin, Texas, 428 of 586 salaries (73%) fell in "140,000 and above".
- **Includes salaries we deliberately exclude:** "data analyst" in Bangalore has 150 salaries in the histogram, yet only 6 of 100 search results state a salary. In Austin, 46 of 50 search results carry Adzuna's *predicted* salary. The histogram cannot be filtered to real, disclosed salaries.
- **Locations resolve differently from the search endpoint:** `where=Austin` gave **Austin, Arkansas** (2 salaries), while the search endpoint resolved the same text to Texas. `where=Austin, Texas` gave Travis County, Texas.
- **Verdict: not used.** A benchmark built mostly from predicted salaries, in buckets this coarse, would contradict our rule of excluding predicted salaries, and could not show "premium pay" where most salaries sit in the open top bucket. The outlook keeps stating that pay competitiveness is not measured.
