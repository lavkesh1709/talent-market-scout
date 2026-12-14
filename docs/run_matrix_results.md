# Run matrix results

Model: `google_genai:gemini-3.5-flash-lite`. 18 of 18 passed. LLM calls: 260, Adzuna live calls: 45.

| # | Case | Request | Paused | Status | Relevant | Salaries | Outlook | Broaden | Brief attempts | Warnings | LLM | Adzuna | Time (s) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | clear | Data Analyst, Bangalore | no | ok | 51 | 5 | Competitive | 0 | 1 | 0 | 13 | 0 | 58 | PASS |
| 2 | ambiguous role | Engineer, Texas | yes | ok | 91 | 16 | Competitive | 0 | 1 | 0 | 16 | 0 | 73 | PASS |
| 3 | ambiguous location | Data Analyst, Springfield | yes | ok | 107 | 1 | Competitive | 2 | 1 | 0 | 21 | 12 | 62 | PASS |
| 4 | non-US city | Registered Nurse, Manchester, UK | no | ok | 18 | 12 | Favourable | 0 | 1 | 0 | 12 | 0 | 41 | PASS |
| 5 | typo-heavy | sr. dta analyst blr | no | ok | 31 | 2 | Competitive | 0 | 1 | 0 | 9 | 1 | 20 | PASS |
| 6 | one-word role | Accountant | yes | ok | 60 | 33 | Competitive | 0 | 1 | 0 | 14 | 0 | 45 | PASS |
| 7 | niche role | Clinical Data Manager, Pune | no | ok | 18 | 0 | Competitive | 2 | 1 | 0 | 19 | 0 | 65 | PASS |
| 8 | very generic role | Manager, London | yes | ok | 124 | 31 | Competitive | 0 | 1 | 1 | 22 | 0 | 146 | PASS |
| 9 | unsupported country | Data Analyst, Lagos | yes | insufficient_data | 0 | 0 | - | 0 | 0 | 1 | 5 | 0 | 15 | PASS |
| 10 | remote-only | Python developer, remote | yes | ok | 131 | 16 | Competitive | 0 | 1 | 1 | 18 | 2 | 96 | PASS |
| 11 | non-English | Datenanalyst, Berlin | no | ok | 17 | 1 | Competitive | 0 | 2 | 0 | 10 | 0 | 30 | PASS |
| 12 | currency mismatch | Data Analyst, Bangalore, salary in USD | no | ok | 49 | 5 | Competitive | 0 | 2 | 2 | 15 | 0 | 72 | PASS |
| 13 | seniority | Senior Data Scientist, Bangalore | no | ok | 28 | 5 | Competitive | 0 | 1 | 0 | 14 | 1 | 64 | PASS |
| 14 | work mode | Data Analyst, London, hybrid | no | ok | 51 | 31 | Competitive | 0 | 1 | 1 | 13 | 2 | 56 | PASS |
| 15 | hourly-paid role | Warehouse Operative, Birmingham, UK | no | ok | 27 | 21 | Competitive | 0 | 1 | 1 | 13 | 6 | 52 | PASS |
| 16 | vague answers | Engineer, Texas | yes | ok | 97 | 18 | Competitive | 0 | 1 | 0 | 20 | 1 | 120 | PASS |
| 17 | very niche, broaden | Underwater Welder, Pune | no | insufficient_data | 0 | 0 | - | 2 | 0 | 0 | 8 | 12 | 16 | PASS |
| 18 | small town | Data Analyst, Shimla | no | ok | 98 | 7 | Competitive | 2 | 1 | 1 | 18 | 8 | 66 | PASS |

## Questions asked

- **Engineer, Texas** (answers: ['Software engineering, whole of Texas'])
  - Which kind of engineer do you mean, e.g. software, civil, mechanical or electrical?
  - Should I search the whole of Texas or one city, e.g. Austin, Houston or Dallas?
- **Data Analyst, Springfield** (answers: ['Springfield, Illinois, USA'])
  - Which state's Springfield do you mean, e.g. Illinois, Massachusetts, or Missouri?
- **Accountant** (answers: ['Toronto, Canada'])
  - In which city and country would you like to search for the Accountant position, e.g. London in the UK, or New York in the US?
- **Manager, London** (answers: ['Product manager'])
  - Which kind of manager do you mean, e.g. Product Manager, Sales Manager or Operations Manager?
- **Data Analyst, Lagos** (answers: ['idk', 'idk'])
  - Job data for Lagos is not available. Which supported country should I search instead, e.g. Austria, Australia, Belgium, Brazil, Canada, Switzerland?
  - Adzuna does not support Nigeria (Lagos). Which supported country would you like to search instead, e.g. United Kingdom, United States or India?
  - Job data for Lagos is not available. Which supported country should I search instead, e.g. Austria, Australia, Belgium, Brazil, Canada, Switzerland?
  - Adzuna does not support Nigeria. Which supported country would you like to search instead, e.g. United Kingdom, United States or India?
- **Python developer, remote** (answers: ['United States'])
  - Which country or city should the remote Python Developer be based in, e.g. United States, United Kingdom or Germany?
- **Engineer, Texas** (answers: ['not sure', 'anything'])
  - Which kind of engineer do you mean, e.g. software, civil, mechanical or electrical?
  - Should I search the whole of Texas or one city, e.g. Austin, Houston or Dallas?
  - Could you specify the exact engineering discipline you need, such as software, civil, mechanical, or electrical engineering?
  - Would you like to search across the entire state of Texas or focus on a specific city like Austin, Houston, or Dallas?

## Warnings in the briefs

- **Manager, London**: The fallback model google_genai:gemini-3.1-flash-lite answered 1 request(s).
- **Data Analyst, Lagos**: Job data for Lagos is not available: Adzuna covers only Austria, Australia, Belgium, Brazil, Canada, Switzerland, Germany, Spain, France, United Kingdom, India, Italy, Mexico, Netherlands, New Zealand, Poland, Singapore, United States, South Africa.
- **Python developer, remote**: Work mode 'remote' was requested, but Adzuna cannot filter by work mode, so these figures cover postings of every work mode.
- **Data Analyst, Bangalore, salary in USD**: Salaries are shown in INR (the search country's currency), not USD; no conversion is applied. The fallback model google_genai:gemini-3.1-flash-lite answered 1 request(s).
- **Data Analyst, London, hybrid**: Work mode 'hybrid' was requested, but Adzuna cannot filter by work mode, so these figures cover postings of every work mode.
- **Warehouse Operative, Birmingham, UK**: 3 stated salaries were below 8,000 GBP a year, so they look hourly, daily or monthly; they were left out of the salary figures.
- **Data Analyst, Shimla**: 2 stated salaries were below 100,000 INR a year, so they look hourly, daily or monthly; they were left out of the salary figures.

## Re-check with the 60-day default window (2026-12-14)

After the default search window changed from 30 to 60 days (so time-to-hire can be measured), 6 cases were run again:

| # | Case | Request | Paused | Status | Relevant | Salaries | Outlook | Broaden | Brief attempts | Warnings | LLM | Adzuna | Time (s) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | clear | Data Analyst, Bangalore | no | ok | 51 | 5 | Competitive | 0 | 1 | 0 | 9 | 4 | 22 | PASS |
| 2 | ambiguous role | Engineer, Texas | yes | ok | 136 | 18 | Competitive | 0 | 1 | 0 | 15 | 4 | 42 | PASS |
| 3 | non-US city | Registered Nurse, Manchester, UK | no | ok | 28 | 18 | Favourable | 0 | 1 | 1 | 9 | 6 | 17 | PASS |
| 4 | niche role | Clinical Data Manager, Pune | no | ok | 30 | 0 | Competitive | 2 | 1 | 0 | 20 | 8 | 57 | PASS |
| 5 | very generic role | Manager, London | yes | ok | 124 | 29 | Competitive | 0 | 1 | 1 | 16 | 4 | 71 | PASS |
| 6 | hourly-paid role | Warehouse Operative, Birmingham, UK | no | ok | 44 | 36 | Competitive | 0 | 1 | 1 | 11 | 6 | 29 | PASS |


## Live re-check after the intensive tests (2026-12-14)

Pauses, vague answers, broadening, an unsupported country and the budget check, run live. The main model's daily quota ran out during this run, so the fallback model (gemini-3.1-flash-lite) answered most requests: all 5 still passed. (The budget check was removed afterwards, because the assignment's request and brief format do not include a budget; case 5 now checks only that years of experience set the seniority.)

| # | Case | Request | Paused | Status | Relevant | Salaries | Outlook | Broaden | Brief attempts | Warnings | LLM | Adzuna | Time (s) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ambiguous role | Engineer, Texas | yes | ok | 145 | 16 | Competitive | 0 | 1 | 1 | 15 | 1 | 24 | PASS |
| 2 | unsupported country | Data Analyst, Lagos | yes | insufficient_data | 0 | 0 | - | 0 | 0 | 2 | 4 | 0 | 17 | PASS |
| 3 | vague answers | Engineer, Texas | yes | ok | 79 | 6 | Competitive | 0 | 1 | 1 | 13 | 0 | 19 | PASS |
| 4 | very niche, broaden | Underwater Welder, Pune | no | insufficient_data | 0 | 0 | - | 2 | 0 | 1 | 12 | 10 | 37 | PASS |
| 5 | budget and experience | Data Analyst, Bangalore, 1 year experience, 12 LPA CTC | no | ok | 31 | 3 | Competitive | 0 | 1 | 1 | 10 | 1 | 25 | PASS |

