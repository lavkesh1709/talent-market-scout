# Run matrix results

Model: `google_genai:gemini-3.5-flash-lite`. 11 of 11 passed. LLM calls: 117, Adzuna live calls: 19.

| # | Case | Request | Paused | Status | Relevant | Broaden | Brief attempts | Warnings | LLM | Adzuna | Time (s) | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | clear | Data Analyst, Bangalore | no | ok | 49 | 0 | 1 | 0 | 9 | 0 | 33 | PASS |
| 2 | ambiguous role | Engineer, Texas | yes | ok | 93 | 0 | 1 | 0 | 12 | 2 | 46 | PASS |
| 3 | ambiguous location | Data Analyst, Springfield | yes | ok | 15 | 1 | 1 | 0 | 12 | 0 | 34 | PASS |
| 4 | non-US city | Registered Nurse, Manchester, UK | no | ok | 23 | 0 | 1 | 0 | 11 | 3 | 52 | PASS |
| 5 | typo-heavy | sr. dta analyst blr | no | ok | 25 | 0 | 1 | 0 | 7 | 2 | 27 | PASS |
| 6 | one-word role | Accountant | yes | ok | 60 | 0 | 1 | 0 | 12 | 1 | 58 | PASS |
| 7 | niche role | Clinical Data Manager, Pune | no | ok | 19 | 2 | 1 | 0 | 15 | 6 | 48 | PASS |
| 8 | very generic role | Manager, London | yes | ok | 123 | 0 | 1 | 0 | 12 | 1 | 48 | PASS |
| 9 | unsupported country | Data Analyst, Lagos | yes | insufficient_data | 0 | 0 | 0 | 1 | 3 | 0 | 16 | PASS |
| 10 | remote-only | Python developer, remote | yes | ok | 143 | 0 | 1 | 0 | 17 | 4 | 107 | PASS |
| 11 | non-English | Datenanalyst, Berlin | no | ok | 19 | 0 | 1 | 0 | 7 | 0 | 20 | PASS |

## Questions asked

- **Engineer, Texas** (answers: ['Software engineering, whole of Texas'])
  - Which kind of engineer do you mean, e.g. software, civil, mechanical or electrical?
  - Should I search the whole of Texas or one city, e.g. Austin, Houston or Dallas?
- **Data Analyst, Springfield** (answers: ['Springfield, Illinois, USA'])
  - Which state do you mean for Springfield, e.g. Illinois, Massachusetts or Missouri?
- **Accountant** (answers: ['Toronto, Canada'])
  - Which country and city should I search in, e.g. London in the United Kingdom or New York in the United States?
- **Manager, London** (answers: ['Product manager'])
  - Which kind of manager do you mean, e.g. Product Manager, Project Manager, Sales Manager or Engineering Manager?
- **Data Analyst, Lagos** (answers: ['idk', 'idk'])
  - Job data for Lagos is not available. Which supported country should I search instead, e.g. Austria, Australia, Belgium, Brazil, Canada, Switzerland?
  - Nigeria is not currently supported for Adzuna job market data. Which supported country would you like to search instead, e.g. United Kingdom (gb), United States (us) or South Africa (za)?
  - Job data for Lagos is not available. Which supported country should I search instead, e.g. Austria, Australia, Belgium, Brazil, Canada, Switzerland?
  - Since Lagos is not supported, which supported country would you like to search instead, e.g. United Kingdom (gb), United States (us) or South Africa (za)?
- **Python developer, remote** (answers: ['United States'])
  - Which country should I search in for this remote position, e.g. United States, United Kingdom or India?
  - What kind of Python developer do you need, e.g. Backend Developer, Data Engineer or Full Stack Developer?
