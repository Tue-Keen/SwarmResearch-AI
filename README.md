# tueswarm

A team of eight AI agents that researches a question, checks its own claims against the sources it
read, and writes a cited report. It is built on the [Swarms](https://github.com/kyegomez/swarms)
multi-agent framework.

![Live progress of a research run](docs/images/live-progress.png)

*The screenshots use the test suite's fictional data.*

## What makes it different

Language models invent sources, quotes and numbers. Here, plain code checks for that:

- **Sources** come only from tools that retrieved them. Agents cite ids such as `S3`; an id that is
  not in the registry is removed.
- **Quotes** count as evidence only if the exact words are found in the stored page text.
- **Numbers** are matched to their source, and arithmetic is done by code. Numbers in the report
  that match no source are flagged and cap its score.
- **"Verified"** has minimum requirements. Health, financial, scientific, political, legal and
  breaking-news claims need two independent sources whose text was actually read. For scientific and
  health claims, one published systematic review is enough, and the claim is marked as resting on it.
- **Code can lower** a claim's status or a report's score, and never raises one.
- **Failures are shown.** An unreadable page, a failed agent or a missing review appears in the report.

This does not make reports infallible. See [Limitations](#limitations).

## How it works

```mermaid
flowchart TD
    Q[Research question] --> C[1 Lead Research Coordinator<br/>plan and subtasks]
    C --> G[Search tools<br/>web and academic]
    G --> R{{ConcurrentWorkflow}}
    R --> P[2 Primary Research Agent]
    R --> A[3 Academic Research Agent]
    R --> D[6 Data Analysis Agent]
    P & A & D --> K[Quotes and numbers checked in code]
    K --> C2[1 Coordinator review]
    C2 -- gaps --> G
    C2 --> V{{ConcurrentWorkflow}}
    V --> F[4 Fact-Checking Agent]
    V --> S[5 Critical Analysis Agent]
    F & S --> W{{SequentialWorkflow}}
    W --> RW[7 Research Report Writer] --> AU[Citation audit in code] --> QR[8 Final Quality Reviewer]
    QR -- below threshold: text --> RW
    QR -- below threshold: evidence --> G
    QR -- passed, or revisions used up --> O[Report with the best score]
```

| Agent | Job |
|---|---|
| Lead Research Coordinator | Plans the work, then looks for gaps and weak conclusions |
| Primary Research Agent | Extracts claims and quotes from official sources and journalism |
| Academic Research Agent | Assesses papers: method, sample size, limits, disagreements |
| Fact-Checking Agent | Gives each claim a status, with its own evidence |
| Critical Analysis Agent | Challenges assumptions, bias and alternative explanations |
| Data Analysis Agent | Records figures and asks code for calculations |
| Research Report Writer | Writes the report from the checked record |
| Final Quality Reviewer | Scores the report and sends problems back to whoever must fix them |

Claim statuses are `VERIFIED`, `PARTIALLY_VERIFIED`, `CONTRADICTED`, `UNVERIFIED` and `OUTDATED`.
Report findings are labelled verified fact, interpretation, uncertain or unsupported.

![Claims with their status and explanation](docs/images/claims.png)

## Install

You need Python 3.11 or newer, access to a model, and at least one search source.

```bash
git clone https://github.com/Tue-Keen/tueswarm.git
cd tueswarm
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Then edit `.env`. For a hosted model:

```ini
OPENAI_API_KEY=your key
OPENAI_MODEL=your model
SEARCH_PROVIDER=tavily
SEARCH_API_KEY=your key
```

### Local models

Any OpenAI-compatible server works, with no model API key. For Ollama:

```ini
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=the name shown by "ollama list"
```

For LM Studio, copy [config/lmstudio.example.ini](config/lmstudio.example.ini) to `.env` instead. In LM Studio, load the
model named there with the context length given there, and start the local server.

A local server that answers one request at a time makes parallel agents wait their turn, so raise
`LLM_TIMEOUT_SECONDS` (3600 is reasonable), and set `MAX_RUN_SECONDS=0` and `MAX_CONCURRENT_RUNS=1` on a slow computer.

Tested on Windows with Gemma 4 E4B in LM Studio: a quick run with 5 sources and a short report took
about 15 minutes at 11 tokens a second.

Small models often struggle here, because every agent reads long source text and must answer in
strict JSON. Use a model with a context window of at least 32,000 tokens, make sure the server is
set to use that much, and lower `SOURCE_EXCERPT_CHARS` and the number of sources if it fails.

### Search without a paid key

- `SEARCH_PROVIDER=tavily` with no key uses Tavily's [keyless access](https://docs.tavily.com/documentation/keyless), which is
  free and meant for light use. A free key allows more.
- Set `SEARCH_PROVIDER=none` to search only the academic databases.
- Or run your own [SearXNG](https://docs.searxng.org/) with its JSON format enabled, and set
  `SEARCH_PROVIDER=searxng` and `SEARXNG_URL`.

Europe PMC and Crossref need no key. A free [OpenAlex](https://openalex.org/) key is worth getting; without one, its daily allowance is tiny.

## Use

```bash
streamlit run app/main.py        # dashboard at http://localhost:8501
uvicorn api.main:app             # API at http://localhost:8000, docs at /docs
```

On Windows you can double-click `start.bat` instead: it sets up the settings file, installs everything the first time, then opens
the dashboard. Web search works without a key for light use; to use your own
[Tavily](https://tavily.com) key, double-click `web-search.bat` and paste it.

Use **Test the model** in the sidebar before the first run.

If a run fails, is cancelled or the computer restarts, **Resume** continues after the last finished step.

You can run either or both; they share the database. Or use Docker for both:

```bash
docker compose up --build
```

| Depth | Rounds to fill gaps | Claims searched for independently |
|---|---|---|
| Quick | 0 | 2 |
| Standard | up to 1 | 4 |
| Deep | up to 2 | 8 |

A standard run makes about 9 model calls, plus at least 2 for each revision.

### API

```bash
curl -X POST http://localhost:8000/api/v1/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "Remote work", "question": "Does working from home raise productivity?"}'
```

| Request | Purpose |
|---|---|
| `POST /api/v1/research` | Start a run; returns its id |
| `GET /api/v1/research` | List runs |
| `GET /api/v1/research/{id}` | Status and live progress |
| `GET /api/v1/research/{id}/report?format=md` | Download as `md`, `pdf` or `json` |
| `GET /api/v1/research/{id}/sources`, `/claims`, `/agents`, `/versions` | Details |
| `GET /api/v1/research/compare?left={id}&right={id}` | Compare two runs |
| `POST /api/v1/research/{id}/cancel` | Stop before the next step |
| `POST /api/v1/research/{id}/resume` | Continue a failed or cancelled run after its last finished step |
| `DELETE /api/v1/research/{id}` | Delete a run and all its data |
| `GET /api/v1/system` | Configuration status |
| `POST /api/v1/system/check-model` | Ask the model one tiny question to test the connection |

## Configuration

All settings are described in [.env.example](.env.example). The most useful:

| Setting | Default | Meaning |
|---|---|---|
| `MAX_RESEARCH_SOURCES` | 20 | Most sources one run may use |
| `QUALITY_THRESHOLD` | 85 | Score a report must reach |
| `MAX_REVISION_LOOPS` | 2 | Revisions before the best version is kept |
| `MAX_LLM_CALLS_PER_RUN` | 60 | Hard stop on agent model calls |
| `MAX_TOKENS_PER_RUN` | 1,000,000 | Stop on tokens |
| `MAX_COST_USD_PER_RUN` | off | Stop on cost; needs your model's prices |

Agents run in parallel, so calls already in progress finish after a token or cost limit is reached.
Those two limits also rely on your provider reporting token use. Automatic retries of a failed
request are not counted as extra calls.

## Security

- Web pages are treated as untrusted. Hidden text and instruction-like sentences are removed, the
  rest is fenced off, and agents that read it have no tools to misuse.
- The page reader refuses private and internal addresses, checks every redirect, limits page size,
  and follows `robots.txt`.
- No code from a source or an agent is ever run.
- Keys are read from the environment and redacted from logs and error messages.
- Swarms turns off TLS certificate checks for model calls by default. This project turns them on.
- Swarms telemetry is off unless you set `SWARMS_TELEMETRY_ON=true`.
- The API has no login by default and listens only on your computer. Set `API_AUTH_TOKEN` before
  exposing it. The dashboard has no login at all, so keep it private.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                           # free: no keys, no outside network calls
pytest -m integration            # one small real run; needs a filled-in .env and costs money
```

The end-to-end tests run the real Swarms agents and workflows. Only the network is replaced.

## Project layout

```text
app/            Streamlit dashboard
api/            FastAPI service
agents/         Each agent's instructions, and the code that checks its output
orchestration/  Swarms workflows, run state and spending limits
tools/          Search, page reading, citations, source scoring, safety
models/         Data structures
database/       Storage
reports/        Markdown and PDF output
services/       Runs research for the dashboard and API
config/         Settings and logging
tests/
```

## Limitations

- A matching quote proves that a source said something, not that it is true. Whether the quote
  supports the claim is still a model's judgement.
- Source scores are simple rules based on site, type, date and similar signals.
- Papers are read in full only when an open-access PDF can be downloaded. Otherwise only the abstract
  is used, and sample sizes and methods are often unavailable.
- Scanned PDFs, pages behind a login and pages that need JavaScript cannot be read. When the search engine
  gave an excerpt, it is used and labelled as an excerpt.
- Sources are limited and searches are few, so a report can miss important evidence.
- Do not rely on a report alone for medical, legal or financial decisions.

## Extending it

See [CONTRIBUTING.md](CONTRIBUTING.md) for adding search providers, databases and agents.

## License

[MIT](LICENSE)
