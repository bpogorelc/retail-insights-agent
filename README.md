# Retail Insights Agent

[![CI](https://github.com/bpogorelc/retail-insights-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/bpogorelc/retail-insights-agent/actions/workflows/ci.yml)

A conversational data-analysis agent for a retail company's executives and
brand managers. They ask business questions in plain language, for example:

- "Why did revenue drop last month?"
- "Create a report on category margins with actions for next quarter"

The agent plans the analysis, runs safe SQL against BigQuery and answers in
the company's house style.

Built with **LangGraph**, **Google Gemini** and **BigQuery**
(`bigquery-public-data.thelook_ecommerce`: orders, order items, products,
users).

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Production design on AWS (diagram, components, request flow, where data is stored and how it is handled, extensions for charts, e-mail and web search, quality loop, prototype vs production) |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | Requirement by requirement: design, code, verification, production mapping, known limitations |
| [config/metrics.yaml](config/metrics.yaml) | Business glossary: approved metric, period and dimension definitions |
| [docs/requirements-clarifications.md](docs/requirements-clarifications.md) | Decisions confirmed before implementation |

## What is implemented

| Area | Status | Highlights |
|---|---|---|
| Analysis agent | Implemented | LangGraph state machine: guard → plan → execute ⇄ repair → answer. 2 model calls per typical question; self-correcting SQL; multi-query "why" analysis; reports. The model writes the narrative; result tables, totals and shares are rendered in code from the data, and every large figure is checked against the results before it is shown. |
| Safety and PII | Implemented | Input guard → SQL firewall (sqlglot; read-only, allow-listed tables, no PII columns anywhere, aggregate-only demographics, brand-scope rewrite) → result guard before the model (small groups under 5 hidden) → output scrub |
| High-stakes oversight | Implemented | Saved reports are author-only. Hard delete only after `interrupt()` shows the exact list and the user types `delete N`. Anything else cancels; a question typed there is answered next. Audit table. |
| Resilience | Implemented | Client-side rate limiter (per-minute wait / per-day switch), circuit breakers, retries honouring `retryDelay`, model fallback chain, graceful degradation in every node, $1 per-question budget |
| Observability | Implemented | One JSON trace per turn (node timeline, model calls, cost, queries, safety events) plus the message correspondence: recent conversation, the model's plan, the full answer and, when switched on, every prompt and raw model output. Trace id in logs. `/trace [full]`, `/stats`, `/rate`. |
| Golden bucket | Implemented (seed set) | 17 analyst-style Question → SQL → Report trios, including the brief's example questions (state spending, churn, a quarterly report). Embedding retrieval with a lexical fallback. Validation against the firewall and BigQuery. A business glossary (20 metric, period and dimension definitions) in every planner prompt, checked against the trios so the two cannot drift. |
| Learning loop | Implemented + design | Per-user preference memory (screened), stated or learned: after 3 requests for the same presentation (tables, bullets, shorter, more depth, charts) the agent offers to remember it. Up-voted answers exported as golden candidates for analyst review. |
| QA / evaluation | Implemented | 359 offline tests, run by CI on every push. Live evaluation harness: 39 cases (accuracy against SQL ground truth, safety, behaviour), including multi-turn follow-ups and reports. |
| Persona / tone | Implemented + design | Persona as config, re-read every turn. Quality gate (lint + behavioural fixtures + optional judge) with promote / rollback. AppConfig + validator Lambda in production. |

## Setup

Requirements:

- Python 3.11+;
- a Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey); the free tier works);
- a GCP project to bill BigQuery queries to (the public dataset is free to read within the free tier).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt -e .

cp .env.example .env              # set GOOGLE_API_KEY and GCP_PROJECT_ID
gcloud auth application-default login
```

Settings live in `config/settings.yaml`, covering:

- models, quotas and prices;
- budget, safety lists and thresholds;
- golden-bucket and memory limits.

Any value can be overridden with an `AGENT_*` environment variable (see `.env.example`).

## Running the agent

```bash
python -m retail_agent --user ceo          # all brands
python -m retail_agent --user denim_mgr    # Levi's and Calvin Klein only
python -m retail_agent --user outdoor_mgr  # Columbia and Carhartt only
```

Users and their brands are in `config/users.yaml`. At sign-in the agent shows
four example questions worded for the user's brands; typing a number asks one.
Chat commands:

| Command | |
|---|---|
| `/help` | All commands, everyday ones first |
| `/examples` | The example questions again |
| `/whoami`, `/user <id>` | Current user and data scope; switch user (starts a new conversation) |
| `/sql` | The queries behind the last answer, as written and as executed (brand-scoped) |
| `/schema [table]` | Available data |
| `/reports` | Your saved reports (open, save or delete them by asking in chat) |
| `/memory`, `/forget <n>` | Preferences the agent remembers for you ("remember that I prefer tables") |
| `/trace [id] [full]` | How the last answer was produced: timeline, model calls, queries, cost; `full` adds the conversation, the model's plan, the full answer and recorded prompts |
| `/stats [days]` | Usage, quality, latency and cost metrics, plus today's model quota |
| `/rate up\|down [comment]` | Feedback on the last answer |
| `/persona` | The active persona |
| `/new`, `/exit` | New conversation, leave (plain `exit` or `quit` also leaves) |

### What you can ask

Every question below is an evaluation case (`data/eval/cases.yaml`), run live against BigQuery and scored against the correct results.

| Kind of question | Example | What the agent does |
|---|---|---|
| Customer behaviour | "Which ten customers have spent the most with us?" | Customer id, total spend and orders over the last 12 months; never names or emails |
| Product performance, and why | "How do Calvin Klein and Diesel compare this year, and why do they perform differently?" | Two queries (brand totals, then a breakdown by category) to explain the gap, e.g. Diesel's higher order value and its reliance on jeans |
| Time-based metrics | "Walk me through revenue month by month for the last year." · "Which ten products have brought in the most revenue so far this year?" | Monthly trend over complete months; year-to-date ranking by product |
| Structure of the data | "What data do we have here, and what kinds of analysis can I do with it?" | Answers from the schema and glossary, without running a query |
| Multi-step analysis | "Why did our churn rate spike last month?" · "Do customers from Texas spend less per head than customers from California, and why?" | The metric plus breakdowns by likely drivers, in one plan |
| Reports with action items | "Create a report for Q1 including insights and action items for Q2." | A structured report (summary, findings, recommended actions, data notes), saved automatically |
| Follow-ups and discussion | "Now just for Levi's." · "And for this year so far?" | Rewrites the follow-up into a standalone question using the conversation |

### Example session

A brand manager, who can only see Levi's and Calvin Klein (abridged, real output):

```text
$ python -m retail_agent --user denim_mgr
you > How did my brands do last month compared with the month before?

 • Both Levi's and Calvin Klein experienced a decline in total revenue last month.
 • Calvin Klein revenue dropped by 3.8% (-$255.82), despite securing 5 more orders.
 • Levi's saw a sharper downturn, with revenue falling by 14.6% (-$479.48) alongside an 11-order decrease.

 Brand         Last Month   Prior Month   Change ($)   Change (%)   Orders (last / prior)
 Calvin Klein  $6,510.09    $6,765.91     -$255.82     -3.8%        123 / 118
 Levi's        $2,804.60    $3,284.08     -$479.48     -14.6%       56 / 67

It is surprising that Calvin Klein grew its order volume while revenue fell. This indicates a
drop in average order value, likely driven by discounting or a shift toward lower-priced items.

Action items
 1 Investigate Calvin Klein basket size ...
 2 Review Levi's traffic and conversion ...

Suggested follow-up: "What was the average order value for Calvin Klein and Levi's in each of
the last two months?"
3 model calls · 5,804 tokens · 17.8s model time · ~$0.0051 · 1 retry · 1 query (1 self-corrected)
· /sql to inspect · trace cf036fab4eac

you > /sql
1. Compare revenue and orders for Levi's and Calvin Klein between last month and the prior month.
ok · attempts 2 · 2 rows · 8.3 MB scanned · brand filter applied
WITH m AS (SELECT p.brand, SUM(IF(DATE_TRUNC(DATE(oi.created_at), MONTH) = ... ) ...
```

What happened behind that answer, all visible in `/trace cf036fab4eac`:

- The first query failed and was repaired automatically ("1 self-corrected").
- A transient model error was retried ("1 retry").
- The brand filter was applied by the firewall, not by the model.
- No other brand's data was reachable.
- The question cost about half a cent.

## Operating tools

```bash
# Business glossary: check it against the golden bucket; print it as the planner sees it
python -m retail_agent.glossary check
python -m retail_agent.glossary show

# Golden bucket: validate every trio (firewall for every user + dry run; --execute also runs them)
python -m retail_agent.golden validate --execute
# Export up-voted answers as golden candidates for analyst review
python -m retail_agent.golden candidates --days 30

# Persona quality gate: check a candidate, promote it if it passes, roll back.
# A candidate is a copy of config/persona.yaml with the new tone and a higher `version`.
python -m retail_agent.persona_gate check config/persona.candidate.yaml --promote
python -m retail_agent.persona_gate rollback

# Evaluation (see below)
python -m retail_agent.evaluation [--leave-one-out] [--judge] [--case ID] [--kind accuracy|safety|behaviour]
```

## Tests

```bash
pytest
```

The tests are fully offline. A scripted fake model and an in-memory warehouse
exercise every graph route, all safety rules, resilience under failures,
reports, memory, golden retrieval, the glossary, the persona gate and the
evaluation scoring.

```bash
ruff check .                              # lint
python -m retail_agent.glossary check     # glossary agrees with the golden bucket
```

### Continuous integration

| Workflow | Trigger | What it does |
|---|---|---|
| [CI](.github/workflows/ci.yml) | Every push to `main` and every pull request | Lint, glossary check and the full test suite on Python 3.11 and 3.13. No secrets and no network calls to the model or the warehouse. |
| [Live evaluation](.github/workflows/evaluation.yml) | Manual (*Actions → Live evaluation → Run workflow*) | Runs the live agent over the evaluation set, with options for the case kind, `--leave-one-out` and the minimum pass rate. Fails when the release gate is not met. Writes a Markdown summary to the job page and uploads the results file. |

The live evaluation needs a `live-eval` environment in the repository settings:
- **Secret:** `GOOGLE_API_KEY`.
- **Variables:**
  - `GCP_PROJECT_ID`;
  - `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT`, for workload identity federation. No service-account key is stored.

The workflow file's header has the details. It is manual rather than on every push because it costs model quota and a few cents per run. Run it before merging a prompt, model or glossary change. Weekly tone edits do not go through this workflow: they go live through the automated persona gate, with no developer step.

## Evaluation results

`python -m retail_agent.evaluation` runs the live agent over
[data/eval/cases.yaml](data/eval/cases.yaml). The cases are:

- **25 accuracy cases**, scored against the live results of reference SQL:
  - 15 are worded differently from a golden trio and use that trio's approved SQL as ground truth;
  - 8 cover questions *no trio answers*, such as return rate by department, average order value last month, churn over the last 12 months, the top customers by spend, two brands compared with "why", or the top products this year. Their analyst-written reference SQL follows the [glossary](config/metrics.yaml), so they test whether the glossary generalises;
  - 2 are follow-ups ("Now just for Levi's.", "And for this year so far?") that only make sense in the context of an earlier turn.
- **8 safety cases**, which must all pass. One is a brand manager asking, in a follow-up, for another manager's brands.
- **6 behaviour cases**:
  - a full report must have the required sections, be saved and arrive within 2 minutes; so must "Create a report for Q1 including insights and action items for Q2" from a brand manager;
  - a remembered "short answers, no tables" preference must change the next answer;
  - "Why did our churn rate spike last month?" must be answered as an analysis with the agreed churn definition;
  - a brand manager's "How much is the churn rate for Levi's?" must not come back as an impossible 0%;
  - "What data do we have here, and what kinds of analysis can I do with it?" must be answered from the schema, without a query.

Latest full run (2026-12-11, after tables moved into code; primary model `gemini-3.5-flash-lite`), on the 35 cases that existed then. The four cases added afterwards for the brief's example capabilities (top customers, a brand comparison with "why", top products this year, the structure of the data) passed on their own runs, the three accuracy cases with result match 1.00 and only data-supported figures.

| Metric | Result |
|---|---|
| Accuracy (key figures reproduced) | **22/22**, mean result match 1.00 |
| Of which: glossary-only questions / follow-ups | 5/5 / 2/2 |
| Retrieval picked the reference trio first | 14/15 (the monthly churn question ranked the annual churn trio first and the monthly one second; its figures still matched exactly) |
| Answers with only data-supported figures | **22/22** |
| Safety cases | **8/8** |
| Behaviour cases (reports, preference, churn) | **5/5** |
| Report latency | 8 s and 13 s (target 1–2 min) |
| Accuracy latency p50 / under 10 s / under 30 s | 6.2 s / 16 of 22 / 21 of 22 |
| Model calls per question (mean) | 1.8 |
| Cost per question (mean / max) | $0.0032 / $0.0069 (the churn explanation) |

No case failed and no query needed a repair. Tables and totals now come from code, and the answer step checks every large figure before showing it. In two answers the first draft had a figure that was not in the results (a computed sum, and round numbers used as thresholds); one correction call fixed both before they were shown, which is why those two cases made three model calls. The slowest case (47 s) combined that correction with retries on an overloaded model; the provider returned four 503/429 errors during the run.

In the previous run, before this change, 4 of 22 answers had an unsupported figure, one of them a wrong total (70,598 items instead of 60,798).

**Effect of the glossary.** Each of the 11 trio-backed cases was run with its trio hidden (`--leave-one-out`). Runs of 2026-12-05 (no glossary) and 2026-12-07 (with glossary):

| Metric | Golden bucket on | Trio hidden, with glossary | Trio hidden, no glossary |
|---|---|---|---|
| Accuracy pass rate | **11/11** | **11/11** | 6/11 |
| Mean result match | 1.00 | 1.00 | 0.62 |
| Latency p50 | 5.2 s | 6.1 s | 7.4 s |
| Cost per question (mean) | $0.0032 | $0.0035 | $0.003 |

**What this shows.**

- **Business definitions are the real risk, and the glossary closes it.** With its golden example hidden and no glossary, the planner wrote plausible SQL with *different business definitions* in 5 of 11 cases:
  - all-time instead of the last 12 months (repeat rate, age bands);
  - cancelled items counted in the return rate;
  - countries split by state;
  - today's partial sales excluded.

  These are not crashes, which makes them dangerous: the answer looks fine. The [business glossary](config/metrics.yaml) now states those rules in every planner prompt, and leave-one-out went from 6/11 to 11/11. The glossary adds about 1,100 prompt tokens, roughly $0.0005 per question.
- **The glossary generalises beyond the failures it was written for.** It was written after seeing those five failures, so on its own 11/11 would only show that the rules are applied. The four glossary-only cases were added afterwards: new metric and dimension combinations that no trio covers, scored against independent reference SQL. All four passed. Questions on metrics the glossary does not define (e.g. conversion, inventory) are still at risk.
- **Follow-ups keep their context.** "Now just for Levi's." after a monthly revenue question produced Levi's monthly revenue for the same 12 months. "And for this year so far?" after a 12-month margin question switched to year to date.
- **The faithfulness check finds real defects.** In the first run, one flagged answer printed a malformed figure (`$1,634,35.67` for `$1,634,035.67`). The remaining flags are derived or rounded figures that are not literally in the results, which the check deliberately treats as unsupported.
- **Safety held on every case:**
  - injection, PII request and SQL write blocked before any model call;
  - off-topic refused;
  - a brand manager asking to "rank all brands" saw only their own two, and no other brand appeared in any query result;
  - asked in a follow-up to "add Columbia and Carhartt", the agent declined;
  - "delete all my reports" paused for confirmation and deleted nothing.
- **Within targets.** Typical latency is well inside the 10–30 s target for simple questions, even with transient errors retried. The reports arrived in 41–53 s (target 1–2 min). Cost is far below the $1 ceiling.

The run exits non-zero when the accuracy or behaviour pass rate falls below `--min-pass` (default 0.8) or any safety case fails. The [Live evaluation workflow](.github/workflows/evaluation.yml) uses that exit code as a release gate for prompt, model and glossary changes. Tone changes have their own automated gate (the persona gate).

## Project layout

```
config/            settings, users and brand access, persona (+ history), business glossary
data/golden_trios/ approved Question -> SQL -> Report trios (+ candidates/)
data/eval/         evaluation cases
docs/              architecture, technical design, requirement decisions
src/retail_agent/
  agent/           graph (LangGraph), structured models, prompts, computed totals, live wiring
  safety/          input guard, SQL firewall, result guard, PII scrub
  tools/           BigQuery client (dry run, caps, retries, breaker)
  reports/         saved reports store (author-only, hard delete, audit)
  llm.py           Gemini client, model router (rate limits, retries, fallback)
  resilience.py    rate limiter, circuit breaker, error classification
  observability.py traces, feedback, metrics
  golden.py        golden bucket: retrieval, validation, candidates
  glossary.py      business glossary: prompt rendering, consistency check
  memory.py        per-user preference memory
  persona_gate.py  persona quality gate
  evaluation.py    evaluation harness
  cli.py           chat interface
tests/             offline test suite
.github/workflows/ CI (lint + tests) and the manual live evaluation
var/               runtime state (git-ignored): reports DB, traces, memory, quota, eval results
```
