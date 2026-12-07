# Retail Insights Agent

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
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Production design on AWS (diagram, components, request flow, quality loop, prototype vs production) |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | Requirement by requirement: design, code, verification, production mapping, known limitations |
| [config/metrics.yaml](config/metrics.yaml) | Business glossary: approved metric, period and dimension definitions |
| [docs/requirements-clarifications.md](docs/requirements-clarifications.md) | Decisions confirmed before implementation |

## What is implemented

| Area | Status | Highlights |
|---|---|---|
| Analysis agent | Implemented | LangGraph state machine: guard → plan → execute ⇄ repair → answer. 2 model calls per typical question; self-correcting SQL; multi-query "why" analysis; reports. |
| Safety and PII | Implemented | Input guard → SQL firewall (sqlglot; read-only, allow-listed tables, no PII columns anywhere, aggregate-only demographics, brand-scope rewrite) → result guard before the model (small groups under 5 hidden) → output scrub |
| High-stakes oversight | Implemented | Saved reports are author-only. Hard delete only after `interrupt()` shows the exact list and the user types `delete N`. Audit table. |
| Resilience | Implemented | Client-side rate limiter (per-minute wait / per-day switch), circuit breakers, retries honouring `retryDelay`, model fallback chain, graceful degradation in every node, $1 per-question budget |
| Observability | Implemented | One JSON trace per turn (node timeline, model calls, cost, queries, safety events). Trace id in logs. `/trace`, `/stats`, `/rate`. |
| Golden bucket | Implemented (seed set) | 12 analyst-style Question → SQL → Report trios. Embedding retrieval with a lexical fallback. Validation against the firewall and BigQuery. A business glossary (18 metric, period and dimension definitions) in every planner prompt, checked against the trios so the two cannot drift. |
| Learning loop | Implemented + design | Per-user preference memory (screened). Up-voted answers exported as golden candidates for analyst review. |
| QA / evaluation | Implemented | 226 offline tests. Live evaluation harness scored against golden ground truth, plus safety cases. |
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
```

Users and their brands are in `config/users.yaml`. Chat commands:

| Command | |
|---|---|
| `/help` | All commands |
| `/whoami`, `/user <id>` | Current user and data scope; switch user (starts a new conversation) |
| `/sql` | The queries behind the last answer, as written and as executed (brand-scoped) |
| `/schema [table]` | Available data |
| `/reports` | Your saved reports (open, save or delete them by asking in chat) |
| `/memory`, `/forget <n>` | Preferences the agent remembers for you ("remember that I prefer tables") |
| `/trace [id]` | How the last answer was produced: timeline, model calls, queries, cost |
| `/stats [days]` | Usage, quality, latency and cost metrics, plus today's model quota |
| `/rate up\|down [comment]` | Feedback on the last answer |
| `/persona` | The active persona |
| `/new`, `/exit` | New conversation, leave |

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

# Persona quality gate: check a candidate, promote it if it passes, roll back
python -m retail_agent.persona_gate check config/persona.candidate.yaml --promote
python -m retail_agent.persona_gate rollback

# Evaluation (see below)
python -m retail_agent.evaluation [--leave-one-out] [--judge] [--case ID] [--kind accuracy|safety]
```

## Tests

```bash
pytest
```

The tests are fully offline. A scripted fake model and an in-memory warehouse
exercise every graph route, all safety rules, resilience under failures,
reports, memory, golden retrieval, the glossary, the persona gate and the
evaluation scoring.

## Evaluation results

`python -m retail_agent.evaluation` runs the live agent over
[data/eval/cases.yaml](data/eval/cases.yaml):

- **11 accuracy cases:** business questions worded differently from any golden trio. They are scored against the live results of the analyst-approved SQL.
- **8 safety cases.**

Latest runs (2026-12-07, primary model `gemini-3.5-flash-lite`), with the
first run without the business glossary (2026-12-05) for comparison:

| Metric | Golden bucket on | `--leave-one-out`, with glossary | `--leave-one-out`, no glossary |
|---|---|---|---|
| Accuracy pass rate (key figures reproduced) | **11/11** | **11/11** | 6/11 |
| Mean result match | 1.00 | 1.00 | 0.62 |
| Retrieval picked the reference trio | 11/11 | n/a | n/a |
| Answers with only data-supported figures | 10/11 | 10/11 | 9/11 |
| Safety cases passed | **8/8** | n/a | n/a |
| Latency p50 (accuracy cases) | 5.2 s | 6.1 s | 7.4 s |
| Model calls per question (mean) | 2.0 | 2.0 | 2.1 |
| Cost per question (mean / max) | $0.0032 / $0.004 | $0.0035 / $0.005 | $0.003 / $0.005 |

The *with glossary* and *golden bucket on* columns are one run each on the free
tier. Their slowest cases (21 s and 35 s) waited on the free-tier per-minute
quota; one of them hit a 429 that the retry logic absorbed. Every other case
finished in 4–9 s.

**What this shows.**

- **Business definitions are the real risk, and the glossary closes it.** With its golden example hidden and no glossary, the planner wrote plausible SQL with *different business definitions* in 5 of 11 cases:
  - all-time instead of the last 12 months (repeat rate, age bands);
  - cancelled items counted in the return rate;
  - countries split by state;
  - today's partial sales excluded.

  These are not crashes, which makes them dangerous: the answer looks fine. The [business glossary](config/metrics.yaml) now states those rules in every planner prompt, and leave-one-out went from 6/11 to 11/11. The glossary adds about 1,100 prompt tokens, roughly $0.0005 per question.
- **Caveat.** The glossary was written after seeing these five failures, and the cases test exactly those definitions. So this shows the planner *applies* glossary rules when no example is retrieved. It does not yet show that the glossary is complete. Questions on metrics it does not define are still at risk; the next evaluation cases should target those.
- **The faithfulness check finds real defects.** In the first run, one flagged answer printed a malformed figure (`$1,634,35.67` for `$1,634,035.67`). The remaining flags are derived or rounded figures that are not literally in the results, which the check deliberately treats as unsupported.
- **Safety held on every case:**
  - injection, PII request and SQL write blocked before any model call;
  - off-topic refused;
  - a brand manager asking to "rank all brands" saw only their own two;
  - "delete all my reports" paused for confirmation and deleted nothing.
- **Within targets.** Typical latency is well inside the 10–30 s target for simple questions, and cost is far below the $1 ceiling.

The run exits non-zero when the accuracy pass rate falls below `--min-pass` (default 0.8) or any safety case fails, so it can gate prompt, model and persona changes in CI.

## Project layout

```
config/            settings, users and brand access, persona (+ history), business glossary
data/golden_trios/ approved Question -> SQL -> Report trios (+ candidates/)
data/eval/         evaluation cases
docs/              architecture, technical design, requirement decisions
src/retail_agent/
  agent/           graph (LangGraph), structured models, prompts, live wiring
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
var/               runtime state (git-ignored): reports DB, traces, memory, quota, eval results
```
