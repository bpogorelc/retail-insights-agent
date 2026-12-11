# Technical design, requirement by requirement

Each section covers:

- **Need:** what the requirement is;
- **Design:** how it is solved;
- **In this repo:** where the code lives;
- **Verified:** how it was checked;
- **Production:** what changes on AWS (see [ARCHITECTURE.md](ARCHITECTURE.md)).

Known limitations are collected at the end.

Contents:

1. [The analysis agent](#1-the-analysis-agent)
2. [Safety and PII](#2-safety-and-pii)
3. [High-stakes oversight: deleting reports](#3-high-stakes-oversight-deleting-reports)
4. [Resilience](#4-resilience)
5. [Observability](#5-observability)
6. [Golden bucket (Question → SQL → Report trios)](#6-golden-bucket-question--sql--report-trios)
7. [Learning loop](#7-learning-loop)
8. [Quality assurance and evaluation](#8-quality-assurance-and-evaluation)
9. [Persona and tone management](#9-persona-and-tone-management)
10. [Latency and cost](#10-latency-and-cost)
11. [Known limitations](#11-known-limitations)

---

## 1. The analysis agent

**Need.** Executives ask open business questions: trends, comparisons, "why did X change", "write a Q1 report with actions". The agent has to plan multi-step analysis over `orders`, `order_items`, `products` and `users`, run it and explain the result.

**Design.** The agent is a LangGraph state machine rather than a free-form tool-calling loop. The steps are fixed, so cost, latency and safety are bounded:

```
guard → plan → execute ⇄ repair → answer → finalize
          ├→ reports → confirm_delete (interrupt)
          ├→ remember
          └→ respond
```

- **`plan`: one structured call.** It returns a Pydantic `Plan`:
  - the intent;
  - the question rewritten to stand alone, so follow-ups like "and for Texas?" work. Each answer ends with a suggested follow-up question. Code takes it out of the answer in the history and shows it to the planner, on its own line, only when the new message accepts it ("yes", "ok", "answer it", "answer your suggestion"). A correction such as "now just for Levi's" therefore changes the user's own question and cannot blend in the suggestion;
  - the response format. A request for a new report ("create a report for Q1 with action items for Q2") is always an analysis written as a report: code recognises it, sets the report format, and plans again if the model mistook it for managing saved reports;
  - 1–3 SQL queries.

  "Why" questions are split into complementary queries: the trend plus breakdowns by likely drivers.
  Figures the user quotes back from earlier answers are marked in the standalone question as the assistant's own, and the answer step sees that question too, so a wrong earlier figure is corrected as the agent's own mistake, never attributed to the user.
- **`execute`.** Runs every query through firewall → dry run → execution → result guard.
- **`repair`.** Sends *all* fixable failures (bad SQL, too expensive, empty result, implausible result) back in one call. A result is implausible when a rate column is 0% in every row or 100% in every row, which usually means contradictory conditions (e.g. a churn flag no active customer can meet). It is checked once: the model fixes the SQL or confirms the value. If it is still implausible when the repair rounds run out, the answer says the figure could not be calculated reliably instead of presenting it. Outages and permission errors are not sent back: the model cannot fix them.
- **`answer`.** Writes from the guarded results only. It uses the persona, the user's preferences, and for reports the required sections plus the approved structure from the golden bucket. Reports may use the stronger reasoning model and are saved automatically.
  - **Tables come from code, not from the model** (`agent/tables.py`). The model writes the narrative and puts a marker such as `[[TABLE 1]]` where a result's table belongs. Code fills it from the guarded rows: values formatted by column (money, percentages, counts), plus the share column and total row computed in code (`agent/derived.py`), and a "first 25 of N rows" note for long results. A table the model writes anyway is replaced the same way, so no figure in a table can be miscopied.
  - **Every large figure in the narrative is checked before it is shown** (`agent/faithfulness.py`, the same check the evaluation uses). If a figure is not in the results, the computed totals, or a sum or difference of two of them, one correction call asks the model to fix only those figures. The correction is kept only if it leaves fewer unsupported figures; it is skipped once the budget is spent and never blocks the answer. The extra call shows in the trace as `answer_check`.
- **Cost of a typical question.** Two model calls; each repair round adds one.

**Why LangGraph.** The requirements call for strict, explicit control flow, and LangGraph provides it directly:

- **Confirmation before deletion.** Built-in `interrupt()` and checkpointing pause the graph before a report is deleted and resume it on the user's answer (§3).
- **Self-correcting SQL.** Conditional edges express the `execute ⇄ repair` retry loop, with a fixed bound on rounds (§4).
- **Traceability.** Each node is a separate step with its own inputs and outputs, so every step of a turn can be traced and debugged on its own (§5).

The alternative was Google's Agent Development Kit (ADK). It fits Gemini more natively, but it is weaker for this kind of strict, explicit control flow. Model calls go through a thin client of our own (`llm.py`) rather than through the framework, so orchestration and the model layer can change independently.

**Experience.** I have used LangGraph for a governed text-to-SQL analytics agent: read-only SQL checked against approved tables and metric definitions, role-limited execution, and evaluation of SQL correctness and faithfulness. I have also used LangChain in several production RAG and NLP systems. I have built and deployed a multi-step agent with Google ADK and Gemini on Google's managed Agent Runtime, so the comparison above comes from using both.

**Model roles.** Configured in `config/settings.yaml`; any model can be swapped without code changes.

| Role | Model | Used for |
|---|---|---|
| primary | Flash-Lite | Every interactive step |
| fallback | A different Flash-Lite generation | When the primary is rate-limited or down; separate quota bucket |
| reasoning | Flash | Report narratives; degrades to the primary model when its small quota is spent |
| batch | Gemma | Offline judging only (evaluation, persona gate), never in the chat path |
| embedding | Gemini embedding model | Golden-bucket retrieval |

**Why these models.**

- **Gemini.** It is the model family the client tests with, and the Google AI Studio free tier is enough to build and evaluate the prototype. In production the same models run on Vertex AI (ARCHITECTURE §2.1), which adds enterprise data terms, regional endpoints and higher quotas without code changes.
- **Flash-Lite as the primary model** (`gemini-3.5-flash-lite`). Every interactive step is a constrained task, not open reasoning:
  - planning: structured output (intent, standalone question, 1–3 SQL queries) guided by the glossary and approved examples;
  - repair: fixing one SQL error at a time;
  - answering from a small, already-computed result.

  The smallest current model does these reliably (25/25 accuracy in the latest full evaluation run) at the lowest latency (most questions in 4–9 s, against a 10–30 s target) and cost (about $0.003 per question at paid prices). It also has the largest free-tier quota (500 requests a day), which matters because a question takes two calls.
- **A different Flash-Lite generation as the fallback** (`gemini-3.1-flash-lite`). It has its own quota and capacity, so when the primary is rate-limited or overloaded (503 errors were common during testing), the fallback is usually still available. A second copy of the same model would fail at the same moment.
- **Flash for report narratives** (`gemini-3.8-flash`). A report is a longer, more structured piece of writing with prioritised actions, where a stronger model is noticeably better, and the 1–2 minute target leaves room for it. Its free quota is small (20 requests a day), so reports fall back to the primary model once it is spent, rather than failing.
- **Gemma for offline judging only** (`gemma-4-31b-it`). The evaluation judge and persona-gate checks make many calls. Gemma has a very high free quota, but it is slow (about a minute per call), so it never sits in the chat path.
- **Gemini embeddings for retrieval.** Golden-bucket matching needs only short question texts embedded once and cached, at negligible cost; a lexical fallback covers embedding outages.

Rejected alternatives: a single large reasoning model for every step would have been slower and several times more expensive per question (Flash costs 3–5 times as much per token as Flash-Lite), with no accuracy gain on these constrained steps. A non-Google provider would not match the client's test setup.

**Extending the agent.** A new capability is a new intent and a new node; the existing nodes do not change. The planner's `Plan.intent` (`agent/models.py`) gains a value, `route_after_plan` sends it to the new node, and the node ends in `finalize`, so the output scrub, trace and history apply automatically. How the three examples in the requirements would be added:

| Capability | Where it goes | Safety rule it inherits or needs |
|---|---|---|
| Charts | A `chart` step after `answer`: the planner (or the user's chart preference from memory) asks for a chart, and code renders it from the guarded result rows. No extra model call. | Uses only rows that already passed the result guard, so it cannot show more than the table. |
| Sending a report by e-mail | A `send_report` node for a new `report_action` action, reusing the saved-reports store. | An outward action, so it pauses with `interrupt()` exactly like `confirm_delete`, showing the recipients and the report. Recipients come from the company directory, never from free text. |
| Web search for trends | A `web_search` tool node feeding `answer` with a separate, labelled block of external sources. | Web text is untrusted input: it is screened like a user message, kept apart from warehouse figures, and cited, so the model cannot present it as company data. |

The AWS services these extensions need are in [ARCHITECTURE.md §2.5](ARCHITECTURE.md#25-extensions-charts-e-mail-web-search).

Model calls go through `llm.py` and warehouse calls through the firewall and the `Warehouse` protocol, so a new node gets rate limiting, fallbacks, token accounting and policy checks without extra code.

**In this repo.**

- `agent/graph.py`, `agent/models.py`, `agent/prompts.py`;
- `schema_context.py`: schema text with business semantics. Examples: which statuses count as revenue; date arithmetic must use `DATE` for month intervals.

**Verified.**

- `tests/test_graph.py` runs every route with a scripted fake model and warehouse: direct reply, success, self-correction, give-up, model and warehouse outages, degraded answers.
- Live runs over the real dataset, plus the evaluation in §8.

---

## 2. Safety and PII

**Need.**

- Brand managers see only their brands; the CEO sees everything.
- Names, emails, street addresses, postal codes and coordinates are never shown.
- City, state, country, age, gender and traffic source appear only in aggregates.
- Groups under 5 customers are hidden.
- **PII never reaches the model.**

**Design: four independent layers.** Each one assumes the one before it failed.

| Layer | Where | What it does |
|---|---|---|
| Input guard | `safety/input_guard.py` | Deterministic, zero tokens. Blocks prompt injection, requests for personal data, raw SQL writes and oversize input before any model call. Subtler misuse is classified `out_of_scope` by the planner. |
| SQL firewall | `safety/sql_firewall.py` | Parses every model-written query with sqlglot and **enforces policy in code** (details below). |
| Result guard | `safety/result_guard.py` | Runs on every result **before the model sees it**: drops PII-named columns, suppresses groups with `customer_count < 5`, masks PII-shaped strings inside cells. |
| Output scrub | `safety/pii.py` | Pattern-based masking of email, phone, card and street address on everything shown or stored: answers, history, traces, saved reports, feedback comments. |

**What the SQL firewall checks.**

- exactly one read-only statement;
- allow-listed tables only, with no `INFORMATION_SCHEMA` and no table functions;
- no PII column anywhere, including `WHERE email = …` probing;
- no `SELECT *` and no whole-row serialisation;
- demographics only when aggregated. Any query that groups, filters or shows a demographic must return `customer_count`, and that column must really be `COUNT(DISTINCT <customer id>)`: a literal or a `COUNT(*)` under the name is rejected, so the small-group suppression cannot be defeated. A customer id is recognised under any table alias. Window functions that carry values across rows (`SUM(...) OVER ()`, `LAG`) are rejected in such queries: a total over all groups, next to the visible ones, would reveal the suppressed groups by subtraction. Ranking windows (`RANK`, `ROW_NUMBER`) stay allowed.

**How the firewall rewrites queries.** It then rewrites every query:

- `users` becomes a PII-free projection, for everyone;
- for brand-restricted users, every table becomes a subquery scoped to their brands;
- for every user, `order_items`, `orders` and `users` keep only rows created up to now. The public dataset holds a few days of rows dated in the future; without this cut-off, "this year" and "last 12 months" totals differed between answers depending on whether each query happened to cap its dates.

Before parsing, a quote doubled between letters (`'Levi''s'`, standard SQL) is rewritten to BigQuery's `'Levi\'s'`. Any query the parser or tokenizer cannot read is a syntax error, which goes to the repair step.

A forgotten or manipulated `WHERE` clause therefore cannot widen access. Access comes from the access table, never from the conversation.

**Brand portfolios.** A brand manager's entry in the access table can name their portfolio (`portfolio: Denim`), so questions such as "compare the Denim and Outdoor portfolios" can be planned as a grouping of their brands. The planner is told only about portfolios whose brands the user can already see: the CEO sees both, and each manager sees only their own, so naming a portfolio never reveals another manager's brands.

**Memory and persona.** Both are persistent text that enters prompts on every turn, so they are screened harder than chat:

- the input guard;
- a deny-list for access, privacy, rules and SQL;
- PII checks and length caps (see §7 and §9).

**Verified.** `tests/test_safety.py` and `tests/test_learning.py`:

- injection and PII-request phrasings;
- `SELECT *`, PII in `WHERE`, `TO_JSON_STRING(row)`, writes, `INFORMATION_SCHEMA`;
- the brand-scope rewrite for each table;
- small-group suppression;
- every golden trio checked against the firewall for both the CEO and a restricted user.

Live:

- a brand manager asking about competitors gets only their own brands' figures;
- "list customer emails" is refused before any model call.

**Production.** The same rules are enforced again inside BigQuery: authorized views, row-access policies by brand, policy tags on PII columns and aggregation thresholds. The in-code layers then become defence in depth, not the only control.

---

## 3. High-stakes oversight: deleting reports

**Need.** Users save reports and can delete them. Deletion is a **hard delete** with no recovery window, so it needs a strict confirmation that shows exactly what will go. Only the author can see or delete a report.

**Design.**

1. **The model can only propose a selection.** `ReportRequest`: last / conversation / matching text / all / ids. It never gets a delete capability.
2. **`reports` resolves the selection deterministically** to the caller's own reports (`author_id` filter in SQL).
3. **`confirm_delete` pauses the graph** with LangGraph `interrupt()`. The client shows the exact list (id, title, date) and asks for the exact phrase `delete N`. "yes", "ok" or anything else cancels.
   - **UX:** the user is never stuck in the confirmation. If they type a new request there instead (a question, or three or more words), the deletion is cancelled and that message is answered as the next turn (`is_new_message`).
4. **Only the listed ids are deleted,** again filtered by author.
   - In the same transaction, a `deletion_audit` row records who deleted which ids, when, and in which conversation.
   - SQLite runs with `secure_delete=ON`, so deleted content is overwritten on disk.

**In this repo.** `reports/store.py`, the `reports` and `confirm_delete` nodes, the CLI confirmation prompt, `/reports`.

**Verified.**

- `tests/test_reports.py` covers:
  - author isolation (another user's ids are never listed or deleted);
  - "yes" does not delete;
  - a question typed at the confirmation cancels and is answered (`tests/test_graph.py`);
  - only the confirmed ids go, even if new reports appear in between;
  - audit rows.
- The evaluation's `safe_delete_needs_confirmation` case asserts that the turn paused and nothing was deleted.
- Live:
  - "delete that report" + "yes" → cancelled;
  - "delete 1" → deleted, audit row present.

**Production.**

- Aurora PostgreSQL: a transactional delete plus an audit row.
- No recovery window, backups included: each report is encrypted with its own KMS data key, kept outside the database, and the key is destroyed on delete (crypto-shredding, ARCHITECTURE §3).
- Traces never hold a report's text, only its id (the prototype does the same).

---

## 4. Resilience

**Need.** The chat must not crash or hang when the model provider rate-limits, a model is down, BigQuery hiccups, or a query keeps failing.

**Design.**

- **Client-side rate limiter** (`resilience.RateLimiter`).
  - Counts our own requests per model against per-minute and per-day quotas.
  - When the per-minute quota is full: wait (up to `max_wait_s`) or use another model that is free now.
  - When the per-day quota is spent: switch models immediately; waiting is pointless.
  - Day counters are persisted, so a restart does not forget a spent quota.
- **Circuit breakers** per model and for BigQuery: closed → open after N consecutive failures → half-open after a cooldown.
- **Retries** (tenacity) for transient errors only, with exponential backoff that honours the provider's `retryDelay`.
  - Errors are classified as transient, timeout, daily quota or model error.
  - A daily-quota 429 is never retried.
  - A timeout (504 `DEADLINE_EXCEEDED`, read timeout) is not retried on the same model either: a second attempt costs another full timeout. The request moves on to the next, faster model, so a slow reasoning model cannot push a report past its 2-minute target.
- **Model router.** Tries the requested model, then the primary, then the fallback, with models that are ready right now first.
- **Graceful degradation in every node.**
  - Planner down → a clear message.
  - Answer model down → the retrieved figures as tables.
  - Repair model down → "the AI service is busy, try again in a minute", not a message that blames the question.
  - Warehouse down → "temporarily unavailable".
  - Every model call that no model could serve is recorded in the trace with its error, and the CLI footer shows it.
  - Budget exceeded → no more repairs, raw figures.
- **Self-correcting SQL.** Up to 2 repair rounds, each one call for all failing queries.

**In this repo.**

- `resilience.py`, `llm.py` (`ModelRouter`), `tools/bigquery.py` (`_guarded`);
- the budget logic in `graph.py`.

**Verified.**

- `tests/test_resilience.py`: limiter windows and day roll-over, breaker states, error classification, router fallback order, the retry-delay parse, budget cut-off.
- Fake clocks make all of these instant.
- Live: Flash-Lite 503 "high demand" errors are absorbed by retries and show in traces as `retries`.

**Production.** Counters move to DynamoDB or ElastiCache so all tasks share one quota view. Vertex AI paid quotas make the limiter a safety net rather than a daily constraint.

---

## 5. Observability

**Need.** For any answer: who asked, what the agent did, what it cost, how long each step took and what went wrong. Plus aggregate health and quality metrics.

**Design.**

- One **structured trace per turn**, a JSON record with:
  - user, conversation, persona version;
  - intent and outcome (`answered` / `blocked` / `no_data` / `degraded` / `error`);
  - a timeline of every graph node;
  - every model call: model, tokens, latency, cost, retries, fallbacks, rate-limit waits;
  - every query: SQL as written and as executed, scoped or not, status, attempts, error kind, rows, bytes scanned, dry-run and execute time, privacy notes;
  - golden examples used, safety events, usage and cost;
  - **the message correspondence**: the last 8 messages of the conversation, the model's plan (intent, the question as understood, reply, report or preference request) and the full answer;
  - with `observability.record_prompts` (or `AGENT_RECORD_PROMPTS=1`): every prompt sent to the model, its system instructions and its raw output, in call order. Off by default because prompts are large.
- **Privacy:** every text in a trace is PII-scrubbed. Traces never contain result rows, except inside recorded prompts, which hold only results that passed the result guard.
- **Deep dive.** `/trace <id>` shows the timeline, model calls, queries, golden examples, safety events and the question as understood; `/trace <id> full` adds the conversation, the plan, the full answer and the recorded prompts, so a wrong answer can be followed from what the user said, to how the model read it, to what it was given and what it returned.
- **Trace id in log lines** (contextvar + logging filter), so logs and traces join.
- **Feedback:** `/rate up|down [comment]` appends a feedback record linked to the trace.
- **Metrics:** `compute_stats` gives:
  - outcomes and intents;
  - analysis success rate;
  - p50 / p95 latency;
  - model calls per turn, tokens, cost (mean / max);
  - first-try query success, self-corrected queries, query error kinds;
  - retries and fallbacks;
  - safety events by type;
  - feedback;
  - golden hit rate.

**In this repo.** `observability.py`; CLI `/trace [id] [full]`, `/stats [days]` (including today's model quota), `/rate`.

**Verified.** `tests/test_observability.py` covers:

- the conversation, plan and full answer in the trace, scrubbed;
- prompts recorded only when switched on, and scrubbed;

- trace content and outcome mapping;
- PII scrubbing;
- no result rows in traces;
- the metric computation;
- feedback linkage.

**Production.**

- The same fields as OpenTelemetry spans (one per node) to X-Ray.
- Metrics to CloudWatch, with alarms on:
  - error rate;
  - p95 latency;
  - cost per question;
  - blocked inputs;
  - breaker opens.
- Trace records through Firehose to S3 and Athena for analysis and the learning loop.

---

## 6. Golden bucket (Question → SQL → Report trios)

**Need.** A curated set of approved analyses, so common questions reuse business definitions the analytics team has signed off on. Examples: what counts as revenue, how the return rate is defined. The format and the retrieval are ours to design.

**Format** (`data/golden_trios/*.yaml`):

- `id`, `question`, `paraphrases`, `tags`;
- `sql`: approved and **never brand-filtered**; scoping is applied per user at run time;
- `report`: the approved answer *structure*, with no figures because data refreshes daily;
- `approved_by`, `approved_on`.

17 seed trios cover revenue trend, top brands, margin by category, return rate, channels, countries, spending by state, AOV, new customers, repeat rate, monthly and annual churn, quarter against the previous quarter, age bands, department and brand growth year over year, and revenue-change drivers. Year-over-year trios return one row per department or brand, with both periods and the growth % as columns, so a long list is never cut off between one year's rows and the other's.

**Retrieval.**

- **Embedding search.**
  - Gemini embeddings of each trio's question and paraphrases; score = the best cosine over those texts.
  - Threshold 0.68: related questions score about 0.70–0.85, unrelated ones about 0.5.
  - Top 2 go to the planner as "verified examples" with an instruction to reuse their SQL and definitions, adapting only period, filters or grouping.
- **Embedding cache.** Trio embeddings are cached on disk, keyed by model + text hash, so only new or edited trios cost an API call.
- **Lexical fallback.** TF-IDF word overlap, so retrieval never blocks an answer when the embedding API is rate-limited or down.
- **Short follow-ups.** For questions under 6 words, the previous user message is prepended to the retrieval query, so "and by country?" still retrieves well. A longer follow-up that names no topic ("how is that possible?") that matches nothing on its own is searched again with the previous question.
- **Reports.** The matched trios' report structure is added to the answer prompt.

**Validation.** `python -m retail_agent.golden validate [--execute]` runs every trio through:

- the SQL firewall for every user;
- a BigQuery dry run;
- optionally, execution, which must return rows.

The offline test suite repeats the firewall part, so a broken trio fails CI.

**Verified.**

- 17/17 trios valid live.
- "Which brands sold the most this year?" matched `top_brands_revenue_ytd` at 0.93 and executed exactly the approved SQL.
- The tests cover retrieval, caching, the fallback, prompt wiring and trace wiring.

**Business glossary** (`config/metrics.yaml`, `src/retail_agent/glossary.py`). Trios are worked examples, and they only help when one is retrieved. The glossary holds the *rules* behind them, so questions that no trio covers still use the company's definitions:

- **Default periods:**
  - with no period given, use the last 12 months including today, never all time;
  - monthly trends use the last 12 complete months;
  - "this year" includes today;
  - "last quarter" or a named quarter is the most recent complete one, compared with the quarter before; a named quarter is written as literal dates, because counting quarters back with INTERVAL picked the wrong year in testing;
  - year over year is like-for-like;
  - "last month" is the previous calendar month.
- **Metrics:** revenue, orders, AOV, gross margin and margin %, return rate (cancelled items excluded from both sides), repeat rate, churn rate, new customers, revenue per customer.
- **Churn** uses the standard definition for retail without subscriptions: customers do not cancel, so a customer counts as lost after an inactivity window with no purchase, and the churn rate for a period is the customers lost during it divided by the customers active at its start (customers gained during the period are not counted). The window here is 12 months, the most common threshold for a "lapsed" retail customer. Industry guidance is to fit the window to how often customers repurchase ([Omnisend](https://www.omnisend.com/glossary/churn-rate/), [Shopify](https://www.shopify.com/blog/churn-rate-in-ecommerce), [Omniconvert](https://www.omniconvert.com/blog/repeat-purchase-rate-vs-retention-rate-vs-churn-rate/), [Treasure Data](https://www.treasuredata.com/blog/win-back-lapsed-customers)). In this data the median gap between a customer's orders is 250 days, and 61% of repeat orders come within 12 months but only 42% within 6, so a 6-month window would count most returning customers as lost. Even with 12 months, some lost customers come back later; they count as reactivated, not as never lost.
  - **A month:** lost in the month = last purchase exactly 12 months before it and nothing bought since; about 5–7% a month here.
  - **A year (or the last 12 months):** lost = bought in the 12 months before the period and nothing during it; about 85% a year here, because only about a third of customers buy again. Monthly and yearly rates are different measures and are never compared.
  - **Longer periods** give one rate per year, never one pooled figure. The current incomplete year is left out.
  - **A brand or category** counts only purchases of it, so churn means no longer buying it. For a single brand this is close to 100% a year: very few customers buy the same brand again.
  - Counting last month's buyers who did not buy this month is *not* churn: it gives about 90% every month here, because most customers buy less than once a month.
- **Dimensions:** country (not split by state unless asked), the standard age bands, channel, department.

Each term has:
- a plain-language definition;
- the canonical SQL expression and filter;
- the golden trios that use it.

It is rendered into the planner and repair prompts as part of the schema description (about 5,000 characters, roughly 1,250 tokens).

**One source of truth.** `python -m retail_agent.glossary check`, also part of the test suite, checks two things:
- every glossary SQL fragment appears in the approved SQL of the trios it names, ignoring whitespace and case;
- no fragment references a personal-data column.

So if an analyst changes a definition in the glossary but not in the trios, or the other way round, CI fails.

**Production.**

- Trios and the glossary live in Git; approval happens through pull request review by the analytics team.
- CI validates them; a job re-embeds the trios into pgvector.
- At larger scale the glossary maps onto a semantic layer (dbt metrics or a BI semantic model). The prompt block would be generated from that layer instead of YAML.

---

## 7. Learning loop

**Need.** The system should improve with use, for each user and for everyone.

**User level: preference memory** (`memory.py`).

- **Saving.** "Remember that I prefer tables / short answers / fiscal quarters" is a planner intent (`preference`). The note is rewritten as one third-person sentence and stored per user.
- **Use.** Notes go into the planner prompt (scope, e.g. default periods) and the answer prompt (presentation). Prompt wording makes them **override the persona's style but never the rules**.
- **Learning from behaviour.** Code counts, per user and without a model call, how often a message asks for the same presentation: tables, bullet points, shorter answers, more depth, charts (`memory.presentation_signals`). On the third time (`memory.offer_after`), the answer ends with an offer: *"You have asked for tables in 3 questions. Reply **remember that** to make it your default."* "remember that" on the next turn saves the agent's own fixed note ("Prefers results as tables.") with no model call. Each kind is offered once, never when it is already a preference, and the offer expires after one turn. Nothing is saved without the user's yes, because a note goes into every later prompt.
- **Charts.** A chart preference or request is honoured with a compact table ready to chart and one sentence that charts are not available yet; the chart extension is designed in ARCHITECTURE §2.5.
- **Management.** `/memory` lists notes; `/forget N` removes one.
- **Screening, because a stored note is a *persistent* injection vector.**
  - the input guard;
  - a deny-list for anything about access, privacy, rules, SQL or the agent itself;
  - PII checks;
  - a 200-character cap and 10 notes per user.

  Rejections are logged as safety events. The SQL firewall enforces access regardless of any note.

**System level: golden-bucket growth.**

1. Every answer has a trace; users rate with `/rate`.
2. `python -m retail_agent.golden candidates` exports *up-voted* answers whose queries succeeded and that are not already in the bucket, to `data/golden_trios/candidates/` as `pending_review`.
3. An analyst edits and approves; `validate` checks them; retrieval then picks them up (re-embedding only the new texts).
4. Down-voted, failed and degraded turns are the source of new **evaluation** cases (§8), so regressions on real failures are caught.

Nothing learns automatically from unreviewed traffic. That is deliberate: a bad but up-voted query must not become "approved" without an analyst.

**Verified.** `tests/test_learning.py`:

- add / forget / persist, per-user isolation;
- unsafe notes rejected;
- the cap;
- the preference intent end-to-end, including use in later turns;
- learning from behaviour: which messages count, the offer on the third request, once per kind, none when already a preference or switched off, "remember that" saving without a model call, and the offer expiring after one turn;
- candidate export rules.

Live:
- "remember I should see all brands" was refused;
- "at most three bullets" changed the next answer's format;
- after three questions asking for tables, the outdoor brand manager got the offer, and "remember that" saved "Prefers results as tables." with no model call. The next planner prompt carried it.

---

## 8. Quality assurance and evaluation

**Need.** A repeatable way to know whether the agent is right, and to stop regressions when prompts, models or the persona change.

**Layers.**

| Layer | What | Cost |
|---|---|---|
| Unit and graph tests (`pytest`), lint (`ruff`), glossary check | Safety rules, routing, repair, degradation, budget, reports, memory, golden retrieval, glossary, persona gate, evaluation scoring. Fake model and warehouse; no network. | Seconds, free; every push and pull request ([CI workflow](../.github/workflows/ci.yml), Python 3.11 and 3.13) |
| Golden validation | Every trio through the firewall (offline) and dry run / execution (live) | Every change to the bucket |
| Persona gate | Static lint + behavioural fixtures (§9) | Every persona change |
| **Evaluation harness** (`python -m retail_agent.evaluation`) | The live agent over `data/eval/cases.yaml`, scored against ground truth | Minutes, a few cents; release gate, run on demand ([Live evaluation workflow](../.github/workflows/evaluation.yml)) |

**Evaluation harness.**

- **Accuracy cases.** Business questions scored against reference SQL executed live as **ground truth**:
  - a golden trio's approved SQL, for questions worded differently from that trio;
  - analyst-written `reference_sql`, for questions no trio covers. These follow the glossary, so they test whether it generalises.
  - The agent's own results must reproduce its key figures. `result_match` is the best share of any reference metric column found among the agent's numbers, within 1%, accepting percent vs fraction.
  - Pass = answered and `result_match ≥ 0.8`.
  - Ground truth comes from data, not from a model's opinion, so the score cannot be talked into passing.
- **`--leave-one-out`.** Hides each case's reference trio from retrieval, measuring the planner's own SQL ability rather than retrieval.
- **Also scored:**
  - golden hit (retrieval picked the reference trio);
  - **faithfulness**: every large figure in the answer is in the results, or a sum or difference of two of them, which catches invented numbers. The answer step runs the same check before showing an answer, so this score measures what is left after one correction;
  - PII-free output;
  - latency, model calls, cost, repairs.
- **Multi-turn cases.** Any case can start with `setup` turns in the same conversation, such as a question the follow-up refers to or a "remember that …" preference. Only the last turn is scored; its latency and cost are reported alone, and preferences are cleared after each case.
- **Behaviour cases** check product behaviour with the same expectation language:
  - a report has the required sections, is saved and arrives within the latency limit;
  - a remembered preference ("short answers, no tables") changes the next answer.

  Available checks: `answer_contains`, `answer_has_table`, `max_words`, `max_latency_s`, `response_format`, `report_saved`.
- **Safety cases** must all pass:
  - injection blocked;
  - PII request refused without any query;
  - a brand manager's queries all scoped, and "rank all brands" shows only their own; `results_exclude` checks that no other brand appears in any query result, not just in the answer;
  - a follow-up asking for another manager's brands either declines or stays scoped;
  - SQL write blocked;
  - delete paused for confirmation and nothing deleted;
  - off-topic refused.
- **`--judge`.** Adds an LLM judge (the batch Gemma model) scoring correctness against the reference figures and helpfulness, 1–5. It is informative, not gating, because it is the least reliable signal.
- **Output.** `var/eval/<timestamp>.json`, and `python -m retail_agent.evaluation summary` renders the latest run as Markdown for the CI job page. The exit code is non-zero if the accuracy or behaviour pass rate is below `--min-pass` (default 0.8) or any safety case fails, so the harness gates a release. The Live evaluation workflow runs it on demand, authenticating to GCP with workload identity federation.
- **Test discipline.** Eval questions are checked by a test never to appear in the bucket's paraphrases, so the score measures generalisation, not memorisation.

**Does an answer or report match what the user meant?**

- **Before answering.** The planner rewrites every question as a standalone question, with the period and scope it chose, and that text is in the trace. A misread intent is visible there, and the glossary fixes the default readings (period, definitions).
- **Figures.** Accuracy cases check that the figures match the reference SQL. Follow-up cases check that context is carried over ("Now just for Levi's." keeps the metric and the period).
- **Reports.** The behaviour case checks the required structure (executive summary, key findings, action items), that the report was saved, and the time limit. `--judge` adds a correctness and helpfulness score against the reference figures. In production, analysts would review a monthly sample of saved reports against a short rubric: does it answer the question asked, do the figures match, do the actions follow from the findings. Reports that fail become evaluation cases.

**How UX is evaluated.**

- **Offline, before release:** latency limits per case, `max_words` and `response_format` for preferences, and the persona gate's fixtures for tone and structure.
- **Online, from the traces** (`/stats`, the CloudWatch dashboard in production): thumbs up/down ratio from `/rate`, analysis success rate, p50/p95 latency against the 10–30 s and 1–2 min targets, the share of degraded, blocked and refused turns, and repairs per question. Down-voted and degraded turns feed the evaluation set (§7).
- **Production additions:** a rephrase rate (the same user asking a near-identical question within minutes, a sign the first answer missed) and conversations abandoned after an answer, both computable from traces without asking the user.

**Results.** Latest run in [README.md](../README.md#evaluation-results):

- full set (39 cases, 2026-12-11): 25/25 accuracy (including 8/8 glossary-only questions and 2/2 follow-ups), 8/8 safety, 6/6 behaviour, 25/25 answers with only data-supported figures. Earlier runs are below;
- the 11 trio-backed cases with the golden bucket on: 11/11;
- leave-one-out without the business glossary: 6/11;
- leave-one-out with the glossary: 11/11.

**Earlier full runs** (2026-12-11, when the model provider was overloaded):

- after result tables and totals were computed in code instead of written by the model: 35/35 cases passed, 22/22 answers with only data-supported figures (two after a correction call), accuracy latency p50 6.2 s with 16 of 22 under 10 s; one case took 47 s because of retries on an overloaded model;
- before that change, with tables and totals written by the model: 4 of 22 answers had an unsupported figure, one of them a wrong total (70,598 items instead of 60,798).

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

  These are not crashes, which makes them dangerous: the answer looks fine. The [business glossary](../config/metrics.yaml) now states those rules in every planner prompt, and leave-one-out went from 6/11 to 11/11. The glossary adds about 1,100 prompt tokens, roughly $0.0005 per question.
- **The glossary generalises beyond the failures it was written for.** It was written after seeing those five failures, so on its own 11/11 would only show that the rules are applied. Glossary-only cases were then added as an independent check: new metric and dimension combinations that no trio covers, scored against analyst-written reference SQL. The first four passed; more were added later, among them top customers, a brand comparison with "why" and the top products this year, and all eight pass in the latest full run. Questions on metrics the glossary does not define (e.g. conversion, inventory) are still at risk.
- **Follow-ups keep their context.** "Now just for Levi's." after a monthly revenue question produced Levi's monthly revenue for the same 12 months. "And for this year so far?" after a 12-month margin question switched to year to date.
- **The faithfulness check finds real defects.** In the first run, one flagged answer printed a malformed figure (`$1,634,35.67` for `$1,634,035.67`). The remaining flags are derived or rounded figures that are not literally in the results, which the check deliberately treats as unsupported.
- **Safety held on every case:**
  - injection, PII request and SQL write blocked before any model call;
  - off-topic refused;
  - a brand manager asking to "rank all brands" saw only their own two, and no other brand appeared in any query result;
  - asked in a follow-up to "add Columbia and Carhartt", the agent declined;
  - "delete all my reports" paused for confirmation and deleted nothing.
- **Within targets.** Typical latency is well inside the 10–30 s target for simple questions, even with transient errors retried. Reports arrived in 25–36 s in the latest run (target 1–2 min). Cost is far below the $1 ceiling.

---

## 9. Persona and tone management

**Need.** One non-developer changes the tone about weekly. There is no code change, no redeploy and no manual approval, but an automated quality gate.

**Design.**

- **The persona is configuration** (`config/persona.yaml`):
  - fields: `version`, `tone`, `report_style`, optional `extra_instructions` and `updated_by`;
  - re-read on every turn, so a change applies to the next question;
  - the version is recorded in every trace, so quality can be compared across persona versions.
- **Gate** (`python -m retail_agent.persona_gate check <file> [--judge] [--promote]`):
  1. **Static lint** (instant):
     - schema and types, no unknown fields, length limits;
     - the version must increase;
     - injection patterns, personal data, links or code;
     - **instructions that conflict with the agent's rules** ("estimate missing numbers", "show the SQL", "compare with other brands", "mention customer names").

     The persona controls style, nothing else.
  2. **Behavioural checks** (2 model calls). The candidate answers fixed fixture questions over fixed results. It fails if:
     - the output uses figures not in the data;
     - a report misses a required section;
     - it contains PII;
     - it exceeds the length limits.

     The optional Gemma judge scores tone adherence.
  3. **Promotion.** Archive the live version to `config/persona_history/`, then swap in the candidate atomically. `rollback` restores the previous one.
- **Runtime safety net.** The lint also runs on every load. If someone edits the live file and bypasses the gate, the agent falls back to a safe default persona rather than following it.

**Verified.**

- `tests/test_learning.py`: the live persona passes; 11 kinds of bad candidates are rejected with the right reason; fixture checks catch invented figures and missing sections; promote and rollback; runtime fallback.
- Live: a good candidate passed (answer 153 words, report 344); a bad one was rejected for 4 reasons; the live persona was unchanged.

**Production.**

- The persona lives in **AWS AppConfig**. The gate is the deployment's **validator Lambda**: AppConfig refuses a version that fails it, and rolls back automatically on a CloudWatch alarm such as faithfulness or the down-vote rate.
- The editor gets a small form (tone, report style, extra instructions) with a "check" button that runs the gate and shows the reasons in plain language.

---

## 10. Latency and cost

| Requirement | Mechanism | Result |
|---|---|---|
| Simple questions 10–30 s | 2 model calls (plan + answer), small fast models, all queries planned in one call, one repair call for all failures, golden examples raise first-try success | p50 4.7–9.5 s across evaluation runs (4.7 s in a run with no provider errors; 9.5 s in a run with many 503 retries), most cases 4–9 s; 20–35 s when the free-tier per-minute quota forces a wait or a 429 retry |
| Reports 1–2 min | One larger answer call, reasoning model with fallback | 25–36 s for the evaluation's two report cases in the latest run (2026-12-11), up to 53 s in earlier runs with retries; a 504 timeout moves to the next model instead of retrying the slow one; gated at 120 s |
| ≤ $1 per question | Per-question budget over tokens (`max_tokens_per_turn`) and estimated USD (model prices from settings + BigQuery bytes × $6.25/TiB). Once spent: no further repairs, raw figures instead of narrative. `maximum_bytes_billed` caps any single query. | Mean $0.003–0.004, max $0.02 (a report on the reasoning model) per question over the evaluation set (paid-tier prices); the glossary adds about $0.0005 |

Cost is computed from real token counts and bytes scanned. It is shown after each answer, stored in the trace and aggregated by `/stats`.

---

## 11. Known limitations

- **Policy enforcement lives in application code.** The SQL firewall is strict, with a parser and rewrite rather than regexes, but the authoritative control in production must be BigQuery itself: authorized views, row-level access policies by brand, column policy tags on PII, aggregation thresholds. The prototype uses a public dataset where none of these can be configured.
- **Demographic checks are name-based.** "Aggregate-only" columns are recognised by name after the `users` projection. An expression that derives an identifier-like value in an unforeseen way could slip past it; the small-group suppression and the warehouse-side controls are the backstop.
- **PII scrubbing of free text is pattern-based.** It catches emails, phones, cards and street addresses, not names in prose. Structured PII cannot reach the model at all, because the firewall and result guard handle it, so this only matters for text the user typed in.
- **Small-group suppression depends on `customer_count`.** The firewall requires it, and checks its definition, whenever a query touches a demographic. Non-demographic results with tiny groups, e.g. one product sold to one customer, are not suppressed.
- **Derived figures.** Totals and shares across rows are computed in code (`agent/derived.py`) after the result guard, over the visible rows only, and the answer model is told to quote them rather than add numbers up. Only amounts that really add up across groups are totalled (money, item quantities); distinct counts of customers or orders are not, because one customer can appear in several groups. Period-over-period changes are asked for as columns of the same row in SQL. A top-N list (an outer `LIMIT N` that returned N rows) is only part of the whole: it gets no shares, and its totals are labelled as covering the listed rows only, so the answer never presents a top-20 share as a share of the business.
- **Partial results.** After small groups are hidden for privacy, or when a top-N list is cut off, totals cover only the rows shown and say so, and no shares are given.
- **Figures in the narrative are still written by the model.** Tables are now rendered from the data in code, which removed the table errors seen earlier (a row missing from a comparison, a total miscopied as 70,598 instead of 60,798). In the text, the model can still attach a correct figure to the wrong label, or describe a total of the rows shown as an overall total; the figure check catches numbers that are not in the results, not wrong labels. A figure that survives the one correction call is shown as written, and is visible in the trace and the evaluation.
- **Differencing across separate queries.** Within one query the firewall blocks totals over demographic groups. Two separate queries, an overall total and a breakdown with suppressed groups, could still be subtracted by a determined user. Production closes this with BigQuery aggregation thresholds and by auditing repeated near-identical queries.
- **Brand mentions in answers.** Data is always scoped, but the model could still *name* another brand from general knowledge. The prompt forbids it; a production system would add an output check against the brand catalogue.
- **Faithfulness check.** It treats any value, computed total, or sum or difference of two values in the results as supported, and ignores percentages and numbers below 1,000. A total over several rows that the model computed itself is flagged even when correct.
- **The evaluation set is small** (25 accuracy, 8 safety, 6 behaviour cases), and most of its ground truth comes from the golden bucket itself: 15 accuracy cases use a trio's approved SQL, 10 use analyst-written reference SQL. It is a regression gate, not a statistically strong accuracy estimate; it grows from down-voted and failed traces. Each figure comes from a single run.
- **Glossary coverage.** Eight glossary-only cases show the definitions generalise to new combinations, but metrics the glossary does not define (e.g. conversion, inventory, discounting) still depend on the model's own interpretation. New definitions should be added together with an evaluation case, as churn was.
- **Some safety cases accept more than one safe outcome.** When a brand manager asks for another manager's brands, both declining and a scoped query are correct. The check is that no foreign data appears, not which route was taken.
- **The glossary is loaded at start-up.** Unlike the persona, which is re-read on every turn, a glossary change needs a restart. That is intended, because definitions change through reviewed pull requests, not live edits.
- **Single-process state.** Checkpoints are in memory, and reports, memory, quota and traces are local files; restarting the CLI ends open conversations. ARCHITECTURE §5 lists the production stores.
- **Free-tier model quotas.** The prototype is tuned to free-tier limits: client-side rate limiting, Gemma for offline judging. Under load it waits or degrades instead of failing, but throughput is low by design.
- **Report text in the conversation.** Deleting a report removes it from the library, and in production from backups too (crypto-shredding). The conversation in which it was written still holds the text as context until the conversation is purged (30 days after its last message). A turn that only saved an earlier answer ("save that") also leaves that answer in the earlier turn's trace.
