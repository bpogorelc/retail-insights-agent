# Architecture

This document describes the production design on AWS and how the prototype in
this repository maps onto it. The per-requirement technical detail is in
[TECHNICAL.md](TECHNICAL.md); confirmed requirements are in
[requirements-clarifications.md](requirements-clarifications.md).

## 1. What the system does

Executives and brand managers ask business questions in plain language. The
agent:

1. screens the message;
2. plans the analysis, guided by analyst-approved examples (the "golden bucket") and the user's saved preferences;
3. writes BigQuery SQL that a firewall checks and rewrites to the user's brands;
4. repairs failing queries;
5. masks personal data before the model sees any result;
6. answers in the configured house style, as a short answer or a structured report.

Every turn is traced, costed and rated, and the traces feed the evaluation set
and the golden bucket.

Fixed constraints:

| Constraint | Consequence for the design |
|---|---|
| Data stays in BigQuery (GCP); hosting on AWS | Cross-cloud access with short-lived credentials (workload identity federation). No data is copied to AWS. |
| Models are Gemini (free tier agreed) | Called from AWS over HTTPS. The prototype runs on the Gemini API free tier, as agreed. For production we recommend the paid tier on Vertex AI, a deliberate departure: on the free tier Google may use prompts and responses to improve its products, which is not acceptable for company sales data even with personal data masked; free-tier quotas (a few hundred requests a day per model) cannot serve a team; and the free tier has no SLA. Same models; switching is a client setting in `llm.py`. |
| Brand is the only access dimension | One access table: user or group → brands. It is enforced in code, and again in BigQuery. |
| PII never reaches the model | Masking happens on query results *before* the model, not only on the final answer. |
| Simple questions 10–30 s, reports 1–2 min, ≤ $1 per question | Two model calls per typical question, small fast models, a per-question budget enforced in code. |
| Weekly tone changes by a non-developer, no redeploy, no manual approval | Persona as runtime configuration behind an automated quality gate. |

## 2. Production architecture on AWS

```mermaid
flowchart LR
    subgraph Users
        U[Executives / brand managers<br/>web chat or Teams/Slack]
        E[Persona editor<br/>non-developer]
        A[Analytics team]
    end

    subgraph Edge
        CF[CloudFront + WAF]
        COG[Cognito<br/>federated with corporate IdP]
        APIGW[API Gateway<br/>WebSocket, streaming]
    end

    subgraph VPC["VPC - private subnets"]
        AG[Agent service<br/>ECS Fargate, LangGraph]
        JOBS[Batch jobs<br/>ECS tasks / EventBridge schedules]
    end

    subgraph State
        AUR[(Aurora PostgreSQL Serverless v2<br/>checkpoints, saved reports,<br/>deletion audit, pgvector golden index)]
        DDB[(DynamoDB<br/>brand access, user memory,<br/>quota counters)]
        S3[(S3<br/>golden bucket, traces, eval results)]
        APPC[AppConfig<br/>persona + validator Lambda]
        SM[Secrets Manager]
    end

    subgraph Observability
        OTEL[OpenTelemetry collector]
        CW[CloudWatch metrics, logs, alarms<br/>X-Ray traces]
        ATH[Athena over trace archive]
    end

    subgraph GCP
        GEM[Gemini via Vertex AI]
        BQ[(BigQuery<br/>authorized views, row-access policies,<br/>policy tags)]
    end

    U --> CF --> APIGW --> AG
    APIGW -. JWT .- COG
    AG --> AUR
    AG --> DDB
    AG --> APPC
    AG --> SM
    AG -- workload identity federation --> BQ
    AG -- HTTPS --> GEM
    AG --> OTEL --> CW
    AG -- Firehose --> S3
    S3 --> ATH
    E -- edit form --> APPC
    A -- PR review --> S3
    JOBS --> S3
    JOBS --> AUR
    JOBS --> BQ
    JOBS --> GEM
```

### 2.1 Components

| Component | Choice | Why |
|---|---|---|
| Identity | Cognito user pool federated with the corporate IdP (SAML/OIDC). IdP groups map to brands in a DynamoDB access table. | Single sign-on. Access is managed where people are managed. Brand access is never something the model or user asserts. |
| Entry | CloudFront + WAF → API Gateway WebSocket API | Streaming partial answers (planning, running queries, writing) keeps a 30 s turn bearable. WAF gives rate-based rules and size limits before any compute is spent. |
| Agent runtime | ECS Fargate service running the LangGraph app; autoscaling on active connections / CPU | Turns last up to 2 minutes and can pause for a delete confirmation. A long-lived container with warm HTTP and BigQuery clients suits that better than Lambda. No cluster to operate. |
| Conversation state | LangGraph checkpointer in Aurora PostgreSQL (`langgraph-checkpoint-postgres`) | Conversations survive restarts and can be resumed on any task. The delete-confirmation `interrupt()` resumes from the checkpoint. |
| Saved reports | Aurora PostgreSQL: `reports` + `deletion_audit` tables; each report encrypted with its own data key, kept in a DynamoDB `report_keys` table without backups | Author-only queries (`WHERE author_id = :caller`), hard delete with an audit row. Destroying the key on delete (crypto-shredding) makes the report unrecoverable from backups too, so there is no recovery window (§3). |
| Golden bucket and glossary | YAML in a Git repository (analyst review by pull request), published to S3. Trio embeddings in pgvector in the same Aurora cluster. CI checks that glossary definitions match the trios' approved SQL. | Approval happens through code review with history. The index is tiny (hundreds of trios), so a separate vector database is not justified. |
| User memory | DynamoDB, partition key `user_id` | Small per-user documents, single-digit-ms reads on every turn. |
| Quota counters | DynamoDB atomic counters (or ElastiCache) | All agent tasks share one view of per-minute and per-day model quotas. |
| Persona | AWS AppConfig hosted configuration. The deployment strategy runs a **validator Lambda** (the persona quality gate) and rolls back automatically on alarm. | Tone changes need no code change or deploy. A version that fails validation never goes live. Every version is kept. |
| Secrets | Secrets Manager (model API credentials); no GCP keys at all | GCP access uses workload identity federation: the task role's AWS identity is exchanged for a short-lived GCP token. |
| Data access | BigQuery service account with read access only to authorized views. Row-access policies by brand, policy tags on PII columns, aggregation thresholds, `maximum_bytes_billed` on every job. | The rules the prototype enforces in code are enforced again inside the warehouse. A firewall bug cannot leak data. |
| Model access | Gemini through Vertex AI (paid tier, regional endpoint) | Enterprise data terms (prompts not used for training), higher quotas, an SLA. |
| Observability | OpenTelemetry SDK → collector → CloudWatch / X-Ray. Trace records → Kinesis Firehose → S3 (Parquet) → Athena. | Live operations dashboards and alarms, plus a cheap queryable archive for evaluation and the learning loop. |
| Batch jobs | ECS tasks on EventBridge schedules | The nightly golden-candidate export, the evaluation run, and re-embedding the golden bucket after a merge. |
| Delivery | IaC (CDK or Terraform) and a CI pipeline: unit tests → offline evaluation (fakes) → deploy to staging → live evaluation → production | The live evaluation is a release gate for prompt and model changes (see §4). |

### 2.2 Request flow (analysis question)

1. **Authenticate.** The browser authenticates with the corporate IdP through Cognito and opens a WebSocket with the JWT. API Gateway validates the token. The agent resolves the user's brands from the access table; they are never taken from the message.
2. **Guard.** Deterministic input checks (injection patterns, personal-data requests, SQL writes, size). This costs no tokens.
3. **Plan.** One model call returns a structured plan: intent, standalone question and 1–3 SQL queries. Its context is:
   - the schema and the business glossary (approved metric, period and dimension definitions);
   - the top-2 golden trios by embedding similarity;
   - the user's preferences;
   - recent history.
4. **Execute.** Each query passes through the SQL firewall:
   - parse;
   - policy checks;
   - rewrite with a PII-free `users` projection and brand-scoped subqueries.

   Then a BigQuery dry run (cost check), then execution with a bytes-billed cap.
5. **Result guard.** Drops PII columns, suppresses groups under 5 customers and masks PII-looking strings. **Only this output reaches the model.**
6. **Repair** (only if needed). One model call fixes all failing or empty queries at once. At most 2 rounds, and none once the per-question budget is spent.
7. **Answer.** One model call with the persona, the user's preferences and the approved report structure. The model writes the narrative; result tables, totals and shares are filled in by code from the guarded rows. Every large figure in the text is checked against the results, and an unsupported one gets one correction call.
8. **Finalize.** PII scrub of the text, history update, auto-save if it was a report. The trace is emitted with node timings, model calls, cost, queries and safety events.

### 2.3 Deletion flow (high-stakes action)

1. The planner may only *propose* a selection (scope: last / conversation / matching / all / ids).
2. The `reports` node resolves it to the exact list of the caller's own reports.
3. `confirm_delete` pauses the graph with `interrupt()` and the client shows the list.
4. Only the exact phrase `delete N` deletes those ids, inside a transaction that also writes the audit row. Anything else cancels.
5. The model never holds a delete capability.

### 2.4 Where data is stored and how it is handled

Company data stays in BigQuery and is never copied to AWS. Only query results
that passed the result guard leave the warehouse, and they are kept only as
long as the table below says. All AWS stores are encrypted with KMS keys and
reached through VPC endpoints.

| Data | Stored in | Customer personal data? | Kept for | Who can read it |
|---|---|---|---|---|
| Orders, order items, products, customers (source data) | BigQuery (GCP). Not copied. | Yes, in the source tables. The agent reads only authorized views without names, emails, addresses or coordinates; policy tags block those columns. | Owned by the data platform, not by this system | The agent's service account, read-only, row-filtered to the caller's brands |
| Query results | Memory of the agent task during the turn, then in the conversation checkpoint | No. Personal columns removed, groups under 5 customers suppressed, personal-looking strings masked before the model sees them | The turn, then as long as the checkpoint | The agent; the model receives them in the prompt |
| Prompts and model responses | Sent to Gemini on Vertex AI over HTTPS | No (only guarded results and scrubbed text) | Not used for training (Vertex AI enterprise terms) | Not stored by this system beyond the trace fields below |
| Conversations (messages, plan, guarded results) | Aurora PostgreSQL, LangGraph checkpoint tables | No | 30 days after the last message, then purged by a scheduled job | The user's own session only |
| Saved reports (title, question, text, SQL) | Aurora PostgreSQL, `reports` | No | Until the author deletes them: hard delete, and the report's key is destroyed, so copies in backups can never be read (§3) | The author only (`WHERE author_id = :caller`) |
| Deletion audit | Aurora PostgreSQL, `deletion_audit` | No: user id, report ids, count and time; no report content | As long as audit records are kept by policy (e.g. 1 year) | Administrators |
| User preferences ("memory") | DynamoDB, one item per user | No. Screened on save and capped in number | Until the user removes them (`/forget`) or leaves the company | That user's turns only |
| Brand access table | DynamoDB, filled from identity-provider groups | User ids and brands only | While the user is active | The agent (read); identity administrators (write) |
| Traces and ratings (question, recent conversation, the model's plan, full answer, SQL, columns, row counts, timings, model calls, cost, safety events; prompts and raw model outputs only when recording is on) | CloudWatch / X-Ray for operations; S3 (Parquet) for analysis via Athena | No: every text scrubbed before writing. No result rows, except guarded results inside recorded prompts | 30 days in CloudWatch; 13 months in S3 (lifecycle rule), enough for year-on-year quality comparisons. Recorded prompts: a separate S3 prefix kept 30 days, switched on per environment or for sampled turns | Operations and analytics team (IAM roles) |
| Golden bucket and glossary | Git (review by pull request), published to S3; embeddings in pgvector (Aurora) | No. Every trio passes the SQL firewall in CI. | Versioned in Git | Agent (read); analysts (write, by pull request) |
| Persona | AWS AppConfig, every version kept | No | All versions | Agent (read); persona editor (write, through the quality gate) |
| Evaluation results | S3 | No | 13 months | Engineering |
| Model credentials | Secrets Manager. GCP access has no stored key (workload identity federation). | No | Rotated | The agent's task role |
| Chart images (extension, §2.5) | S3, `charts/` prefix | No: rendered only from guarded results | 30 days (lifecycle rule) | The requesting user, through pre-signed links that expire in 15 minutes |

### 2.5 Extensions: charts, e-mail, web search

A new capability is a new node in the agent graph (TECHNICAL §1). It inherits
the firewall, the result guard, the output scrub, the budget and tracing,
because those sit around every node. The three examples in the requirements
need these services:

```mermaid
flowchart LR
    AG[Agent service<br/>ECS Fargate] -- guarded rows --> CH[chart node<br/>renders PNG in the task]
    CH --> S3C[(S3 charts/<br/>pre-signed links)]
    AG -- confirmed send --> SES[Amazon SES<br/>company domain only]
    SES --> MAIL[Recipients from the<br/>company directory]
    AG -- NAT + allow-list --> WS[Web search API]
    WS -- untrusted text --> AG
```

| Capability | Services | How it works | Safety and cost rules |
|---|---|---|---|
| Charts | Rendering library in the agent container (e.g. Vega-Lite / Matplotlib); S3 for the images | The planner (or a saved preference) asks for a chart; code draws it from the guarded result rows, stores the PNG in S3 and returns a pre-signed link over the WebSocket. No extra model call. | A chart can only show rows that already passed the result guard. Images expire with the S3 lifecycle rule. |
| Sending a report by e-mail | Amazon SES (verified company domain); the directory (Cognito / identity provider) for recipients; the `reports` table | A `send_report` node takes a saved report, resolves the recipients, then pauses with `interrupt()` showing recipients and report, like the delete confirmation. Only an explicit confirmation sends it, and the node writes a `send_audit` row (sender, recipients, report id, time). | Recipients come from the company directory, never from free text, and only inside the company domain. The report text is the already scrubbed version. A recipient sees only what the sender saw, so a brand manager cannot e-mail another brand's figures. |
| Web search for trends | A web search API (e.g. Google Programmable Search or Bing Web Search) behind NAT; its key in Secrets Manager | A `web_search` node runs when the planner asks for external context. It returns titles, snippets and links, which the answer step receives as a separate, labelled block and cites. | Web text is untrusted: screened like a user message, never mixed with warehouse figures, never able to call tools. Company data is never sent in a search query (the query is checked for figures and customer attributes). The search API host is added to the egress allow-list; searches count toward the per-question budget. |

Each extension is switched on per environment in configuration, has its own
evaluation cases (e.g. "a chart never shows a suppressed group", "e-mail never
goes outside the domain") and its own trace fields.

## 3. Non-functional design

### Latency

| Typical turn | Time |
|---|---|
| Model calls (plan + answer) | 2 × 2–6 s |
| BigQuery dry run + execution | 1–3 s per query |
| **Simple question, total** | **4–9 s** measured for most questions; 20–35 s with a repair round or a free-tier quota wait (10–30 s target) |
| Report | one longer answer call, on the reasoning model when its quota allows (1–2 min target); 25–36 s on the reasoning model in the latest evaluation run, 8–13 s when it falls back to the primary model; 82 s in an earlier run that included a 504 retry |

Measures that keep it there:

- one repair call fixes all queries at once;
- all queries are planned in one call;
- golden examples raise first-try SQL success;
- streaming hides most of the wait.

### Cost

Measured over the evaluation set at paid-tier list prices: **$0.002–0.005 per question**.

- Almost all of it is model tokens.
- Queries scan about 10 MB on this dataset, which is negligible in BigQuery.
- On production-sized tables `maximum_bytes_billed` caps every query, and the dry run prices it before it runs.

That is more than two orders of magnitude under the $1 ceiling. The ceiling is still enforced per question across model and warehouse spend, because a looping repair or a huge scan is exactly the failure that makes costs explode.

### Availability and resilience

| Layer | Mechanism |
|---|---|
| Model provider | Client-side rate limiter (per-minute wait, per-day switch); per-model circuit breakers; retries with backoff that honour the provider's `retryDelay`; a timeout skips straight to the next model; fallback chain primary → fallback model |
| BigQuery | Retries for transient errors and a circuit breaker |
| Agent nodes | Every node degrades to a clear message instead of an exception |
| Service | Fargate tasks across 2 AZs; Aurora Multi-AZ |

### Security

- Least-privilege task role; private subnets with VPC endpoints for AWS services.
- Egress only to allow-listed domains, via NAT and Network Firewall: Google APIs today; the web search API when that extension is on (§2.5). E-mail goes through the SES SMTP interface over a VPC endpoint, not the internet.
- KMS encryption everywhere.
- CloudTrail for the control plane; `deletion_audit` for report deletions.

### Data protection on delete

Report deletion is a hard delete with no recovery window (confirmed
requirement). Deleting the database row is not enough on its own: Aurora
point-in-time-recovery backups and snapshots would still hold the report for
their retention period. Reports are therefore **crypto-shredded**:

- Each report's title, question, text and SQL are encrypted (AES-256-GCM) with
  a data key of its own, generated by AWS KMS under a customer-managed key.
- The wrapped data key is stored **outside Aurora**, in a DynamoDB
  `report_keys` table with point-in-time recovery and backups switched off.
- Delete removes the key item first, then the Aurora row, and writes the
  audit row. Once the key is gone, the ciphertext left in any backup, snapshot
  or replica can never be decrypted, so the report is unrecoverable at once.
  If the Aurora step fails, the row is already unreadable and a cleanup job
  removes it.
- No other store keeps a report's text: traces record only the report id for
  a turn that produced or saved a report (the prototype does the same).
- Listing reports decrypts their titles: one KMS call per report (at most 100
  listed), cached for the request.

The one remaining copy is the conversation itself: the checkpoint keeps the
messages, including the report text, as context for follow-up questions, and
is purged 30 days after the last message (§2.4).

## 4. Quality loop

```mermaid
flowchart LR
    T[Every turn<br/>trace + optional /rate] --> S3[(Trace archive)]
    S3 --> C[Nightly: candidates from<br/>up-voted, successful answers]
    C --> R{Analyst review<br/>pull request}
    R -- approved --> G[(Golden bucket)]
    G --> V[Validate: firewall + dry run<br/>+ execute, in CI]
    V --> I[Re-embed, publish index]
    I --> P[Planner retrieval]
    G --> EV[Evaluation set<br/>reference answers]
    EV --> GATE{Release gate for prompt,<br/>model and glossary changes}
    D[(Down-votes, failed<br/>and degraded turns)] --> EV
    S3 --> D
```

- **User level:** each user's saved preferences shape later answers immediately (screened, capped, per user).
- **System level:** up-voted answers become golden candidates; analysts approve them; the planner then reuses the approved SQL. Down-voted and failed turns become new evaluation cases.
- **Release gate:** the evaluation harness runs the agent over the case set and scores it against the approved trios' live results. A change to the prompts, models or glossary that lowers accuracy or fails any safety case does not ship. Weekly tone edits are not held for this run: they go live through the automated persona gate, with no developer step.

## 5. Prototype vs production

| Concern | Prototype (this repo) | Production |
|---|---|---|
| UI | Rich CLI (`python -m retail_agent`) | Web chat / Teams app over WebSocket |
| Identity | `--user` flag + `config/users.yaml` | Cognito + IdP groups + DynamoDB access table |
| Checkpoints | `MemorySaver` (in process) | Aurora PostgreSQL checkpointer |
| Reports | SQLite (`secure_delete`), `var/reports.db` | Aurora PostgreSQL |
| User memory | JSON per user, `var/memory/` | DynamoDB |
| Quota counters | JSON file, `var/llm_quota.json` | DynamoDB / ElastiCache |
| Golden index | YAML + on-disk embedding cache | YAML in Git → S3 + pgvector |
| Persona | `config/persona.yaml` + `persona_gate` CLI | AppConfig + validator Lambda |
| Traces | JSONL, `var/traces/` + `/stats` | OpenTelemetry → CloudWatch/X-Ray; Firehose → S3 → Athena |
| Data policy | SQL firewall + result guard in code | Same, **plus** authorized views, row-access policies, policy tags, aggregation thresholds in BigQuery |
| Models | Gemini Developer API, free tier | Gemini on Vertex AI, paid tier |
| Evaluation | `python -m retail_agent.evaluation` | Same harness as a CI stage against staging |
