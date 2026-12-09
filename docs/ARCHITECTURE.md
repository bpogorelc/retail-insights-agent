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
| Models are Gemini | Called from AWS over HTTPS. In production through Vertex AI (enterprise data terms, regional endpoint, no training on prompts). |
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
| Saved reports | Aurora PostgreSQL: `reports` + `deletion_audit` tables | Author-only queries (`WHERE author_id = :caller`), transactional hard delete and an audit row in the same transaction. |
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
7. **Answer.** One model call with the persona, the user's preferences and the approved report structure.
8. **Finalize.** PII scrub of the text, history update, auto-save if it was a report. The trace is emitted with node timings, model calls, cost, queries and safety events.

### 2.3 Deletion flow (high-stakes action)

1. The planner may only *propose* a selection (scope: last / conversation / matching / all / ids).
2. The `reports` node resolves it to the exact list of the caller's own reports.
3. `confirm_delete` pauses the graph with `interrupt()` and the client shows the list.
4. Only the exact phrase `delete N` deletes those ids, inside a transaction that also writes the audit row. Anything else cancels.
5. The model never holds a delete capability.

## 3. Non-functional design

### Latency

| Typical turn | Time |
|---|---|
| Model calls (plan + answer) | 2 × 2–6 s |
| BigQuery dry run + execution | 1–3 s per query |
| **Simple question, total** | **4–9 s** measured for most questions; 20–35 s with a repair round or a free-tier quota wait (10–30 s target) |
| Report | one longer answer call, on the reasoning model when its quota allows (1–2 min target); 82 s measured, including a 504 retry |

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
- Egress to Google APIs only, via NAT with a domain allow-list (Network Firewall).
- KMS encryption everywhere.
- CloudTrail for the control plane; `deletion_audit` for report deletions.

### Data protection on delete

Aurora point-in-time-recovery backups keep a deleted report until the
retention window expires (configured to the minimum the business accepts,
e.g. 7 days). If deleted reports must be unrecoverable immediately, store each
report's content encrypted with a per-report data key and destroy the key on
delete (crypto-shredding).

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
