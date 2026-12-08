# Confirmed requirements and assumptions

Decisions agreed with the client's project management before implementation.
Each item lists the decision and where it shows up in the system.

| # | Topic | Decision | Implemented in |
|---|-------|----------|----------------|
| 1 | Data access | **Brand** is the only access dimension. Each manager owns one or more brands and sees only those; the CEO sees everything. The manager→brand mapping is not in the dataset, so it is modelled as an access table (`config/users.yaml` in the prototype, an identity-provider group mapping + access table in production). | SQL firewall injects a brand filter into every query |
| 2 | PII | Never shown: first/last name, email, street address, postal code, exact coordinates. City, state, country, age, gender and traffic source may appear **only in aggregates**. Groups smaller than a minimum size (default **5**, configurable) are suppressed. PII must **never reach the LLM**: masking happens before data is sent to the model, not only in the final answer. | SQL firewall (column block + aggregate-only rule), result-set guard before the LLM, output scrubber as last line of defence |
| 3 | Report deletion | **Hard delete**, no recovery window. Strict confirmation flow that shows the exact list of reports first. Only the author can see or delete a report. | Saved-reports store + confirmation interrupt in the agent graph |
| 4 | Golden knowledge | No real trios exist. The format is ours to define; a small sample set is seeded. The design covers how the set grows over time and how relevant trios are retrieved per question. | `data/golden_trios/`, retrieval node, design doc |
| 5 | Latency & cost | Simple questions: 10–30 s. Long reports: 1–2 min. Budget ceiling **$1 per question**, configurable. | `config/settings.yaml` (`budget`). The prototype enforces both a token budget and the $1 ceiling per question (`agent/graph.py`). Measured latency and cost are in [TECHNICAL.md §10](TECHNICAL.md#10-latency-and-cost). |
| 6 | Cloud | **AWS preferred** for hosting; model calls go to Gemini; data stays in BigQuery. Self-contained app (no existing Kubernetes or CI/CD), no region preference. | Production architecture |
| 7 | Tone updates | One non-developer changes the tone weekly, without editing code or redeploying. Changes pass an **automated quality gate** before going live; no manual approval. | Persona config + validation gate |
