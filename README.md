# Retail Insights Agent

A conversational data-analysis agent for a retail company's executive team.
Executives ask business questions in plain language ("Why did revenue in
Texas drop last quarter?", "Create a Q1 report with action items for Q2"),
and the agent plans the analysis, runs safe SQL against BigQuery, and answers
in a style that suits each executive.

Built with **LangGraph** + **Google Gemini** + **BigQuery**
(`bigquery-public-data.thelook_ecommerce`).

> Status: work in progress. The full architecture and design documentation
> will live in `docs/`.

## Quick start

```bash
# Python 3.11+
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt -e .

cp .env.example .env            # add GOOGLE_API_KEY and GCP_PROJECT_ID
gcloud auth application-default login

python -m retail_agent --user ceo
```

Demo users and their data scopes are defined in `config/users.yaml`.
Type `/help` in the chat for available commands.

## Tests

```bash
pytest
```
