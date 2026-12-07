"""Schema description given to the model when it writes SQL.

Column lists come from BigQuery (cached on disk so startup needs no API
call), with PII columns removed: the model cannot select what it has never
heard of. Technical semantics that a schema cannot express (join keys,
status values, date handling) are written by hand below; business
definitions (what counts as revenue, default periods, age bands) come from
the glossary in `config/metrics.yaml` (see `retail_agent.glossary`).
"""

from __future__ import annotations

import json
import logging

from retail_agent.config import Settings, get_settings
from retail_agent.tools.bigquery import BigQueryClient

log = logging.getLogger(__name__)

BUSINESS_NOTES = """\
Data notes (read carefully):
- order_items.status / orders.status values: 'Processing', 'Shipped', 'Complete', 'Cancelled', 'Returned'.
- order_items is the grain for sales; join products ON products.id = order_items.product_id,
  orders ON orders.order_id = order_items.order_id, users ON users.id = order_items.user_id.
- products.department: 'Men' | 'Women'. products.brand and products.category are free text
  (e.g. category 'Jeans', 'Outerwear & Coats', 'Tops & Tees'; brand "Levi's", 'Calvin Klein').
- BigQuery string literals: write values containing an apostrophe in double quotes ("Levi's").
  Never double the apostrophe ('Levi''s' is a syntax error in BigQuery).
- users.traffic_source: 'Search', 'Organic', 'Facebook', 'Email', 'Display'.
- users.country uses local spellings for some values (e.g. 'Brasil').
- users.state is the region/state within the country.
- Data spans 2019 to today and is refreshed daily; the current month is incomplete.
- All timestamps are UTC (TIMESTAMP type): use DATE(created_at), DATE_TRUNC(DATE(created_at), MONTH),
  EXTRACT(YEAR FROM created_at).
- Month/quarter/year arithmetic only works on DATE: DATE_SUB(CURRENT_DATE(), INTERVAL 1 MONTH),
  DATE_TRUNC(CURRENT_DATE(), MONTH). TIMESTAMP_SUB/TIMESTAMP_ADD reject MONTH, QUARTER and YEAR.
  Example "last month": DATE(created_at) >= DATE_TRUNC(DATE_SUB(CURRENT_DATE(), INTERVAL 1 MONTH), MONTH)
  AND DATE(created_at) < DATE_TRUNC(CURRENT_DATE(), MONTH).
- Customer-level questions must aggregate (counts, sums, averages). Never list individual people.
"""


def _cache_path(settings: Settings):
    return settings.state_dir / "schema_cache.json"


def load_schema(bq: BigQueryClient, settings: Settings | None = None) -> dict[str, list[dict]]:
    settings = settings or get_settings()
    path = _cache_path(settings)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - corrupt cache -> rebuild
            log.warning("schema cache unreadable, rebuilding")
    schema = {t: bq.table_schema(t) for t in settings.bigquery.allowed_tables}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return schema


def schema_prompt(schema: dict[str, list[dict]], settings: Settings | None = None) -> str:
    """Render tables as `table(col TYPE, ...)`, omitting PII columns."""
    settings = settings or get_settings()
    ds = settings.bigquery.dataset
    lines = [f"Dataset: `{ds}` (always use fully-qualified names, e.g. `{ds}.orders`)", "Tables:"]
    for table, cols in schema.items():
        visible = [
            f"{c['name']} {c['type']}"
            for c in cols
            if f"{table}.{c['name']}".lower() not in settings.pii_columns
        ]
        lines.append(f"- {table}({', '.join(visible)})")
    text = "\n".join(lines) + "\n\n" + BUSINESS_NOTES
    if settings.glossary_file is not None:
        from retail_agent.glossary import load_glossary

        glossary = load_glossary(settings.glossary_file).as_prompt()
        if glossary:
            text += "\n" + glossary + "\n"
    return text
