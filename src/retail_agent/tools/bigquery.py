"""Guarded BigQuery access.

Extends the plain runner in `bq_client.py` with what production use needs:
  * dry-run before execution (validates syntax + estimates cost for free)
  * a hard `maximum_bytes_billed` cap enforced by BigQuery itself
  * job timeouts and a row cap on results
  * errors classified into categories the agent can react to
    (fix the SQL vs. retry later vs. give up)

The client is created lazily so the CLI can start (and answer schema or
report questions) even when GCP credentials are missing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd

from retail_agent.config import BigQuerySettings, Settings, get_settings

log = logging.getLogger(__name__)


class QueryErrorKind(str, Enum):
    SYNTAX = "syntax"            # invalid SQL / unknown column -> LLM should fix
    TOO_EXPENSIVE = "too_expensive"  # would scan more than the cap -> LLM should narrow
    TRANSIENT = "transient"      # 5xx / timeout / rate limit -> retry later
    AUTH = "auth"                # credentials / permissions -> give up, tell operator
    POLICY = "policy"            # blocked by the SQL firewall -> LLM should rewrite within policy
    FORBIDDEN = "forbidden"      # user has no access at all -> give up, tell the user
    UNKNOWN = "unknown"


class QueryError(Exception):
    def __init__(self, kind: QueryErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message

    @property
    def fixable_by_llm(self) -> bool:
        return self.kind in (QueryErrorKind.SYNTAX, QueryErrorKind.TOO_EXPENSIVE, QueryErrorKind.POLICY)


@dataclass
class QueryResult:
    df: pd.DataFrame
    bytes_processed: int
    truncated: bool  # True if more rows existed than max_result_rows

    @property
    def is_empty(self) -> bool:
        return self.df.empty


def _classify(exc: Exception) -> QueryError:
    """Map google-cloud exceptions onto QueryErrorKind without importing
    google.api_core at module load (keeps tests offline-friendly)."""
    from google.api_core import exceptions as gexc  # local import

    msg = str(getattr(exc, "message", None) or exc)
    if isinstance(exc, (gexc.Unauthorized, gexc.Forbidden)) and "bytes billed" not in msg.lower():
        return QueryError(QueryErrorKind.AUTH, msg)
    if "bytesBilledLimitExceeded" in msg or "bytes billed" in msg.lower():
        return QueryError(QueryErrorKind.TOO_EXPENSIVE, msg)
    if isinstance(exc, gexc.BadRequest):
        return QueryError(QueryErrorKind.SYNTAX, msg)
    if isinstance(
        exc,
        (gexc.TooManyRequests, gexc.InternalServerError, gexc.ServiceUnavailable,
         gexc.GatewayTimeout, gexc.DeadlineExceeded, TimeoutError),
    ):
        return QueryError(QueryErrorKind.TRANSIENT, msg)
    return QueryError(QueryErrorKind.UNKNOWN, msg)


class BigQueryClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._cfg: BigQuerySettings = self._settings.bigquery
        self._client = None
        self._schema_cache: dict[str, list[dict[str, Any]]] = {}

    # -- connection -------------------------------------------------------
    @property
    def client(self):
        if self._client is None:
            from google.cloud import bigquery

            try:
                self._client = bigquery.Client(project=self._settings.gcp_project_id)
            except Exception as exc:  # noqa: BLE001
                raise QueryError(QueryErrorKind.AUTH, f"Cannot create BigQuery client: {exc}") from exc
        return self._client

    def _job_config(self, dry_run: bool):
        from google.cloud import bigquery

        return bigquery.QueryJobConfig(
            dry_run=dry_run,
            use_query_cache=True,
            maximum_bytes_billed=self._cfg.max_bytes_billed,
            labels={"app": "retail-insights-agent"},
        )

    # -- public API -------------------------------------------------------
    def dry_run(self, sql: str) -> int:
        """Validate SQL and return estimated bytes scanned. Costs nothing."""
        try:
            job = self.client.query(sql, job_config=self._job_config(dry_run=True))
            est = int(job.total_bytes_processed or 0)
        except QueryError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _classify(exc) from exc
        if est > self._cfg.max_bytes_billed:
            raise QueryError(
                QueryErrorKind.TOO_EXPENSIVE,
                f"Query would scan {est / 1e9:.2f} GB, above the "
                f"{self._cfg.max_bytes_billed / 1e9:.2f} GB limit. Aggregate or filter more.",
            )
        return est

    def execute(self, sql: str) -> QueryResult:
        try:
            job = self.client.query(sql, job_config=self._job_config(dry_run=False))
            rows = job.result(
                timeout=self._cfg.query_timeout_s,
                max_results=self._cfg.max_result_rows + 1,
            )
            df = rows.to_dataframe()
        except QueryError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise _classify(exc) from exc

        truncated = len(df) > self._cfg.max_result_rows
        if truncated:
            df = df.head(self._cfg.max_result_rows)
        log.info("bq.execute rows=%d bytes=%s", len(df), job.total_bytes_processed)
        return QueryResult(df=df, bytes_processed=int(job.total_bytes_processed or 0), truncated=truncated)

    def table_schema(self, table: str) -> list[dict[str, Any]]:
        table = table.lower()
        if table not in self._cfg.allowed_tables:
            raise ValueError(f"Table '{table}' is not available.")
        if table not in self._schema_cache:
            try:
                t = self.client.get_table(f"{self._cfg.dataset}.{table}")
            except QueryError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise _classify(exc) from exc
            self._schema_cache[table] = [
                {"name": f.name, "type": f.field_type, "description": f.description or ""}
                for f in t.schema
            ]
        return self._schema_cache[table]
