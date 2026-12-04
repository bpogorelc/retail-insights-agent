"""Guarded BigQuery access.

Extends the plain runner in `bq_client.py` with what production use needs:
  * dry-run before execution (validates syntax + estimates cost for free)
  * a hard `maximum_bytes_billed` cap enforced by BigQuery itself
  * job timeouts and a row cap on results
  * errors classified into categories the agent can react to
    (fix the SQL vs. retry later vs. give up)
  * transient errors (rate limits, 5xx) retried with exponential backoff, and
    a circuit breaker that fails fast while the warehouse is down instead of
    making every query wait for its own timeout

The client is created lazily so the CLI can start (and answer schema or
report questions) even when GCP credentials are missing.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

import pandas as pd
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from retail_agent.config import BigQuerySettings, Settings, get_settings
from retail_agent.resilience import CircuitBreaker

R = TypeVar("R")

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


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, QueryError) and exc.kind == QueryErrorKind.TRANSIENT


class BigQueryClient:
    ATTEMPTS = 3            # per call, transient errors only
    EXECUTE_ATTEMPTS = 2    # a query that timed out is unlikely to finish on a third try

    def __init__(self, settings: Settings | None = None, client=None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._settings = settings or get_settings()
        self._cfg: BigQuerySettings = self._settings.bigquery
        self._client = client
        self._sleep = sleep
        self._schema_cache: dict[str, list[dict[str, Any]]] = {}
        self.breaker = CircuitBreaker("bigquery", failure_threshold=3, cooldown_s=30)

    def _guarded(self, op: Callable[[], R], attempts: int | None = None) -> R:
        """Run `op` (which raises classified QueryErrors) with retries for
        transient errors, behind the circuit breaker."""
        if not self.breaker.allow():
            raise QueryError(QueryErrorKind.TRANSIENT,
                             "The data warehouse is temporarily unavailable (paused after repeated failures).")

        def wrapped() -> R:
            try:
                return op()
            except QueryError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise _classify(exc) from exc

        try:
            result = Retrying(
                stop=stop_after_attempt(attempts or self.ATTEMPTS),
                retry=retry_if_exception(_is_transient),
                wait=wait_exponential_jitter(initial=1, max=8),
                sleep=self._sleep,
                reraise=True,
                before_sleep=lambda st: log.info("bq.retry attempt=%s error=%s", st.attempt_number,
                                                 str(st.outcome.exception())[:150] if st.outcome else ""),
            )(wrapped)
        except QueryError as exc:
            if exc.kind == QueryErrorKind.TRANSIENT:
                self.breaker.failure()
            raise
        self.breaker.success()
        return result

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

        def op() -> int:
            job = self.client.query(sql, job_config=self._job_config(dry_run=True))
            return int(job.total_bytes_processed or 0)

        est = self._guarded(op)
        if est > self._cfg.max_bytes_billed:
            raise QueryError(
                QueryErrorKind.TOO_EXPENSIVE,
                f"Query would scan {est / 1e9:.2f} GB, above the "
                f"{self._cfg.max_bytes_billed / 1e9:.2f} GB limit. Aggregate or filter more.",
            )
        return est

    def execute(self, sql: str) -> QueryResult:
        def op():
            job = self.client.query(sql, job_config=self._job_config(dry_run=False))
            rows = job.result(
                timeout=self._cfg.query_timeout_s,
                max_results=self._cfg.max_result_rows + 1,
            )
            return job, rows.to_dataframe()

        job, df = self._guarded(op, attempts=self.EXECUTE_ATTEMPTS)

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
            t = self._guarded(lambda: self.client.get_table(f"{self._cfg.dataset}.{table}"))
            self._schema_cache[table] = [
                {"name": f.name, "type": f.field_type, "description": f.description or ""}
                for f in t.schema
            ]
        return self._schema_cache[table]
