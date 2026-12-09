"""Resilience building blocks: client-side rate limiting, circuit breakers and
error classification for model calls.

Why client-side rate limiting: provider quotas are per minute (RPM) and per
day (RPD). Hitting them returns 429 errors that cost latency and, on the free
tier, can lock a model for the rest of the day. Counting our own requests lets
the agent react *before* the provider refuses:
  * per-minute limit reached -> wait for the next free slot (seconds), or use
    a model whose bucket is free right now;
  * per-day limit reached    -> waiting is pointless: switch model until the
    quota resets at midnight Pacific time (approximated here as UTC midnight).

Day counters are persisted to disk so restarting the CLI does not "forget"
that a model's daily quota is spent. In production the counters would live in
a shared store (e.g. DynamoDB / ElastiCache) so all instances see one budget.

All classes take injectable `clock` / `sleep` functions so tests run instantly.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

log = logging.getLogger(__name__)

Clock = Callable[[], float]


class QuotaExhausted(Exception):
    """The model cannot be used now (daily quota spent, or the wait for a
    per-minute slot is longer than the caller is willing to wait)."""


def _utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()


class RateLimiter:
    def __init__(self, limits: dict[str, dict[str, int]], state_file: Path | None = None,
                 clock: Clock = time.time, sleep: Callable[[float], None] = time.sleep) -> None:
        self.limits = limits
        self.state_file = state_file
        self.clock, self.sleep = clock, sleep
        self._lock = threading.Lock()
        self._minute: dict[str, deque[float]] = defaultdict(deque)
        self._day, self._day_counts, self._exhausted = _utc_day(clock()), {}, set()
        self._load()

    # -- persistence -------------------------------------------------------
    def _load(self) -> None:
        if not self.state_file or not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - a corrupt counter file must not stop the agent
            log.warning("rate_limiter.state_unreadable %s", self.state_file)
            return
        if data.get("day") == self._day:
            self._day_counts = {k: int(v) for k, v in data.get("counts", {}).items()}
            self._exhausted = set(data.get("exhausted", []))

    def _save(self) -> None:
        if not self.state_file:
            return
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps(
                {"day": self._day, "counts": self._day_counts, "exhausted": sorted(self._exhausted)}),
                encoding="utf-8")
        except OSError as exc:
            log.warning("rate_limiter.state_not_saved %s", exc)

    def _roll_day(self, now: float) -> None:
        day = _utc_day(now)
        if day != self._day:
            self._day, self._day_counts, self._exhausted = day, {}, set()

    # -- queries -----------------------------------------------------------
    def wait_time(self, model: str) -> float:
        """Seconds until `model` may be called; `inf` if its daily quota is spent.
        Models without configured limits are never throttled."""
        with self._lock:
            now = self.clock()
            self._roll_day(now)
            lim = self.limits.get(model)
            if model in self._exhausted:
                return float("inf")
            if not lim:
                return 0.0
            if self._day_counts.get(model, 0) >= lim.get("rpd", 10**9):
                return float("inf")
            window = self._minute[model]
            while window and now - window[0] >= 60:
                window.popleft()
            if len(window) < lim.get("rpm", 10**9):
                return 0.0
            return 60 - (now - window[0]) + 0.05

    def used_today(self, model: str) -> int:
        with self._lock:
            self._roll_day(self.clock())
            return self._day_counts.get(model, 0)

    # -- updates -----------------------------------------------------------
    def acquire(self, model: str, max_wait_s: float) -> float:
        """Reserve one request slot, waiting up to `max_wait_s` for a per-minute
        slot. Returns seconds waited; raises QuotaExhausted otherwise."""
        waited = 0.0
        while True:
            wait = self.wait_time(model)
            if wait == 0:
                break
            if wait == float("inf"):
                raise QuotaExhausted(f"{model}: daily quota used up")
            if waited + wait > max_wait_s:
                raise QuotaExhausted(f"{model}: next slot in {wait:.0f}s")
            log.info("rate_limiter.wait model=%s seconds=%.1f", model, wait)
            self.sleep(wait)
            waited += wait
        with self._lock:
            now = self.clock()
            self._roll_day(now)
            self._minute[model].append(now)
            self._day_counts[model] = self._day_counts.get(model, 0) + 1
            self._save()
        return waited

    def mark_exhausted(self, model: str) -> None:
        """The provider says the daily quota is spent (even if our count disagrees)."""
        with self._lock:
            self._roll_day(self.clock())
            self._exhausted.add(model)
            self._save()
        log.warning("rate_limiter.daily_quota_exhausted model=%s", model)


class CircuitBreaker:
    """Stops calling a dependency that keeps failing.

    closed    -> normal; `failure_threshold` consecutive failures open it.
    open      -> calls are refused for `cooldown_s` (fail fast, use a fallback).
    half-open -> after the cooldown one trial call is let through; success
                 closes the breaker, failure opens it again.
    """

    def __init__(self, name: str, failure_threshold: int = 3, cooldown_s: float = 60,
                 clock: Clock = time.monotonic) -> None:
        self.name, self.threshold, self.cooldown, self.clock = name, failure_threshold, cooldown_s, clock
        self.failures = 0
        self.opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.cooldown else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def success(self) -> None:
        with self._lock:
            if self.opened_at is not None:
                log.info("circuit.closed name=%s", self.name)
            self.failures, self.opened_at = 0, None

    def failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.opened_at is not None or self.failures >= self.threshold:
                if self.opened_at is None or self.clock() - self.opened_at >= self.cooldown:
                    log.warning("circuit.opened name=%s failures=%s", self.name, self.failures)
                self.opened_at = self.clock()


# ---------------------------------------------------------------------------
# Model-call error classification
# ---------------------------------------------------------------------------


class ErrorKind(str, Enum):
    TRANSIENT = "transient"      # retry the same model after a short backoff
    DAILY_QUOTA = "daily_quota"  # switch model for the rest of the day
    MODEL = "model"              # this model can't serve the request -> next model, no retry
    TIMEOUT = "timeout"          # the model was too slow; retrying would cost another full
                                 # timeout, so move to the next (faster) model instead


@dataclass(frozen=True)
class ClassifiedError:
    kind: ErrorKind
    retry_after_s: float | None = None


_RETRY_DELAY = re.compile(r"retry(?:Delay|[ _-]in)['\"]?\s*[:=]?\s*['\"]?([\d.]+)\s*s", re.IGNORECASE)
_DAILY = re.compile(r"per\s*day|PerDay|daily", re.IGNORECASE)


def classify_llm_error(exc: Exception) -> ClassifiedError:
    """Works on google-genai APIError (has `.code`) and generic network errors,
    without importing the SDK."""
    code = getattr(exc, "code", None)
    msg = str(exc)
    if code == 429 or "RESOURCE_EXHAUSTED" in msg:
        if _DAILY.search(msg):
            return ClassifiedError(ErrorKind.DAILY_QUOTA)
        m = _RETRY_DELAY.search(msg)
        return ClassifiedError(ErrorKind.TRANSIENT, float(m.group(1)) if m else None)
    if code in (408, 504) or "DEADLINE_EXCEEDED" in msg:
        return ClassifiedError(ErrorKind.TIMEOUT)
    if isinstance(code, int):
        return ClassifiedError(ErrorKind.TRANSIENT if code in (500, 502, 503) else ErrorKind.MODEL)
    if isinstance(exc, TimeoutError) or type(exc).__name__ in ("TimeoutException", "ReadTimeout"):
        return ClassifiedError(ErrorKind.TIMEOUT)
    if isinstance(exc, ConnectionError) or type(exc).__name__ in (
        "ConnectError", "ConnectTimeout", "RemoteProtocolError",
    ):
        return ClassifiedError(ErrorKind.TRANSIENT)
    # Invalid structured output, unexpected SDK errors: try another model.
    return ClassifiedError(ErrorKind.MODEL)
