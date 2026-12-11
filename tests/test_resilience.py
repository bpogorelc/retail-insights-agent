"""Rate limiting, retries, circuit breakers, model fallback and the
per-question budget. A fake clock makes every wait instant."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest
from google.api_core import exceptions as gexc

from retail_agent.config import get_settings
from retail_agent.llm import LLMError, LLMResponse, ModelRouter
from retail_agent.resilience import (
    CircuitBreaker,
    ErrorKind,
    QuotaExhausted,
    RateLimiter,
    classify_llm_error,
)
from retail_agent.tools.bigquery import BigQueryClient, QueryError, QueryErrorKind
from tests.test_graph import REVENUE, analysis_plan, make, run


class FakeClock:
    def __init__(self, t: float = 1_800_000_000.0):  # a fixed UTC time
        self.t = t
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


class APIError(Exception):
    """Shaped like google.genai.errors.APIError (has .code)."""

    def __init__(self, code: int, msg: str = ""):
        super().__init__(f"{code} {msg}")
        self.code = code


# ---------------------------------------------------------------- rate limiter
def test_rpm_limit_waits_for_next_slot():
    clk = FakeClock()
    rl = RateLimiter({"m": {"rpm": 2, "rpd": 100}}, clock=clk, sleep=clk.sleep)
    assert rl.acquire("m", 30) == 0
    assert rl.acquire("m", 30) == 0
    waited = rl.acquire("m", 90)
    assert 59 < waited <= 61 and rl.used_today("m") == 3


def test_rpm_wait_longer_than_allowed_raises():
    clk = FakeClock()
    rl = RateLimiter({"m": {"rpm": 1, "rpd": 100}}, clock=clk, sleep=clk.sleep)
    rl.acquire("m", 0)
    with pytest.raises(QuotaExhausted):
        rl.acquire("m", 5)
    assert clk.slept == []           # did not wait pointlessly


def test_rpd_limit_persists_across_restarts_and_resets_next_day(tmp_path):
    clk = FakeClock()
    f = tmp_path / "quota.json"
    rl = RateLimiter({"m": {"rpm": 100, "rpd": 2}}, state_file=f, clock=clk, sleep=clk.sleep)
    rl.acquire("m", 0)
    rl.acquire("m", 0)
    restarted = RateLimiter({"m": {"rpm": 100, "rpd": 2}}, state_file=f, clock=clk, sleep=clk.sleep)
    with pytest.raises(QuotaExhausted, match="daily"):
        restarted.acquire("m", 60)
    clk.t += 86_400
    assert restarted.acquire("m", 0) == 0


def test_unlimited_models_are_not_throttled():
    rl = RateLimiter({})
    assert rl.wait_time("anything") == 0


# ---------------------------------------------------------------- circuit breaker
def test_circuit_breaker_lifecycle():
    clk = FakeClock()
    br = CircuitBreaker("x", failure_threshold=2, cooldown_s=30, clock=clk)
    br.failure()
    assert br.allow()
    br.failure()
    assert br.state == "open" and not br.allow()
    clk.t += 31
    assert br.state == "half_open" and br.allow()
    br.failure()                      # trial call failed -> open again
    assert not br.allow()
    clk.t += 31
    br.success()
    assert br.state == "closed"


# ---------------------------------------------------------------- classification
@pytest.mark.parametrize("exc,kind,delay", [
    (APIError(429, "Quota exceeded for metric GenerateRequestsPerMinute. 'retryDelay': '12s'"), ErrorKind.TRANSIENT, 12.0),
    (APIError(429, "RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel"), ErrorKind.DAILY_QUOTA, None),
    (APIError(503, "UNAVAILABLE"), ErrorKind.TRANSIENT, None),
    (APIError(404, "model not found"), ErrorKind.MODEL, None),
    (APIError(400, "invalid argument"), ErrorKind.MODEL, None),
    (APIError(504, "DEADLINE_EXCEEDED"), ErrorKind.TIMEOUT, None),
    (TimeoutError("read timeout"), ErrorKind.TIMEOUT, None),
    (ConnectionError("connection reset"), ErrorKind.TRANSIENT, None),
    (ValueError("invalid JSON"), ErrorKind.MODEL, None),
])
def test_classify_llm_error(exc, kind, delay):
    c = classify_llm_error(exc)
    assert c.kind == kind and c.retry_after_s == delay


# ---------------------------------------------------------------- model router
S = get_settings()
P, F, R = S.llm.primary_model, S.llm.fallback_model, S.llm.reasoning_model


def router(script: dict[str, list], limits=None):
    """script: model -> list of outcomes (Exception to raise, anything else = success)."""
    clk = FakeClock()
    calls: list[str] = []

    def call(model, prompt, system, schema):
        calls.append(model)
        outcome = script.get(model, ["ok"]).pop(0) if script.get(model) else "ok"
        if isinstance(outcome, Exception):
            raise outcome
        return LLMResponse(text=outcome, parsed=None, model=model, input_tokens=1, output_tokens=1, latency_s=0)

    limiter = RateLimiter(limits or {}, clock=clk, sleep=clk.sleep)
    return ModelRouter(call, S, limiter=limiter, sleep=clk.sleep, clock=clk), calls, clk


def test_transient_error_is_retried_on_same_model():
    r, calls, clk = router({P: [APIError(503), "ok"]})
    resp = r.generate("q")
    assert calls == [P, P] and resp.model == P and resp.retries == 1
    assert 1 <= clk.slept[0] <= 1.5              # exponential backoff with jitter


def test_provider_retry_delay_is_honoured():
    r, calls, clk = router({P: [APIError(429, "per minute 'retryDelay': '7s'"), "ok"]})
    r.generate("q")
    assert clk.slept == [7.0]


def test_daily_quota_switches_model_and_is_remembered():
    r, calls, _ = router({P: [APIError(429, "GenerateRequestsPerDayPerProjectPerModel")]})
    assert r.generate("q").model == F
    calls.clear()
    assert r.generate("q").model == F and calls == [F]   # primary not even tried again


def test_unavailable_reasoning_model_degrades_to_primary_without_retries():
    r, calls, _ = router({R: [APIError(404, "not found")]})
    resp = r.generate("q", model=R)
    assert calls == [R, P] and resp.model == P and resp.fallbacks == 1


def test_slow_reasoning_model_falls_back_after_one_timeout():
    # Regression: a 504 on the report model was retried on the same model, so two
    # 60 s timeouts pushed a report past its 2-minute target.
    r, calls, clk = router({R: [APIError(504, "DEADLINE_EXCEEDED"), "ok"]})
    resp = r.generate("q", model=R)
    assert calls == [R, P] and resp.model == P and resp.fallbacks == 1 and clk.slept == []


def test_full_minute_bucket_uses_fallback_instead_of_waiting():
    r, calls, clk = router({}, limits={P: {"rpm": 1, "rpd": 100}, F: {"rpm": 10, "rpd": 100}})
    r.generate("q")
    r.generate("q")
    assert calls == [P, F] and clk.slept == []


def test_circuit_opens_after_repeated_failures():
    boom = [APIError(500)] * 20
    r, calls, _ = router({P: list(boom)})
    for _ in range(S.llm.breaker_failures):
        assert r.generate("q").model == F
    calls.clear()
    r.generate("q")
    assert calls == [F]                            # primary skipped while its breaker is open


def test_all_models_failing_raises_llm_error():
    r, _, _ = router({P: [APIError(400)], F: [APIError(400)]})
    with pytest.raises(LLMError):
        r.generate("q")


# ---------------------------------------------------------------- budget in the graph
def _settings(**llm_changes):
    s = get_settings()
    return dataclasses.replace(s, llm=dataclasses.replace(s.llm, **llm_changes))


def test_token_budget_skips_repair():
    bad = QueryError(QueryErrorKind.SYNTAX, "boom")
    g, llm, wh = make([analysis_plan("SELECT x")], {"SELECT x": bad},
                      settings=_settings(max_tokens_per_turn=10))
    out = run(g, "q")
    assert len(llm.calls) == 1 and len(wh.executed) == 1   # no repair round paid for
    assert "couldn't answer" in out["answer"]


def test_cost_budget_degrades_answer_to_raw_figures():
    s = dataclasses.replace(_settings(pricing={"fake": {"input": 100_000, "output": 0}}),
                            max_cost_usd_per_question=0.5)
    g, llm, wh = make([analysis_plan("SELECT revenue")], {"revenue": REVENUE}, settings=s)
    out = run(g, "q")
    assert len(llm.calls) == 1                              # answer call not made
    assert "cost budget" in out["answer"] and "$1,200.00" in out["answer"]
    assert "budget_exceeded" in out["security_events"]
    assert out["usage"]["cost_usd"] == pytest.approx(1.0)


def test_usage_reported_per_turn():
    g, _, _ = make([analysis_plan("SELECT revenue"), "ok"], {"revenue": REVENUE})
    u = run(g, "q")["usage"]
    assert u["tokens"] == 30 and u["bytes_scanned"] == 1000 and u["cost_usd"] >= 0


# ---------------------------------------------------------------- BigQuery
class FakeJob:
    total_bytes_processed = 10

    def result(self, **_):
        class Rows:
            def to_dataframe(self):
                return pd.DataFrame({"n": [1]})
        return Rows()


class FlakyBQ:
    def __init__(self, failures: int):
        self.failures, self.calls = failures, 0

    def query(self, sql, job_config=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise gexc.ServiceUnavailable("backend error")
        return FakeJob()


def test_bigquery_transient_errors_are_retried():
    fake = FlakyBQ(failures=1)
    bq = BigQueryClient(S, client=fake, sleep=lambda s: None)
    assert bq.execute("SELECT 1").df["n"].tolist() == [1]
    assert fake.calls == 2


def test_bigquery_breaker_fails_fast_when_warehouse_is_down():
    fake = FlakyBQ(failures=10**6)
    bq = BigQueryClient(S, client=fake, sleep=lambda s: None)
    for _ in range(3):
        with pytest.raises(QueryError) as e:
            bq.dry_run("SELECT 1")
        assert e.value.kind == QueryErrorKind.TRANSIENT
    before = fake.calls
    with pytest.raises(QueryError, match="temporarily unavailable"):
        bq.dry_run("SELECT 1")
    assert fake.calls == before                   # did not even try


def test_bigquery_syntax_errors_are_not_retried():
    class Bad:
        calls = 0

        def query(self, sql, job_config=None):
            Bad.calls += 1
            raise gexc.BadRequest("Syntax error")
    bq = BigQueryClient(S, client=Bad(), sleep=lambda s: None)
    with pytest.raises(QueryError) as e:
        bq.dry_run("SELEC 1")
    assert e.value.kind == QueryErrorKind.SYNTAX and Bad.calls == 1
