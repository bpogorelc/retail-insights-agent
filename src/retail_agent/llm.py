"""Thin Gemini client.

LangGraph orchestrates the agent; model calls go straight through the
`google-genai` SDK rather than a LangChain chat-model wrapper. That keeps
three things under our control:
  * structured output validated against Pydantic models
  * exact token accounting per call (feeds cost budgets and observability)
  * model selection / fallback driven by our own quota rules

Every call returns an `LLMResponse` carrying usage data, so callers never
need to know which model actually answered.

Routing (ModelRouter), per request:
  1. Candidate models: requested -> primary -> fallback. Models with a free
     rate-limit slot right now go first; a model whose daily quota is spent
     goes last (in practice: skipped).
  2. A model whose circuit breaker is open is skipped (fail fast).
  3. Before each attempt the rate limiter reserves a slot, waiting a few
     seconds for a per-minute slot if needed.
  4. Transient errors (429 per-minute, 500/502/503, dropped connections) are
     retried on the same model with exponential backoff and jitter, honouring
     the provider's retry delay. A 429 for the *daily* quota marks the model
     as exhausted.
  5. A timeout (504 DEADLINE_EXCEEDED, read timeout) is not retried: a second
     attempt would cost another full timeout, so the request moves on to the
     next, faster model. This keeps a slow reasoning model from doubling the
     time a report takes.
  6. Anything else (bad request, model not found, invalid structured output)
     moves on to the next model straight away.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt

from retail_agent.config import Settings, get_settings
from retail_agent.observability import record_exchange
from retail_agent.resilience import (
    CircuitBreaker,
    ErrorKind,
    QuotaExhausted,
    RateLimiter,
    classify_llm_error,
)

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when no configured model could produce a usable answer."""


@dataclass
class LLMResponse(Generic[T]):
    text: str
    parsed: T | None
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    retries: int = 0          # transient errors retried before success
    rate_wait_s: float = 0.0  # time spent waiting for a rate-limit slot
    fallbacks: int = 0        # models skipped or failed before this one answered


class ChatModel(Protocol):
    """What the agent needs from a model. Tests provide a fake."""

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        schema: type[T] | None = None,
        model: str | None = None,
    ) -> LLMResponse[T]: ...


class GeminiClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.google_api_key:
            raise LLMError("GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key.")
        from google import genai

        self._client = genai.Client(
            api_key=self.settings.google_api_key,
            http_options={"timeout": self.settings.llm.request_timeout_s * 1000},
        )
        self.router = ModelRouter(self._call, self.settings)

    def _call(self, model: str, prompt: str, system: str | None, schema: type[T] | None) -> LLMResponse[T]:
        from google.genai import types

        cfg: dict = {"temperature": self.settings.llm.temperature}
        if system:
            cfg["system_instruction"] = system
        if schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = schema

        t0 = time.perf_counter()
        resp = self._client.models.generate_content(
            model=model, contents=prompt, config=types.GenerateContentConfig(**cfg)
        )
        latency = time.perf_counter() - t0
        text = (resp.text or "").strip()

        parsed = None
        if schema is not None:
            parsed = resp.parsed if isinstance(resp.parsed, schema) else None
            if parsed is None:
                parsed = schema.model_validate_json(text)  # raises -> treated as failure

        usage = resp.usage_metadata
        return LLMResponse(
            text=text,
            parsed=parsed,
            model=model,
            input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
            latency_s=latency,
        )

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        schema: type[T] | None = None,
        model: str | None = None,
    ) -> LLMResponse[T]:
        resp = self.router.generate(prompt, system=system, schema=schema, model=model)
        record_exchange(model=resp.model, system=system, prompt=prompt, output=resp.text)
        return resp

    def embed(self, texts: list[str] | tuple[str, ...]) -> list[list[float]]:
        """One embedding per text. Rate-limited and circuit-broken like chat
        calls, but never waits long: callers (golden-trio retrieval) have a
        lexical fallback, so failing fast beats waiting."""
        from google.genai import types

        model = self.settings.llm.embedding_model
        breaker = self.router.breaker(model)
        if not breaker.allow():
            raise LLMError(f"{model}: circuit open")
        self.router.limiter.acquire(model, max_wait_s=2)
        try:
            # One Content per text: a plain list of strings is embedded as ONE
            # multi-part input by multimodal embedding models.
            resp = self._client.models.embed_content(
                model=model, contents=[types.Content(parts=[types.Part(text=t)]) for t in texts]
            )
            vectors = [list(e.values) for e in resp.embeddings]
            if len(vectors) != len(texts):
                raise LLMError(f"expected {len(texts)} embeddings, got {len(vectors)}")
        except Exception:
            breaker.failure()
            raise
        breaker.success()
        return vectors


CallFn = Callable[[str, str, "str | None", "type[BaseModel] | None"], LLMResponse]


class ModelRouter:
    """Rate-limit-aware, retrying, circuit-breaking model selection.
    `call(model, prompt, system, schema)` performs one raw request."""

    def __init__(self, call: CallFn, settings: Settings, limiter: RateLimiter | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self.call, self.settings, self.sleep, self.clock = call, settings, sleep, clock
        llm = settings.llm
        self.limiter = limiter or RateLimiter(llm.rate_limits, settings.state_dir / "llm_quota.json", sleep=sleep)
        self.breakers: dict[str, CircuitBreaker] = {}

    def breaker(self, model: str) -> CircuitBreaker:
        if model not in self.breakers:
            llm = self.settings.llm
            self.breakers[model] = CircuitBreaker(f"llm:{model}", llm.breaker_failures,
                                                  llm.breaker_cooldown_s, clock=self.clock)
        return self.breakers[model]

    def _order(self, chain: list[str]) -> list[str]:
        waits = {m: self.limiter.wait_time(m) for m in chain}
        ready = [m for m in chain if waits[m] == 0]
        later = sorted((m for m in chain if waits[m] > 0), key=lambda m: waits[m])
        return ready + later

    def _backoff(self, state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        hint = classify_llm_error(exc).retry_after_s if exc else None
        if hint is not None:
            return hint
        return min(8.0, 2 ** (state.attempt_number - 1)) + random.uniform(0, 0.5)

    def _retryable(self, exc: BaseException) -> bool:
        if not isinstance(exc, Exception) or isinstance(exc, QuotaExhausted):
            return False
        c = classify_llm_error(exc)
        return c.kind == ErrorKind.TRANSIENT and (
            c.retry_after_s is None or c.retry_after_s <= self.settings.llm.max_wait_s)

    def _attempt(self, model: str, prompt: str, system: str | None, schema) -> LLMResponse:
        llm = self.settings.llm
        waited, attempts = 0.0, 0

        def once() -> LLMResponse:
            nonlocal waited, attempts
            attempts += 1
            waited += self.limiter.acquire(model, llm.max_wait_s)
            return self.call(model, prompt, system, schema)

        retrying = Retrying(
            stop=stop_after_attempt(max(llm.max_retries, 1)),
            retry=retry_if_exception(self._retryable),
            wait=self._backoff,
            sleep=self.sleep,
            reraise=True,
            before_sleep=lambda st: log.info(
                "llm.retry model=%s attempt=%s error=%s", model, st.attempt_number,
                str(st.outcome.exception())[:150] if st.outcome else ""),
        )
        resp = retrying(once)
        resp.retries, resp.rate_wait_s = attempts - 1, round(waited, 2)
        return resp

    def generate(self, prompt: str, *, system: str | None = None, schema=None,
                 model: str | None = None) -> LLMResponse:
        llm = self.settings.llm
        chain = list(dict.fromkeys([model or llm.primary_model, llm.primary_model, llm.fallback_model]))
        last_exc: Exception | None = None
        skipped = 0
        for m in self._order(chain):
            br = self.breaker(m)
            if not br.allow():
                log.info("llm.skip model=%s reason=circuit_open", m)
                skipped += 1
                continue
            try:
                resp = self._attempt(m, prompt, system, schema)
            except QuotaExhausted as exc:
                log.info("llm.skip model=%s reason=%s", m, exc)
                last_exc, skipped = exc, skipped + 1
                continue
            except Exception as exc:  # noqa: BLE001 - any failure -> next model
                last_exc, skipped = exc, skipped + 1
                if classify_llm_error(exc).kind == ErrorKind.DAILY_QUOTA:
                    self.limiter.mark_exhausted(m)
                else:
                    br.failure()
                log.warning("llm.call_failed model=%s error=%s", m, str(exc)[:200])
                continue
            br.success()
            resp.fallbacks = skipped
            return resp
        raise LLMError(f"All models failed or are unavailable. Last error: {last_exc}") from last_exc
