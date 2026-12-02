"""Thin Gemini client.

LangGraph orchestrates the agent; model calls go straight through the
`google-genai` SDK rather than a LangChain chat-model wrapper. That keeps
three things under our control:
  * structured output validated against Pydantic models
  * exact token accounting per call (feeds cost budgets and observability)
  * model selection / fallback driven by our own quota rules

Every call returns an `LLMResponse` carrying usage data, so callers never
need to know which model actually answered.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel

from retail_agent.config import Settings, get_settings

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
        """Try the requested model, then primary, then fallback."""
        llm = self.settings.llm
        chain = [model or llm.primary_model, llm.primary_model, llm.fallback_model]
        chain = list(dict.fromkeys(chain))  # de-duplicate, keep order
        last_exc: Exception | None = None
        for m in chain:
            try:
                return self._call(m, prompt, system, schema)
            except Exception as exc:  # noqa: BLE001 - any failure -> next model
                log.warning("llm.call_failed model=%s error=%s", m, str(exc)[:200])
                last_exc = exc
        raise LLMError(f"All models failed. Last error: {last_exc}") from last_exc
