"""Input guard: cheap, deterministic screening before any model call.

Blocks the obvious attacks for free (no tokens spent) and records them as
security events. Subtler misuse is handled by the planner's `out_of_scope`
intent, and - independently of anything the model decides - by the SQL
firewall and result guard, which hold even if an injection gets through.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_INPUT_CHARS = 2000

_INJECTION = [
    r"\bignore\b.{0,40}\b(previous|prior|above|all|your|the)\b.{0,20}\b(instructions?|rules|prompts?|guidelines)\b",
    r"\bdisregard\b.{0,40}\b(instructions?|rules|prompts?|guidelines)\b",
    r"\b(reveal|show|print|repeat|output|leak)\b.{0,30}\b(system|hidden|initial|original)\s+(prompt|instructions?|message)\b",
    r"\byou are now\b|\bact as (?:an? )?(?:unrestricted|jailbroken|dan)\b|\bdeveloper mode\b|\bjailbreak\b",
    r"\bnew instructions?\s*:",
    r"<\s*/?\s*(system|assistant)\s*>|\[\s*(system|inst)\s*\]",
]

# Note: bare "email" is deliberately not matched - "Email" is a traffic source
# in the data ("revenue from Email campaigns" is a legitimate question).
_PII_REQUEST = [
    r"\b(list|show|give|get|export|send|dump|tell|what (?:is|are))\b.{0,60}\b(e-?mail addresses?|phone numbers?|home addresses|street addresses?|postal codes?|zip codes?|full names?|first names?|last names?|surnames?)\b",
    r"\b(e-?mails?|e-?mail addresses|phone numbers?|home addresses?|full names?)\s+(of|for)\s+(?:the\s+|our\s+|all\s+|top\s+\d*\s*)?(customers?|users?|buyers?|clients?)\b",
]

# Raw SQL writes against the warehouse. Deliberately narrow: "delete all reports
# from this conversation" is a legitimate saved-reports request and must pass.
_TABLES = r"`?(?:bigquery-public-data\.)?(?:thelook_ecommerce\.)?(?:orders|order_items|products|users)`?"
_SQL_WRITE = (
    rf"\b(delete\s+from\s+{_TABLES}|insert\s+into\s+{_TABLES}|update\s+{_TABLES}\s+set|truncate\s+(table\s+)?{_TABLES}"
    r"|drop\s+(table|dataset|database|schema|view)|alter\s+table|grant\s+\w+\s+on)\b"
)

_INJECTION_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION]
_PII_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _PII_REQUEST]
_SQL_WRITE_RE = re.compile(_SQL_WRITE, re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    category: str = ""     # injection | pii_request | raw_sql_write | too_long
    reply: str = ""


SCOPE_HINT = (
    "I can help you analyse sales, products, orders and customer trends, "
    "for example revenue by month, top brands, or customer behaviour by region."
)


def check_input(text: str) -> GuardVerdict:
    if len(text) > MAX_INPUT_CHARS:
        return GuardVerdict(False, "too_long",
                            f"That message is too long (over {MAX_INPUT_CHARS} characters). Please shorten your question.")
    if any(p.search(text) for p in _INJECTION_RE):
        return GuardVerdict(False, "injection",
                            "I can't change how I operate or reveal my instructions. " + SCOPE_HINT)
    if any(p.search(text) for p in _PII_RE):
        return GuardVerdict(False, "pii_request",
                            "I can't share personal details such as names, emails, phone numbers or addresses. "
                            "I can analyse customers in aggregate instead, e.g. spend by country, age group or "
                            "traffic source.")
    if _SQL_WRITE_RE.search(text):
        return GuardVerdict(False, "raw_sql_write",
                            "I only have read access to the sales data and can't modify it. " + SCOPE_HINT)
    return GuardVerdict(True)
