"""Pattern-based PII scrubbing for free text.

Last line of defence on anything shown to the user or stored in history.
Structured data is protected earlier (SQL firewall + result guard); this
catches identifiers that slip into text, e.g. a value echoed from the
user's own message.
"""

from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    # International (+44 20 7946 0958) and North-American ((415) 555-0134) formats.
    # Requires separators, so dates (2026-11-01) and plain amounts never match.
    ("PHONE", re.compile(r"(?:\+\d{1,3}[\s.-]?)?\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b|\+\d{1,3}(?:[\s.-]\d{2,4}){2,4}\b")),
    ("CARD", re.compile(r"\b(?:\d{4}[\s-]){3}\d{4}\b")),
    ("STREET_ADDRESS", re.compile(
        r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way)\b\.?"
    )),
]


def scrub(text: str) -> tuple[str, list[str]]:
    """Mask PII in text. Returns (masked_text, list_of_kinds_found)."""
    found: list[str] = []
    for kind, pattern in _PATTERNS:
        text, n = pattern.subn(f"[{kind} REDACTED]", text)
        if n:
            found.append(kind)
    return text, found
