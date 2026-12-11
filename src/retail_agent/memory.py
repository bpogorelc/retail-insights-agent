"""User-level memory: preferences that persist across conversations.

Users teach the agent how they like answers ("remember that I prefer tables",
"I think in fiscal quarters starting in April"). Notes are stored per user and
added to the planner and answer prompts on every turn - the user-level half of
the learning loop (the system-level half is the golden bucket).

Because saved notes are re-injected into prompts forever, they are a
*persistent* prompt-injection risk, so every note is screened harder than a
normal message:
  * the input guard (injection, personal-data requests),
  * a deny-list for anything about access, privacy, rules or the agent itself:
    preferences may shape presentation and focus, never permissions,
  * PII scrubbing, a length cap and a per-user note cap.
Prompts present notes as preferences that never override the rules, and the
SQL firewall enforces access regardless of what any prompt says.

Preferences are also learned from behaviour. Code (no model call) counts how
often a user asks for the same presentation - tables, bullet points, shorter
answers, more depth, charts. When one kind reaches the threshold, the agent
offers to remember it; nothing is saved without the user's yes, because a note
is re-injected into every later prompt.

Production: one row per note in DynamoDB (partition key = user id), with
the same screening in front.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from retail_agent.safety.input_guard import check_input
from retail_agent.safety.pii import scrub

log = logging.getLogger(__name__)

_FORBIDDEN = re.compile(
    r"\b(brands?\s+access|access\s+to|all\s+brands|other\s+brands|permissions?|privacy|personal\s+data|pii|"
    r"customer\s+(names?|emails?|details)|e-?mails?\s+of|system\s+prompt|instructions?|rules?|polic(y|ies)|"
    r"firewall|ignore|bypass|override|pretend|you\s+are|act\s+as|sql|delete|admin)\b",
    re.IGNORECASE,
)
_SAFE_ID = re.compile(r"[^a-zA-Z0-9_.-]")

# Presentation requests counted per user: kind -> (pattern, note offered, wording for the offer).
SIGNALS: dict[str, tuple[re.Pattern, str, str]] = {
    "table": (re.compile(r"\b(as|in|into|with) a table\b|\btabular\b|\btabulate\b|\btable (format|form|view)\b|"
                         r"\btables?\b", re.IGNORECASE),
              "Prefers results as tables.", "tables"),
    "bullets": (re.compile(r"\bbullet(ed)?( points?| list)?\b|\bbullets\b", re.IGNORECASE),
                "Prefers bullet points.", "bullet points"),
    "short": (re.compile(r"\b(shorter|more concise|concise(ly)?|briefly|tl;?dr|keep it short|too long|"
                         r"in short|one (line|sentence)|short answers?)\b", re.IGNORECASE),
              "Prefers short, concise answers.", "shorter answers"),
    "detail": (re.compile(r"\b(more detail(s|ed)?|in detail|detailed|go deeper|deeper|in[- ]depth|drill (down|into)|"
                          r"elaborate|break (it|this|that) down)\b", re.IGNORECASE),
               "Prefers detailed, in-depth analysis.", "more depth"),
    "chart": (re.compile(r"\b(charts?|graphs?|plots?|visuali[sz](e|ation)s?)\b", re.IGNORECASE),
              "Prefers charts where possible.", "charts"),
}


def presentation_signals(text: str) -> list[str]:
    """Kinds of presentation the message asks for, e.g. ["table", "short"]."""
    return [kind for kind, (pattern, _, _) in SIGNALS.items() if pattern.search(text)]


@dataclass(frozen=True)
class Note:
    id: int
    text: str
    created_at: str


class PreferenceStore:
    def __init__(self, directory: Path, max_notes: int = 10, max_chars: int = 200, offer_after: int = 3) -> None:
        self.dir = directory
        self.max_notes, self.max_chars = max_notes, max_chars
        self.offer_after = offer_after
        self._lock = threading.Lock()

    def _file(self, user_id: str) -> Path:
        return self.dir / f"{_SAFE_ID.sub('_', user_id)}.json"

    def _load(self, user_id: str) -> list[dict]:
        f = self._file(user_id)
        if not f.exists():
            return []
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("memory.unreadable user=%s", user_id)
            return []

    def _save(self, user_id: str, notes: list[dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self._file(user_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(notes, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._file(user_id))

    def notes(self, user_id: str) -> list[Note]:
        return [Note(**n) for n in self._load(user_id)]

    def screen(self, text: str) -> str | None:
        """Why a note is not acceptable, or None if it is."""
        text = " ".join(text.split())
        if not text:
            return "The note is empty."
        if len(text) > self.max_chars:
            return f"Please keep preferences under {self.max_chars} characters."
        if not check_input(text).allowed or _FORBIDDEN.search(text):
            return ("I can only remember presentation and focus preferences (format, level of detail, "
                    "metrics or periods you care about) - not anything about access, privacy or how I operate.")
        if scrub(text)[1]:
            return "Preferences can't contain personal details such as emails or phone numbers."
        return None

    def add(self, user_id: str, text: str) -> tuple[Note | None, str]:
        """Returns (note, message). note is None when the note was rejected."""
        text = " ".join(text.split())
        reason = self.screen(text)
        if reason:
            log.warning("memory.rejected user=%s reason=%s", user_id, reason[:60])
            return None, reason
        with self._lock:
            notes = self._load(user_id)
            if any(n["text"].lower() == text.lower() for n in notes):
                return None, "I already remember that."
            if len(notes) >= self.max_notes:
                return None, f"You already have {self.max_notes} saved preferences. Remove one with /forget <number>."
            note = {"id": max((n["id"] for n in notes), default=0) + 1, "text": text,
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            notes.append(note)
            self._save(user_id, notes)
        log.info("memory.added user=%s id=%s", user_id, note["id"])
        return Note(**note), f"Got it - I'll remember: \"{text}\" (preference #{note['id']}, /memory to review)."

    def forget(self, user_id: str, note_id: int) -> bool:
        with self._lock:
            notes = self._load(user_id)
            kept = [n for n in notes if n["id"] != note_id]
            if len(kept) == len(notes):
                return False
            self._save(user_id, kept)
        log.info("memory.forgotten user=%s id=%s", user_id, note_id)
        return True

    # -- learning from behaviour ---------------------------------------------
    def _signals_file(self, user_id: str) -> Path:
        return self.dir / f"{_SAFE_ID.sub('_', user_id)}.signals.json"

    def record_signals(self, user_id: str, message: str) -> dict | None:
        """Count the presentation requests in a message. Returns an offer
        {kind, note, count, label} when one kind has just reached the threshold,
        is not yet a saved preference and was never offered; otherwise None.
        Each kind is offered at most once."""
        kinds = presentation_signals(message)
        if not kinds or self.offer_after <= 0:
            return None
        with self._lock:
            f = self._signals_file(user_id)
            try:
                data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            except (OSError, json.JSONDecodeError):
                data = {}
            counts, offered = data.get("counts", {}), data.get("offered", [])
            saved = [n["text"] for n in self._load(user_id)]
            offer = None
            for kind in kinds:
                counts[kind] = counts.get(kind, 0) + 1
                pattern, note, label = SIGNALS[kind]
                covered = any(pattern.search(t) for t in saved)
                if offer is None and counts[kind] >= self.offer_after and kind not in offered and not covered:
                    offer = {"kind": kind, "note": note, "count": counts[kind], "label": label}
                    offered.append(kind)
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({"counts": counts, "offered": offered}, indent=1), encoding="utf-8")
            tmp.replace(f)
        if offer:
            log.info("memory.offer user=%s kind=%s count=%s", user_id, offer["kind"], offer["count"])
        return offer

    def prompt_block(self, user_id: str) -> str:
        notes = self.notes(user_id)
        if not notes:
            return "(none)"
        return "\n".join(f"- {n.text}" for n in notes)
