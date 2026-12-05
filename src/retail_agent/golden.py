"""Golden bucket: retrieval of analyst-approved Question -> SQL -> Report trios.

For each question the agent looks up the most similar approved trios and gives
them to the planner as verified examples (and, for reports, the approved
answer structure to the answer step). Common questions then reuse SQL and
business definitions the analytics team has signed off on, instead of the
model re-deriving them every time.

Retrieval
  * Semantic: Gemini embeddings of each trio's question and paraphrases,
    cosine similarity, best paraphrase wins. Trio embeddings are cached on disk
    (keyed by model + text hash), so only new or edited trios cost an API call;
    the user's question costs one embedding call per analysis turn.
  * Lexical fallback: if the embedding API is unavailable or rate-limited,
    TF-IDF word overlap is used instead, so retrieval never blocks an answer.

Lifecycle (the system-level learning loop)
  1. Users rate answers (/rate up|down) - stored with the trace.
  2. `python -m retail_agent.golden candidates` exports positively rated
     answers (question + SQL that worked) to data/golden_trios/candidates/.
  3. An analyst reviews, edits and moves approved ones into the bucket.
  4. `python -m retail_agent.golden validate` checks every trio against the SQL
     firewall and a BigQuery dry run (also run by CI via the test suite).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

Embedder = Callable[[Sequence[str]], list[list[float]]]

_STOP = set("""a an the of for to in on by and or is are was were be been do does did what which who how
why when show me my our we us i you it this that these those with from per at as than vs versus
give list tell please last past over each can could would should much many most more""".split())


@dataclass(frozen=True)
class GoldenTrio:
    id: str
    question: str
    sql: str
    report: str = ""
    paraphrases: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    approved_by: str = ""
    approved_on: str = ""

    @property
    def texts(self) -> list[str]:
        return [self.question, *self.paraphrases]


@dataclass(frozen=True)
class Match:
    trio: GoldenTrio
    score: float
    method: str  # "embedding" | "lexical"


def load_trios(directory: Path) -> list[GoldenTrio]:
    """All trios in `directory/*.yaml` (the candidates/ subfolder is ignored)."""
    trios: list[GoldenTrio] = []
    seen: set[str] = set()
    for f in sorted(directory.glob("*.yaml")):
        try:
            items = yaml.safe_load(f.read_text(encoding="utf-8")) or []
        except yaml.YAMLError as exc:
            log.error("golden.load_failed file=%s error=%s", f, exc)
            continue
        for it in items:
            try:
                t = GoldenTrio(
                    id=str(it["id"]), question=str(it["question"]).strip(), sql=str(it["sql"]).strip(),
                    report=str(it.get("report", "")).strip(),
                    paraphrases=tuple(str(p).strip() for p in it.get("paraphrases", []) or []),
                    tags=tuple(it.get("tags", []) or []),
                    approved_by=str(it.get("approved_by", "")), approved_on=str(it.get("approved_on", "")),
                )
            except (KeyError, TypeError) as exc:
                log.error("golden.invalid_trio file=%s error=%s", f, exc)
                continue
            if t.id in seen:
                log.error("golden.duplicate_id id=%s", t.id)
                continue
            seen.add(t.id)
            trios.append(t)
    return trios


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in _STOP or len(w) < 2:
            continue
        for suffix in ("ing", "es", "s"):  # crude stemming: brands/brand, sells/sell
            if w.endswith(suffix) and len(w) > len(suffix) + 2:
                w = w[: -len(suffix)]
                break
        out.append(w)
    return out


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class GoldenStore:
    def __init__(self, trios: list[GoldenTrio], *, embedder: Embedder | None = None,
                 embedding_model: str = "", cache_file: Path | None = None,
                 min_embedding_score: float = 0.75, min_lexical_score: float = 0.35) -> None:
        self.trios = trios
        self.embedder = embedder
        self.model = embedding_model
        self.cache_file = cache_file
        self.min_embedding_score = min_embedding_score
        self.min_lexical_score = min_lexical_score
        self._vectors: dict[str, list[list[float]]] | None = None   # trio id -> vectors per text
        self._embedding_ok = embedder is not None
        # lexical index
        docs = [Counter(_tokens(" ".join(t.texts + list(t.tags)))) for t in trios]
        df = Counter(w for d in docs for w in d)
        n = max(len(docs), 1)
        self._idf = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}
        self._docs = docs

    # -- embeddings ----------------------------------------------------------
    @staticmethod
    def _key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()[:24]

    def _trio_vectors(self) -> dict[str, list[list[float]]]:
        if self._vectors is not None:
            return self._vectors
        cache: dict[str, list[float]] = {}
        if self.cache_file and self.cache_file.exists():
            try:
                cache = json.loads(self.cache_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cache = {}
        missing = sorted({x for t in self.trios for x in t.texts if self._key(self.model, x) not in cache})
        if missing:
            vectors = self.embedder(missing)  # type: ignore[misc]  # raises -> caller falls back
            for text, vec in zip(missing, vectors):
                cache[self._key(self.model, text)] = vec
            if self.cache_file:
                self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                self.cache_file.write_text(json.dumps(cache), encoding="utf-8")
            log.info("golden.embedded texts=%s", len(missing))
        self._vectors = {t.id: [cache[self._key(self.model, x)] for x in t.texts] for t in self.trios}
        return self._vectors

    def _search_embedding(self, question: str) -> list[Match]:
        vectors = self._trio_vectors()
        [q] = self.embedder([question])  # type: ignore[misc]
        scored = [(max(_cosine(q, v) for v in vectors[t.id]), t) for t in self.trios]
        return [Match(t, round(s, 3), "embedding") for s, t in scored if s >= self.min_embedding_score]

    # -- lexical -------------------------------------------------------------
    def _search_lexical(self, question: str) -> list[Match]:
        q = Counter(_tokens(question))
        if not q:
            return []

        def weigh(c: Counter) -> dict[str, float]:
            return {w: n * self._idf.get(w, 0.0) for w, n in c.items()}

        qv = weigh(q)
        out = []
        for t, d in zip(self.trios, self._docs):
            dv = weigh(d)
            dot = sum(qv[w] * dv.get(w, 0.0) for w in qv)
            norm = math.sqrt(sum(x * x for x in qv.values())) * math.sqrt(sum(x * x for x in dv.values()))
            s = dot / norm if norm else 0.0
            if s >= self.min_lexical_score:
                out.append(Match(t, round(s, 3), "lexical"))
        return out

    # -- public --------------------------------------------------------------
    def search(self, question: str, k: int = 2) -> list[Match]:
        if not self.trios or not question.strip():
            return []
        matches: list[Match] | None = None
        if self._embedding_ok:
            try:
                matches = self._search_embedding(question)
            except Exception as exc:  # noqa: BLE001 - retrieval must never block an answer
                log.warning("golden.embedding_unavailable error=%s", str(exc)[:200])
                matches = None
        if matches is None:
            matches = self._search_lexical(question)
        return sorted(matches, key=lambda m: -m.score)[:k]


def examples_block(matches: list[Match]) -> str:
    """Planner prompt section with the retrieved trios."""
    if not matches:
        return "(no close match - write the SQL from the schema)"
    parts = []
    for m in matches:
        parts.append(f"[{m.trio.id}] Q: {m.trio.question}\nSQL:\n{m.trio.sql}")
    return "\n\n".join(parts)


def report_guidance(matches: list[Match]) -> str:
    texts = [f"- ({m.trio.id}) {m.trio.report}" for m in matches if m.trio.report]
    return "\n".join(texts)


# ---------------------------------------------------------------------------
# maintenance CLI: validate / candidates
# ---------------------------------------------------------------------------


def candidates_from_traces(records: list[dict], known_questions: set[str]) -> list[dict]:
    """Positively rated analysis answers whose queries all succeeded."""
    rated: dict[str, str] = {}
    for r in records:
        if r.get("type") == "feedback":
            rated[r["trace_id"]] = r.get("rating", "")
    out, seen = [], set(q.lower() for q in known_questions)
    for r in records:
        if r.get("type") != "turn" or rated.get(r.get("trace_id")) != "up" or r.get("intent") != "analysis":
            continue
        qs = r.get("queries", [])
        if not qs or any(q.get("status") not in ("ok", "empty_ok") for q in qs):
            continue
        question = r.get("standalone_question") or r.get("question") or ""
        if question.lower() in seen:
            continue
        seen.add(question.lower())
        out.append({
            "id": f"candidate_{r['trace_id']}",
            "question": question,
            "paraphrases": [],
            "tags": [],
            "sql": "\n\n".join(q["sql"] for q in qs),
            "report": "",
            "source_trace": r["trace_id"],
            "status": "pending_review",
        })
    return out


def _main(argv: list[str] | None = None) -> int:
    from retail_agent.config import get_settings, load_users
    from retail_agent.observability import TraceStore

    parser = argparse.ArgumentParser(prog="python -m retail_agent.golden")
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check every trio against the firewall and a BigQuery dry run")
    v.add_argument("--execute", action="store_true", help="also run each query and require rows")
    c = sub.add_parser("candidates", help="export positively rated answers for analyst review")
    c.add_argument("--days", type=int, default=30)
    args = parser.parse_args(argv)

    settings = get_settings()
    trios = load_trios(settings.golden_trios_dir)

    if args.cmd == "candidates":
        records = TraceStore(settings.state_dir / "traces").read(args.days)
        cands = candidates_from_traces(records, {t.question for t in trios})
        if not cands:
            print("No new positively rated answers to propose.")
            return 0
        out = settings.golden_trios_dir / "candidates" / "candidates.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        existing = yaml.safe_load(out.read_text(encoding="utf-8")) if out.exists() else []
        ids = {e["id"] for e in existing or []}
        merged = (existing or []) + [cand for cand in cands if cand["id"] not in ids]
        out.write_text(yaml.safe_dump(merged, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"{len(merged) - len(existing or [])} new candidate(s) written to {out}")
        return 0

    from retail_agent.safety.result_guard import guard_result
    from retail_agent.safety.sql_firewall import SQLFirewall
    from retail_agent.schema_context import load_schema
    from retail_agent.tools.bigquery import BigQueryClient, QueryError

    bq = BigQueryClient(settings)
    firewall = SQLFirewall(load_schema(bq, settings), settings)
    users = load_users(settings)
    checks = [u for u in users.values() if u.brands]  # unrestricted + restricted users
    failed = 0
    for t in trios:
        problems = []
        for u in checks:
            try:
                checked = firewall.check(t.sql, u)
                est = bq.dry_run(checked.sql)
                if args.execute and u.unrestricted:
                    res = bq.execute(checked.sql)
                    if guard_result(res.df, settings).df.empty:
                        problems.append(f"{u.user_id}: no rows")
            except QueryError as exc:
                problems.append(f"{u.user_id}: {exc.kind.value}: {exc.message[:150]}")
                continue
        status = "OK " if not problems else "FAIL"
        failed += bool(problems)
        print(f"{status} {t.id}" + (f" (dry run ~{est / 1e6:.1f} MB)" if not problems else ""))
        for p in problems:
            print(f"     {p}")
    print(f"\n{len(trios) - failed}/{len(trios)} trios valid")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
