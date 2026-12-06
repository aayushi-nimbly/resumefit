"""Evaluate retrieval against a labelled question set.

Question file format (JSON list), the same as WorkStory AI's:
    [{"id": "q1", "question": "...", "kind": "positive",
      "expected_projects": ["proj-a", "proj-b"], "notes": "optional"},
     {"id": "q2", "question": "Have I used Kubernetes?", "kind": "negative",
      "expected_projects": []}]

Relevance is judged at project level: a retrieved chunk is relevant when it belongs to one
of the expected projects. Only positive questions are scored. Questions about the whole
portfolio ("my most complex project", "list all ...") are skipped: search is not meant to
answer them, and WorkStory skips them too, so the numbers stay comparable.

Metrics per search mode:
    Hit@k     share of questions with at least one relevant chunk in the top k
    Recall@k  share of expected projects that appear in the top k chunks
    MRR       mean of 1 / rank of the first relevant chunk (0 if none in top 20)
"""

import json
import re
import statistics
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from resumefit.llm import LLMProvider
from resumefit.retrieval import SearchMode, search
from resumefit.store import Store

DEPTH = 20  # how deep to look for the first relevant chunk (for MRR)

_PORTFOLIO_RE = re.compile(
    "|".join(
        [
            r"\b(most|least)\s+(complex|challenging|difficult|impactful|important|technical)",
            r"\b(biggest|largest|hardest|toughest|strongest|best|main|key|major)\b",
            r"\btop\s+\d+\b",
            r"\b(all|every|each)\b(\s+[\w-]+){0,3}\s+(projects?|work)\b",
            r"\b(complex|challenging|difficult)\s+(projects|work)\b",
            r"\blist\b",
            r"\bwhich\s+(of\s+my\s+)?projects?\b",
            r"\bhow\s+many\s+projects?\b",
            r"\b(other\s+than|apart\s+from|besides|except|excluding)\b",
            r"\b(summari[sz]e|overview\s+of)\s+(my\s+)?(experience|work|career|projects?|portfolio)\b",
            r"\bcompare\b",
        ]
    ),
    re.IGNORECASE,
)


def is_portfolio_question(question: str) -> bool:
    return bool(_PORTFOLIO_RE.search(question))


@dataclass
class Question:
    id: str
    question: str
    kind: str  # "positive" | "negative"
    expected_projects: list[str]
    notes: str = ""
    must_not_cite: list[str] = field(default_factory=list)


@dataclass
class RetrievalScore:
    hit: bool
    recall: float
    reciprocal_rank: float
    first_relevant_rank: int | None
    top_projects: list[str]


@dataclass
class ModeReport:
    mode: SearchMode
    k: int
    scores: dict[str, RetrievalScore] = field(default_factory=dict)
    latencies_ms: list[float] = field(default_factory=list)

    def mean(self, attr: str) -> float:
        values = [float(getattr(s, attr)) for s in self.scores.values()]
        return statistics.fmean(values) if values else 0.0


def load_questions(path: Path) -> list[Question]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    questions = [Question(**item) for item in raw]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("question ids must be unique")
    for q in questions:
        if q.kind not in ("positive", "negative"):
            raise ValueError(f"{q.id}: kind must be 'positive' or 'negative'")
        if q.kind == "positive" and not q.expected_projects:
            raise ValueError(f"{q.id}: positive questions need expected_projects")
    return questions


def scored_questions(questions: list[Question]) -> list[Question]:
    return [q for q in questions if q.kind == "positive" and not is_portfolio_question(q.question)]


def score_ranking(ranked_projects: list[str | None], expected: set[str], k: int) -> RetrievalScore:
    """Score one ranked list of chunk project ids against the expected projects."""
    top_k = ranked_projects[:k]
    found = expected & {p for p in top_k if p}
    first = next((i for i, p in enumerate(ranked_projects, start=1) if p in expected), None)
    return RetrievalScore(
        hit=bool(found),
        recall=len(found) / len(expected),
        reciprocal_rank=1 / first if first else 0.0,
        first_relevant_rank=first,
        top_projects=[p or "(standalone PR)" for p in top_k],
    )


def evaluate_retrieval(
    store: Store, llm: LLMProvider, questions: list[Question], mode: SearchMode, k: int
) -> ModeReport:
    report = ModeReport(mode=mode, k=k)
    for q in scored_questions(questions):
        result = search(store, llm, q.question, mode=mode, limit=DEPTH)
        report.latencies_ms.append(result.took_ms)
        ranked = [h.chunk.project_id for h in result.hits]
        report.scores[q.id] = score_ranking(ranked, set(q.expected_projects), k)
    return report


def render_report(questions: list[Question], reports: list[ModeReport], source: str) -> str:
    k = reports[0].k if reports else 5
    scored = scored_questions(questions)
    lines = [
        "# Retrieval evaluation",
        "",
        f"- Question set: `{source}` ({len(scored)} scored of {len(questions)}; negative and "
        "whole-portfolio questions are skipped)",
        f"- Run at: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        f"| Mode | Hit@{k} | Recall@{k} | MRR | Median latency |",
        "|---|---|---|---|---|",
    ]
    for r in reports:
        latency = statistics.median(r.latencies_ms) if r.latencies_ms else 0
        lines.append(
            f"| {r.mode.value} | {r.mean('hit'):.2f} | {r.mean('recall'):.2f} | "
            f"{r.mean('reciprocal_rank'):.2f} | {latency:.0f} ms |"
        )

    hybrid = next((r for r in reports if r.mode == SearchMode.hybrid), None) or (
        reports[-1] if reports else None
    )
    if hybrid:
        misses = [q for q in scored if not hybrid.scores[q.id].hit]
        lines += [
            "",
            f"## Misses in {hybrid.mode.value} search (no expected project in top {k})",
            "",
        ]
        if not misses:
            lines.append("None.")
        for q in misses:
            s = hybrid.scores[q.id]
            rank = (
                f"first relevant at rank {s.first_relevant_rank}"
                if s.first_relevant_rank
                else "not in top 20"
            )
            lines.append(
                f"- **{q.id}** {q.question} — expected {', '.join(q.expected_projects)}; {rank}; "
                f"got {', '.join(dict.fromkeys(s.top_projects))}"
            )
    return "\n".join(lines) + "\n"
